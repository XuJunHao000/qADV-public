# run_neurips_pipeline.jl
# End-to-end NeurIPS production pipeline (FR §11): given Ez landscape, run
# 5+ methods × N seeds, step-by-step append CSV (red line #3), aggregate +
# AF table + README + metadata.
#
# Usage:
#     using qADV
#     include("scripts/run_neurips_pipeline.jl")
#     Ez = h5read("path/to/landscape.h5", "Ez")
#     run_neurips_pipeline(Ez, 10; output_dir = "results/cell0001/")
#
# See FR §11.1 for full kwargs reference.

using qADV
import qADV
using qADV: SequentialHammingBallAA, sequential_hb_step!,
               enumerate_hamming_ball, gao_default_p, adaptive_counting_p,
               QuantumCountingPE, quantum_counting_attempt,
               GroverAnalytic_with_counting, AmplitudeAmplification_with_counting,
               sample_grover, aa_sample, p_match, aa_success_probability,
               step_gas!, step_gas_bh!,
               PauliNoiseChannel, pauli_noise_symmetric,
               pauli_noise_pure_dephasing, pauli_noise_biased
using Random: MersenneTwister, AbstractRNG, rand
using Statistics: mean, median, std
using Dates: now, format
using Printf: @sprintf
using Base.Threads: @threads, nthreads
using SHA: bytes2hex, sha256
using Serialization: serialize, deserialize
using JSON

#==============================================================================#
# Bit-exact chain resume protocol (lock 2026-04-30)
#==============================================================================#
#
# Each chain CSV `<...>.csv` has a binary sidecar `<...>.csv.resume.bin`
# (Julia Serialization, single ResumeState object). Sidecar is written by
# the chain runner just before returning. Resume protocol:
#
#   1. Phase 2 task scheduler: if csv exists AND last cum_total ≥ T_max → skip.
#      Else if csv exists AND sidecar exists → resume mode.
#      Else → fresh (wipe partial csv if any).
#   2. Chain runner: if `resume::ResumeState` is given, restore RNG (deepcopy
#      from sidecar) + cum counters + step_idx + last_z + per-method internal
#      cache (e.g. HBAA M_d_hat, GAS BBHT m_current, GASBBHTBH hill-climb pos).
#      Then continue the while loop until cum_total ≥ T_max.
#   3. CSV open mode: "w" (fresh) or "a" (resume; skip header). Caller in
#      run_stage1.jl Phase 3 picks the mode.
#
# Bit-exactness requirement: a chain run "0 → T_max" all-at-once must produce
# byte-identical CSV to "0 → T_old" (snapshot) + "T_old → T_max" (resume).
# Achieved by:
#   - Same `seed` rebuilds sampler with same initial state.
#   - RNG state serialized to bytes after T_old steps; deserialized verbatim
#     before continuing → identical random draws as the all-at-once path.
#   - Per-method internal cache (M_d_hat, m_current, threshold, etc.) restored
#     to T_old-time values so subsequent step decisions match.
#   - cum counters restored, no double-charging of one-shot setup oracles
#     (e.g. QuenchBH's n_qae bootstrap — fresh path adds at start, resume
#     path skips because counter already includes it).

"ResumeState — bit-exact chain checkpoint, written as sidecar to chain CSV."
struct ResumeState
    version::Int                                       # =1
    cum_counting::Int
    cum_grover::Int
    cum_classical::Int
    step_idx::Int                                      # last written step (1-indexed)
    last_z::Int                                        # last sampled z (chain CSV last row)
    last_E::Float64
    first_hit_oracle::Union{Int, Nothing}
    rng_blob::Vector{UInt8}                            # Serialization-encoded RNG state
    method_state::Dict{Symbol, Any}                    # per-method internal cache
end

resume_path_for(csv_path::AbstractString) = csv_path * ".resume.bin"

"""
    load_resume_state(csv_path) -> Union{Nothing, ResumeState}

Load chain checkpoint sidecar. Returns `nothing` if the sidecar is missing
or corrupt (in either case the caller should treat the chain as needing a
fresh run).
"""
function load_resume_state(csv_path::AbstractString)::Union{Nothing, ResumeState}
    p = resume_path_for(csv_path)
    isfile(p) || return nothing
    try
        open(p, "r") do io
            deserialize(io)
        end
    catch e
        @warn "load_resume_state: corrupt sidecar, treating as missing" path=p exception=(e, catch_backtrace())
        return nothing
    end
end

"""
    save_resume_state(csv_path, state)

Atomic write of checkpoint sidecar. Tmp file + mv ensures the sidecar is
either fully present or absent (no partial-write torn states under
concurrent termination or scheduler preemption).
"""
function save_resume_state(csv_path::AbstractString, state::ResumeState)
    p = resume_path_for(csv_path)
    tmp = p * ".tmp"
    open(tmp, "w") do io
        serialize(io, state)
    end
    mv(tmp, p; force=true)
    return nothing
end

"""
    rng_snapshot(rng::AbstractRNG) -> Vector{UInt8}

Serialize an RNG state into bytes. Deepcopy first so subsequent mutations of
the source RNG (post-snapshot continuations within the same chain runner
call) don't alter the snapshot.
"""
function rng_snapshot(rng::AbstractRNG)::Vector{UInt8}
    io = IOBuffer()
    serialize(io, deepcopy(rng))
    take!(io)
end

"""
    rng_restore(blob) -> AbstractRNG

Inverse of `rng_snapshot`. Returns a fresh RNG object with state recovered
from `blob`. Caller must reassign sampler's RNG field to this returned value.
"""
function rng_restore(blob::Vector{UInt8})::AbstractRNG
    io = IOBuffer(blob)
    deserialize(io)
end

#==============================================================================#
# Method registry + display labels (per user-locked naming spec 2026-04-28)
#==============================================================================#

const METHOD_REGISTRY = (:HBAA,
                          :VanillaGrover, :GASBBHT, :SparseRS,
                          :HBClassical, :GASBBHTBH,
                          :QuenchBH, :QuenchTBH)

const DEFAULT_METHODS = (:HBAA, :VanillaGrover, :GASBBHT, :SparseRS,
                          :HBClassical, :GASBBHTBH,
                          :QuenchBH, :QuenchTBH)

# Display name for each internal method Symbol. Used in:
#   - chain_history_<label>_seed<N>.csv filenames
#   - aggregate.csv :method column (String labels)
#   - af_table.csv :numerator / :denominator columns (String labels)
# 2026-04-28 user-locked spec: HBAA / vanilla_Grover / Sparse-RS / HB-Classical /
# GAS-BBHT / GAS-BBHT-BH / Quench-BH / Quench-T-BH. (Spaces → underscore;
# hyphens kept.) Q5 Quench-BH per DESIGN §2.2 Q5; Q6 Quench-T-BH per §2.2 Q6.
const METHOD_DISPLAY_NAME = Dict(
    :HBAA          => "HBAA",
    :VanillaGrover      => "vanilla_Grover",
    :GASBBHT          => "GAS-BBHT",
    :SparseRS         => "Sparse-RS",
    :HBClassical   => "HB-Classical",
    :GASBBHTBH  => "GAS-BBHT-BH",
    :QuenchBH      => "Quench-BH",
    :QuenchTBH     => "Quench-T-BH",
)

# Methods whose chain trajectory depends on the Hamming-ball radius d.
# These methods get one chain per (method, radius) pair; the others run once.
const D_DEPENDENT_METHODS = (:HBAA, :HBClassical)

"""
    method_label(method::Symbol, radius::Union{Int, Nothing}) -> String

Compose the display label for a (method, radius) pair. d-dependent methods get
"<base>_d<radius>" (e.g. "HBAA_d5"); others ignore radius and return base.
"""
function method_label(method::Symbol, radius::Union{Int, Nothing})
    haskey(METHOD_DISPLAY_NAME, method) || error("unknown method: $method")
    base = METHOD_DISPLAY_NAME[method]
    if method in D_DEPENDENT_METHODS
        radius === nothing && error("method $method requires a radius")
        return "$(base)_d$(radius)"
    else
        return base
    end
end

"""
    expand_method_specs(methods, radii) -> Vector{Tuple{Symbol, Union{Int, Nothing}}}

Cross-product methods × radii: d-dependent methods get one spec per radius;
non-d-dependent methods get a single spec with radius=nothing. Result preserves
the order in `methods`, with d expansion in the order of `radii`.
"""
function expand_method_specs(methods, radii::Vector{Int})
    specs = Tuple{Symbol, Union{Int, Nothing}}[]
    for m in methods
        if m in D_DEPENDENT_METHODS
            for r in radii
                push!(specs, (m, r))
            end
        else
            push!(specs, (m, nothing))
        end
    end
    specs
end

# Default AF method-pairs (FR §11.4). Each is (numerator_label, denominator_label, label).
# Updated 2026-04-28 to use new String labels (HBAA_d5 / Sparse-RS / etc.)
# referencing d=5 as the canonical radius for paper headline AF claim.
const DEFAULT_METHOD_PAIRS = [
    ("HBAA_d5",         "Sparse-RS",        :paper_main_AF),
    ("HBAA_d5",         "HB-Classical_d5",  :pure_quantum_amplification),
    ("Sparse-RS",       "HB-Classical_d5",  :structural_reduction_factor),
    ("HBAA_d5",         "vanilla_Grover",   :ball_vs_uniform_advantage),
    ("HB-Classical_d5", "Sparse-RS",        :classical_ball_vs_full),
    ("GAS-BBHT",        "Sparse-RS",        :gas_advantage),
    ("GAS-BBHT-BH",     "Sparse-RS",        :basin_hopping_vs_sparse),
    ("GAS-BBHT-BH",     "GAS-BBHT",         :basin_hopping_vs_gas),
    # Q5 Quench-BH vs SOTA + Grover-jump counterpart (per DESIGN §2.4)
    ("Quench-BH",       "Sparse-RS",        :quench_bh_vs_sparse),
    ("Quench-BH",       "GAS-BBHT-BH",      :quench_bh_vs_basin_hopping),
    # Q6 Quench-T-BH vs SOTA + Quench-BH Frobenius counterpart (per DESIGN §2.4)
    ("Quench-T-BH",     "Sparse-RS",        :quench_t_bh_vs_sparse),
    ("Quench-T-BH",     "Quench-BH",        :quench_t_bh_vs_quench_bh),
    # Radius ablation (within-cell paired comparison, no extra cells needed):
    ("HBAA_d3",         "HBAA_d5",          :hbaa_radius_d3_vs_d5),
    ("HBAA_d7",         "HBAA_d5",          :hbaa_radius_d7_vs_d5),
]

#==============================================================================#
# Per-step write helper (red line #3: step-by-step append, no buffering)
#==============================================================================#

const CHAIN_HEADER = "seed,step,z,E_z,is_solution,cum_oracle_counting,cum_oracle_grover,cum_oracle_classical,cum_oracle_total"

"""
    open_chain_csv(path, seed) -> IO

Open per-chain CSV in write mode, write header, return IO handle for appending.
Caller is responsible for `close(io)`.
"""
function open_chain_csv(path::AbstractString)::IO
    io = open(path, "w")
    println(io, CHAIN_HEADER)
    flush(io)
    io
end

"""
    write_step_row!(io, seed, step, z, E_z, is_solution,
                    cum_counting, cum_grover, cum_classical) -> nothing

Append one chain step to CSV + flush immediately (no buffering — CLAUDE.md
red line #3). cum_total is derived = counting + grover + classical.

Oracle accounting (per DESIGN §6.5, 1 oracle = 1 E(z) query):
- `cum_oracle_counting`  : quantum counting subroutine (HBAA / VanillaGrover bootstrap)
- `cum_oracle_grover`    : Grover/AA iteration phase oracle (HBAA / VanillaGrover / GAS)
- `cum_oracle_classical` : classical E(z) lookup (marked-check + Sparse-RS / HB-Classical eval)
"""
function write_step_row!(io::IO, seed::Int, step::Int, z::Int, E_z::Float64,
                          is_solution::Bool,
                          cum_counting::Int, cum_grover::Int, cum_classical::Int)
    cum_total = cum_counting + cum_grover + cum_classical
    println(io, seed, ",", step, ",", z, ",", E_z, ",", is_solution, ",",
            cum_counting, ",", cum_grover, ",", cum_classical, ",", cum_total)
    flush(io)
    return nothing
end

#==============================================================================#
# Per-method chain runners — all share the per-step append CSV interface
#==============================================================================#

# Internal: result of one chain run (used for aggregation)
# 2026-04-28 schema: method is the String display label (e.g. "HBAA_d5",
# "vanilla_Grover", "Sparse-RS"). The internal dispatch Symbol + radius are
# kept on the side for caller-introspection but aggregation/AF group by .method.
struct ChainResult
    method::String                       # display label, e.g. "HBAA_d5"
    method_symbol::Symbol                # internal dispatch key, e.g. :HBAA
    radius::Union{Int, Nothing}          # Hamming-ball radius (HBAA / HB-Classical) or nothing
    seed::Int
    seed_offset::Int                     # per-cell chain ID (for AF pairing across methods)
    samples::Vector{Int}
    cum_oracle::Vector{Int}              # length n_steps
    is_solution::Vector{Bool}
    first_hit_oracle::Union{Int, Nothing}
end

# Oracle subdivision invariant (per DESIGN §6.5):
#   cum_total = cum_counting + cum_grover + cum_classical
# (1 oracle = 1 E(z) query in any layer; setup field removed in 2026-04-28
# refactor — current code has zero state-prep oracle cost across all 5 methods.)
mutable struct OracleCounters
    counting::Int                # quantum counting subroutine
    grover::Int                  # Grover/AA iteration phase oracle
    classical::Int               # classical E(z) lookup (marked-check / propose-eval)
end
OracleCounters() = OracleCounters(0, 0, 0)
total(c::OracleCounters) = c.counting + c.grover + c.classical

#--- 1) HBAA -------------------------------------------------------------
function run_chain_HBAA!(io::IO, seed_offset::Int, Ez::Vector{Float64}, n_qubits::Int,
                              radius::Int, threshold::Float64;
                              T_max::Int, seed::Int,
                              csv_path::String = "",
                              resume::Union{Nothing, ResumeState} = nothing,
                              channel::Union{Nothing, PauliNoiseChannel} = nothing)
    if resume !== nothing
        @warn "HBAA resume not yet implemented — re-running chain from scratch (snapshot at end)" csv=csv_path
    end
    sampler = HBAASampler(
        n_qubits, Ez, radius;
        threshold = threshold,
        seed = seed,
        channel = channel,
    )
    chain = sampler.chain
    counters = OracleCounters()
    # Read per-step quantum/classical/counting deltas directly from the
    # chain's parallel oracle vectors (sha.oracle_grover, sha.oracle_classical,
    # sha.counting_oracle_charge). qADV's sequential_hb_step! pushes each
    # event into all three vectors keeping them aligned per chain event.
    n_count_before = length(chain.counting_events)
    prev_grover    = last(chain.oracle_grover)
    prev_classical = last(chain.oracle_classical)
    samples = Int[]; cum_oracle = Int[]; is_sol = Bool[]
    first_hit = nothing
    step_idx = 0
    while last(chain.oracle_used) < T_max
        step_idx += 1
        result = sequential_hb_step!(chain; T_max_budget = T_max,
                                      channel = sampler.channel)

        # Counting delta: sum of new counting_oracle_charge entries
        n_count_after = length(chain.counting_events)
        per_step_counting = 0
        if n_count_after > n_count_before
            for i in (n_count_before + 1):n_count_after
                per_step_counting += chain.counting_oracle_charge[i]
            end
        end
        n_count_before = n_count_after

        # Grover + classical deltas: vector diff
        grover_now    = last(chain.oracle_grover)
        classical_now = last(chain.oracle_classical)
        per_step_grover    = grover_now    - prev_grover
        per_step_classical = classical_now - prev_classical
        prev_grover    = grover_now
        prev_classical = classical_now

        counters.counting  += per_step_counting
        counters.grover    += per_step_grover
        counters.classical += per_step_classical

        z = result.x
        E_z = result.energy            # cached from the step's marked-check access (no second oracle access)
        is_solution = result.is_hit
        cum_now = total(counters)
        push!(samples, z); push!(cum_oracle, cum_now); push!(is_sol, is_solution)
        if is_solution && first_hit === nothing
            first_hit = cum_now
        end
        write_step_row!(io, seed, step_idx, z, E_z, is_solution,
                         counters.counting, counters.grover, counters.classical)
    end

    # Snapshot-only sidecar (lock 2026-04-30 v1): record final chain state for
    # future resume. Resume restore code is NOT yet implemented for HBAA — the
    # internal walker state (x_walker, M_d_hat cache, counting events) must be
    # restored to support bit-exact continuation; that's left to a follow-up
    # session. For now we just persist the values so they're not lost.
    if !isempty(csv_path)
        last_z = isempty(samples) ? -1 : samples[end]
        save_resume_state(csv_path, ResumeState(
            1,
            counters.counting, counters.grover, counters.classical,
            step_idx,
            last_z,
            last_z < 0 ? 0.0 : Ez[last_z + 1],
            first_hit,
            rng_snapshot(chain.rng),
            Dict{Symbol, Any}(
                :center           => chain.center,        # current walker center
                :hat_k_star       => chain.hat_k_star,    # cached optimal k* (M_d_hat-derived)
                :n_count_events   => length(chain.counting_events),
                :resume_supported => false,
            ),
        ))
    end

    ChainResult(method_label(:HBAA, radius), :HBAA, radius, seed, seed_offset, samples, cum_oracle, is_sol, first_hit)
end

#--- 3) VanillaGrover ----------------------------------------------------------
# Each step is a complete retry-until-marked Grover sample (paper-faithful
# Grover semantics): one full Grover sequence (k* iterations + measurement);
# if the outcome is unmarked, the sequence is rerun. Each failed attempt
# still contributes (k* + 1) oracle calls — k* phase oracles in iterations
# plus 1 oracle for the post-measurement marked-check (1 oracle = 1 E(z)
# query, per DESIGN §6.5). The chain only records the final marked outcome.
# Budget rule (lock 2026-04-29 v2): same as the other methods — `while
# total < T_max` checks BEFORE the step; once a step starts it runs to
# completion (the final retry-until-marked sample). Final cum_oracle is
# therefore ≥ T_max instead of ≤ T_max — uniform with HB-Classical /
# Sparse-RS / GAS-BBHT / Quench. The earlier sample-boundary pre-gate
# `total + cost_per_attempt <= T_max` made vanilla_Grover the only method
# whose chains ended below T_max, breaking the strict cum_oracle ≥ T_max
# completeness criterion.
function run_chain_VanillaGrover!(io::IO, seed_offset::Int, Ez::Vector{Float64}, n_qubits::Int,
                                  threshold::Float64;
                                  T_max::Int, seed::Int,
                                  csv_path::String = "",
                                  resume::Union{Nothing, ResumeState} = nothing,
                                  channel::Union{Nothing, PauliNoiseChannel} = nothing,
                                  n_distinct_hits_target::Int = typemax(Int),
                                  device::Symbol = :cpu,
                                  early_stop_on_first_hit::Bool = false)
    sampler = VanillaGroverSampler(n_qubits, Ez;
        threshold = threshold, seed = seed,
        channel = channel,
    )
    counters = OracleCounters()
    # Streaming refactor 2026-05-01: chain history written to CSV per step, no
    # in-memory vector accumulation. Empty Vector{} returned in ChainResult to
    # keep the type contract; downstream production pipeline reconstructs from
    # CSV via rebuild_aggregate, not from in-memory chain_results.
    last_z = -1
    n_steps_total = 0
    first_hit = nothing
    step_idx = 0
    k_star = max(1, sampler.k_star)

    if resume === nothing
        # Fresh chain: pay the one-shot bootstrap counting oracle.
        counters.counting = sampler.counting_oracle
    else
        # Resume: restore RNG + counters + step_idx from sidecar. The bootstrap
        # counting cost is already inside resume.cum_counting from the previous
        # run — do NOT add `sampler.counting_oracle` again (would double-charge).
        sampler.rng = rng_restore(resume.rng_blob)
        counters.counting  = resume.cum_counting
        counters.grover    = resume.cum_grover
        counters.classical = resume.cum_classical
        step_idx           = resume.step_idx
        first_hit          = resume.first_hit_oracle
    end
    # Distinct-hit early stop (lock 2026-05-01 v2): only triggers when caller
    # explicitly passes n_distinct_hits_target. Default typemax(Int) → never
    # caps on distinct (chain runs full T_max). Removed `min(target, M_total)`
    # default that silently early-stopped on small-M cells.
    target_distinct = n_distinct_hits_target
    distinct_hits = Set{Int}()
    # GPU prebuild (lock 2026-05-02): VanillaGrover threshold is constant for
    # the entire chain (E0 = sampler.threshold), so build the GPU Grover handle
    # once and reuse it across every attempt of every step. Only triggered on
    # the noisy + GPU path; CPU + ideal paths unaffected. GPUGroverEvolution
    # lives inside the qADVCUDAExt package extension — resolve via
    # Base.get_extension since it is not exposed on the main qADV module.
    ge_gpu_cache = if device === :gpu && sampler.channel !== nothing
        ext = Base.get_extension(qADV, :qADVCUDAExt)
        ext === nothing && error(
            "qADVCUDAExt not loaded — make sure `using CUDA` runs before `using qADV`")
        ext.GPUGroverEvolution(n_qubits, Ez, threshold; precision = Float64)
    else
        nothing
    end
    # Per attempt (1 oracle = 1 E(z) query, per DESIGN §6.5):
    #   k_star quantum Grover iterations + 1 classical marked-check
    while total(counters) < T_max && length(distinct_hits) < target_distinct
        step_idx += 1
        attempts = 0
        z = -1
        e_cand = 0.0
        # Pre-step total — used as the baseline for the retry budget cap below.
        # `total(counters)` is constant inside this step (counters update post-step),
        # so subtracting it from T_max gives the remaining budget for THIS step.
        budget_remaining = T_max - total(counters)
        while true
            attempts += 1
            if sampler.channel === nothing
                z_cand = sample_grover(sampler.g, k_star, 1; rng = sampler.rng,
                                         marked_indices = sampler.solution_set)[1]
            elseif ge_gpu_cache !== nothing
                # GPU MCWF noisy Grover — same prep-noise convention as CPU path.
                state = qADV.noisy_grover_search_gpu(ge_gpu_cache, sampler.channel;
                                                         iterations = k_star)
                z_cand = qADV.sample(state, 1; rng = sampler.rng)[1]
            else
                # State-vector MCWF noisy Grover — prep noise on by default.
                state = qADV.noisy_grover_search(sampler.ge, sampler.channel;
                                                     iterations = k_star)
                z_cand = qADV.sample(state, 1; rng = sampler.rng)[1]
            end
            e_cand = Ez[z_cand + 1]                # the attempt's classical marked-check access
            if e_cand <= threshold
                z = z_cand
                break
            end
            # Retry-loop budget cap (lock 2026-04-29 v3): if cumulative cost of
            # `attempts` attempts has met/exceeded the budget left for this step,
            # break with the unmarked candidate. Without this cap a single step
            # could burn 10000 × k_star oracles when P_match is pathologically
            # low (observed max 1M cum_oracle in production pre-fix).
            if attempts * (k_star + 1) >= budget_remaining
                z = z_cand
                break
            end
            if attempts >= 10_000
                z = z_cand
                break
            end
        end
        counters.grover    += attempts * k_star    # quantum Grover iterations
        counters.classical += attempts             # 1 classical marked-check per attempt
        E_z = e_cand                               # cached from the loop's marked-check access (no second oracle access)
        is_solution = E_z <= threshold
        last_z = z
        n_steps_total = step_idx
        if is_solution && first_hit === nothing
            first_hit = total(counters)
        end
        if is_solution
            push!(distinct_hits, z)
        end
        write_step_row!(io, seed, step_idx, z, E_z, is_solution,
                         counters.counting, counters.grover, counters.classical)
        # Early stop on first hit (lock 2026-05-02): when caller wants the
        # chain to terminate as soon as the first marked sample is observed
        # (e.g. NISQ first-hit-or-bust re-run mode). Default false preserves
        # full-budget chain behaviour.
        if early_stop_on_first_hit && is_solution
            break
        end
    end

    # Snapshot for bit-exact resume. VanillaGrover's only mutable state across
    # steps is `sampler.rng` (the bootstrap counting oracle is paid once and
    # already accumulated in `counters.counting`); each Grover sample is
    # independent given the RNG state. Method state dict is empty.
    if !isempty(csv_path)
        save_resume_state(csv_path, ResumeState(
            1,
            counters.counting, counters.grover, counters.classical,
            step_idx,
            last_z,
            last_z < 0 ? 0.0 : Ez[last_z + 1],
            first_hit,
            rng_snapshot(sampler.rng),
            Dict{Symbol, Any}(),
        ))
    end

    ChainResult(method_label(:VanillaGrover, nothing), :VanillaGrover, nothing,
                seed, seed_offset, Int[], Int[], Bool[], first_hit)
end

#--- 4) GASBBHT (BBHT schedule, no counting) --------------------------------
function run_chain_GASBBHT!(io::IO, seed_offset::Int, Ez::Vector{Float64}, n_qubits::Int,
                              threshold::Float64;
                              T_max::Int, seed::Int,
                              csv_path::String = "",
                              resume::Union{Nothing, ResumeState} = nothing,
                              channel::Union{Nothing, PauliNoiseChannel} = nothing,
                              n_distinct_hits_target::Int = typemax(Int),
                              device::Symbol = :cpu,
                              early_stop_on_first_hit::Bool = false)
    if resume !== nothing
        @warn "GASBBHT resume not yet implemented — re-running chain from scratch (snapshot at end)" csv=csv_path
    end
    sampler = GASBBHTSampler(n_qubits, Ez; seed = seed, channel = channel)
    counters = OracleCounters()
    # Streaming refactor 2026-05-01: chain history written to CSV per step,
    # no in-memory vector accumulation. Empty Vector{} returned in ChainResult.
    last_z = -1
    first_hit = nothing
    step_idx = 0
    E_min = minimum(Ez)
    # Distinct-hit early stop (lock 2026-05-01 v2): only when caller explicit.
    target_distinct = n_distinct_hits_target
    distinct_hits = Set{Int}()
    while total(counters) < T_max && length(distinct_hits) < target_distinct
        # Termination guard. Two regimes:
        # - Vanilla minimum-finding (sampler default for non-qADV callers,
        #   threshold_floor=nothing): triggers when GAS converges to argmin Ez,
        #   pad remaining budget with re-measurement of best_z.
        # - Attack-enumeration mode (qADV default, threshold_floor=0.0):
        #   τ clamps at 0 > E_min so this never triggers; chain enumerates
        #   marked set {E < 0} for the full T_max budget.
        if sampler.gas.current_threshold <= E_min
            # Top up budget with classical-style 1 oracle/step (the algorithm has
            # exhausted; remaining budget would be measurements re-confirming
            # the global minimum).
            best_z = sampler.gas.best_z
            best_E = sampler.gas.best_energy
            while total(counters) < T_max
                step_idx += 1
                counters.classical += 1                # padding step: 1 classical re-measurement of best_z
                last_z = best_z
                first_hit === nothing && (first_hit = total(counters))
                write_step_row!(io, seed, step_idx, best_z, best_E, true,
                                 counters.counting, counters.grover, counters.classical)
            end
            break
        end

        step_idx += 1
        result = if sampler.channel === nothing
            step_gas!(sampler.gas)
        elseif device === :gpu
            qADV.noisy_step_gas_gpu!(sampler.gas, sampler.channel)
        else
            qADV.noisy_step_gas!(sampler.gas, sampler.channel)
        end
        z = result.z_out
        k_used = sampler.gas.trajectory[end].k_used
        # Per round (1 oracle = 1 E(z) query, per DESIGN §6.5):
        #   k_used quantum Grover iterations + 1 classical marked-check
        counters.grover    += k_used    # j Grover iterations (j=0 → 0 quantum)
        counters.classical += 1         # 1 classical marked-check per round
        E_z = Ez[z + 1]
        is_solution = E_z <= threshold
        last_z = z
        if is_solution && first_hit === nothing
            first_hit = total(counters)
        end
        if is_solution
            push!(distinct_hits, z)
        end
        write_step_row!(io, seed, step_idx, z, E_z, is_solution,
                         counters.counting, counters.grover, counters.classical)
        # Early stop on first hit (lock 2026-05-02) — see run_chain_VanillaGrover!
        # for rationale. Default false preserves full-budget chain behaviour.
        if early_stop_on_first_hit && is_solution
            break
        end
    end

    # Snapshot-only sidecar (resume restore not implemented yet for GASBBHT).
    if !isempty(csv_path)
        save_resume_state(csv_path, ResumeState(
            1,
            counters.counting, counters.grover, counters.classical,
            step_idx,
            last_z,
            last_z < 0 ? 0.0 : Ez[last_z + 1],
            first_hit,
            rng_snapshot(sampler.gas.rng),
            Dict{Symbol, Any}(
                :best_z              => sampler.gas.best_z,
                :best_E              => sampler.gas.best_energy,
                :current_threshold   => sampler.gas.current_threshold,
                :m_current           => sampler.gas.schedule.m_current,
                :cumulative_queries  => sampler.gas.cumulative_queries,
                :n_trajectory        => length(sampler.gas.trajectory),
                :resume_supported    => false,
            ),
        ))
    end

    ChainResult(method_label(:GASBBHT, nothing), :GASBBHT, nothing,
                seed, seed_offset, Int[], Int[], Bool[], first_hit)
end

#--- 5) SparseRS (1 oracle/sample, paper-faithful single-pixel L0 sampler) ---
# Calls qADV's SparseRSSampler — Croce et al. AAAI 2022 §4 verbatim
# single-pixel L0 attack. Each step: pick new position uniformly from
# H·W − 1 positions, pick new colour uniformly from 2^c RGB cube corners,
# greedy accept-if-improved. 1 oracle / step.
function run_chain_SparseRS!(io::IO, seed_offset::Int, Ez::Vector{Float64}, n_qubits::Int,
                              threshold::Float64;
                              T_max::Int, seed::Int,
                              n_position_bits::Int,
                              color_bits_per_channel::Vector{Int},
                              n_pixels::Int = 1,
                              pixel_layout::Symbol = :independent,
                              p_init::Float64 = 0.3,
                              csv_path::String = "",
                              resume::Union{Nothing, ResumeState} = nothing,
                              n_distinct_hits_target::Int = typemax(Int))
    energy_func = z -> Ez[z + 1]
    sampler = SparseRSSampler(
        n_qubits, energy_func;
        p_init = p_init,
        rescale_schedule = true,
        n_pixels = n_pixels,
        pixel_layout = pixel_layout,
        n_position_bits = n_position_bits,
        color_bits_per_channel = color_bits_per_channel,
        seed = seed,
    )

    counters = OracleCounters()
    # Streaming refactor 2026-05-01: hot loop inlined here (no longer calling
    # sampler.run_chain! which alloced full samples/proposals vectors). Each
    # step: propose -> evaluate -> accept rule -> write CSV row -> distinct
    # check. No in-memory chain history; CSV is the single source of truth.
    #
    # Accept rule (lock 2026-05-01, user spec):
    #   accept proposed_state as new best iff
    #     (proposed_E < best_E)  OR  (proposed_E <= threshold)
    # i.e. update best either when it improves OR when proposal is marked
    # (even if not improving). This lets best hop across distinct marked
    # states, so the "excluded position" rotates and chain finds more
    # distinct marked z when marked states span multiple positions.
    first_hit = nothing
    step_idx = 0
    last_z = -1
    last_E = 0.0

    if resume === nothing
        # Fresh: pick initial_state from a one-shot RNG (deterministic from seed),
        # charge 1 classical for the initial E(z_0) eval.
        rng_init = MersenneTwister(seed)
        initial_state = rand(rng_init, 0:(1 << n_qubits) - 1)
        counters.classical = 1
        best_state = initial_state
        best_E = Ez[initial_state + 1]
    else
        sampler.rng         = rng_restore(resume.rng_blob)
        best_state          = get(resume.method_state, :best_state, resume.last_z)
        best_E              = haskey(resume.method_state, :best_E) ?
                                resume.method_state[:best_E] : Ez[best_state + 1]
        counters.classical  = resume.cum_classical
        step_idx            = resume.step_idx
        first_hit           = resume.first_hit_oracle
    end

    # Distinct-hit early stop (lock 2026-05-01 v2): only when caller explicit.
    target_distinct = n_distinct_hits_target
    distinct_hits = Set{Int}()

    # n_steps_target only used for sparse_rs_p_schedule's rescale denominator
    # (Croce 2022 paper schedule). Does not bound the loop — distinct-hit
    # early stop or T_max bound that.
    n_steps_target = T_max

    while counters.classical < T_max && length(distinct_hits) < target_distinct
        step_idx += 1

        # mutation aggression (Croce 2022 §A.3 schedule)
        p_t = sparse_rs_p_schedule(step_idx, sampler.p_init, n_steps_target;
                                   rescale = sampler.rescale_schedule)
        m_t = max(round(Int, p_t * sampler.n_pixels), 1)

        # propose perturbation of current best_state (excludes best.position)
        proposed_state = qADV.propose(sampler, best_state, m_t)
        proposed_E = Ez[proposed_state + 1]
        counters.classical += 1   # 1 oracle = 1 E(z) call

        is_solution = proposed_E <= threshold

        # Accept rule: improve over best OR proposal is marked
        if proposed_E < best_E || is_solution
            best_state = proposed_state
            best_E = proposed_E
        end

        if is_solution && first_hit === nothing
            first_hit = total(counters)
        end
        if is_solution
            push!(distinct_hits, proposed_state)
        end

        write_step_row!(io, seed, step_idx, proposed_state, proposed_E, is_solution,
                         counters.counting, counters.grover, counters.classical)
        last_z = proposed_state
        last_E = proposed_E
    end

    if !isempty(csv_path)
        save_resume_state(csv_path, ResumeState(
            1,
            counters.counting, counters.grover, counters.classical,
            step_idx,
            last_z,
            last_E,
            first_hit,
            rng_snapshot(sampler.rng),
            Dict{Symbol, Any}(:best_state => best_state, :best_E => best_E),
        ))
    end

    ChainResult(method_label(:SparseRS, nothing), :SparseRS, nothing,
                seed, seed_offset, Int[], Int[], Bool[], first_hit)
end

#--- 6) GASBBHTBH (Bulger 2005 quantum basin hopping) ------------------
# Wraps qADV's GroverAdaptiveSearchWithLocalSearch (BBHT λ=6/5 Grover jump
# + Hamming-1 best-neighbor steepest-descent local search) into the unified
# chain runner interface.
#
# Oracle breakdown per DESIGN §6.5.1 (1 oracle = 1 E(z) query):
#   - cum_oracle_grover    : k_used quantum Grover iterations per round
#   - cum_oracle_classical : 1 marked-check per round + n_qubits per
#                            hill-climb step (read from sampler's
#                            gas_bh.cumulative_classical_queries delta)
#   - cum_oracle_counting  : 0 (GASBBHTBH uses GAS-BBHT, no counting
#                            subroutine; threshold comes from hill-climb
#                            output, not from quantum counting estimate)
function run_chain_GASBBHTBH!(io::IO, seed_offset::Int, Ez::Vector{Float64}, n_qubits::Int,
                                      threshold::Float64;
                                      T_max::Int, seed::Int,
                                      csv_path::String = "",
                                      resume::Union{Nothing, ResumeState} = nothing,
                                      channel::Union{Nothing, PauliNoiseChannel} = nothing)
    if resume !== nothing
        @warn "GASBBHTBH resume not yet implemented — re-running chain from scratch (snapshot at end)" csv=csv_path
    end
    sampler = GASBBHTBHSampler(n_qubits, Ez; seed = seed, channel = channel)
    counters = OracleCounters()
    samples = Int[]; cum_oracle = Int[]; is_sol = Bool[]
    first_hit = nothing
    step_idx = 0
    E_min = minimum(Ez)
    gas = sampler.gas_bh.gas
    prev_classical = 0
    while total(counters) < T_max
        # Termination guard: same two-regime semantics as run_chain_GASBBHT!.
        # Vanilla mode (threshold_floor=nothing) triggers on argmin convergence.
        # Attack-floor mode (qADV default 0.0) never triggers; chain enumerates
        # {E < 0} for the full budget.
        if gas.current_threshold <= E_min
            best_z = gas.best_z
            best_E = gas.best_energy
            while total(counters) < T_max
                step_idx += 1
                counters.classical += 1                # padding step: 1 classical re-measurement of best_z
                push!(samples, best_z); push!(cum_oracle, total(counters)); push!(is_sol, true)
                first_hit === nothing && (first_hit = total(counters))
                write_step_row!(io, seed, step_idx, best_z, best_E, true,
                                 counters.counting, counters.grover, counters.classical)
            end
            break
        end

        step_idx += 1
        result = sampler.channel === nothing ?
            step_gas_bh!(sampler.gas_bh) :
            qADV.noisy_step_gas_bh!(sampler.gas_bh, sampler.channel)
        # On hit: result.improved=true, z_local is the post-hill-climb landing;
        # on miss: z_local == z_grover (from sampler), no hill-climb invoked.
        # We log z_local (the chain's "current state") to samples.
        z = result.exhausted ? gas.best_z : result.z_local
        # Per-step oracle delta (1 oracle = 1 E(z) query, per DESIGN §6.5):
        #   k_used quantum Grover iterations
        #   + 1 classical marked-check (post-Grover-measurement)
        #   + n_classical_step classical hill-climb Ez evals (basin-hopping)
        traj_entry = sampler.gas_bh.trajectory_bh[end]
        k_used = traj_entry.k_used
        cur_classical = sampler.gas_bh.cumulative_classical_queries
        n_classical_step = cur_classical - prev_classical
        prev_classical = cur_classical
        counters.grover    += k_used                      # quantum Grover iterations
        counters.classical += 1 + n_classical_step        # marked-check + hill-climb evals
        E_z = Ez[z + 1]
        is_solution = E_z <= threshold
        push!(samples, z); push!(cum_oracle, total(counters)); push!(is_sol, is_solution)
        if is_solution && first_hit === nothing
            first_hit = total(counters)
        end
        write_step_row!(io, seed, step_idx, z, E_z, is_solution,
                         counters.counting, counters.grover, counters.classical)
    end

    # Snapshot-only sidecar (resume restore not implemented yet for GASBBHTBH).
    if !isempty(csv_path)
        last_z = isempty(samples) ? -1 : samples[end]
        save_resume_state(csv_path, ResumeState(
            1,
            counters.counting, counters.grover, counters.classical,
            step_idx,
            last_z,
            last_z < 0 ? 0.0 : Ez[last_z + 1],
            first_hit,
            rng_snapshot(sampler.gas_bh.gas.rng),
            Dict{Symbol, Any}(
                :best_z                         => gas.best_z,
                :best_E                         => gas.best_energy,
                :current_threshold              => gas.current_threshold,
                :m_current                      => gas.schedule.m_current,
                :cumulative_queries             => gas.cumulative_queries,
                :cumulative_classical_queries   => sampler.gas_bh.cumulative_classical_queries,
                :n_trajectory                   => length(gas.trajectory),
                :n_trajectory_bh                => length(sampler.gas_bh.trajectory_bh),
                :resume_supported               => false,
            ),
        ))
    end

    ChainResult(method_label(:GASBBHTBH, nothing), :GASBBHTBH, nothing, seed, seed_offset, samples, cum_oracle, is_sol, first_hit)
end

#--- 7) HBClassical -------------------------------------------------------
function run_chain_HBClassical!(io::IO, seed_offset::Int, Ez::Vector{Float64}, n_qubits::Int,
                                     radius::Int, threshold::Float64;
                                     T_max::Int, seed::Int,
                                     csv_path::String = "",
                                     resume::Union{Nothing, ResumeState} = nothing)
    sampler = HBClassicalSampler(
        n_qubits, Ez, radius;
        threshold = threshold, seed = seed,
    )
    counters = OracleCounters()
    samples = Int[]; cum_oracle = Int[]; is_sol = Bool[]
    first_hit = nothing
    step_idx = 0

    if resume !== nothing
        # Markovian on (sampler.center, sampler.rng). Restore both + sync the
        # internal oracle_used sentinel so the existing budget check
        # `last(oracle_used) < T_max` continues from T_old, not from 0.
        # ball_indices is a deterministic function of (center, radius, n) and
        # rebuilt here (not stored in sidecar).
        sampler.rng           = rng_restore(resume.rng_blob)
        sampler.center        = resume.last_z
        sampler.ball_indices  = enumerate_hamming_ball(resume.last_z, radius, n_qubits)
        sampler.oracle_used   = [resume.cum_classical]
        sampler.first_hit_oracle = resume.first_hit_oracle
        counters.classical    = resume.cum_classical
        step_idx              = resume.step_idx
        first_hit             = resume.first_hit_oracle
    end

    while last(sampler.oracle_used) < T_max
        step_idx += 1
        result = classical_hb_step!(sampler)
        counters.classical += 1         # 1 classical E lookup/step (ball-uniform sample + eval)
        z = result.x
        E_z = result.energy            # cached from the step's single Ez_ref load (no second oracle access)
        is_solution = result.is_hit
        push!(samples, z); push!(cum_oracle, total(counters)); push!(is_sol, is_solution)
        if is_solution && first_hit === nothing
            first_hit = total(counters)
        end
        write_step_row!(io, seed, step_idx, z, E_z, is_solution,
                         counters.counting, counters.grover, counters.classical)
    end

    if !isempty(csv_path)
        save_resume_state(csv_path, ResumeState(
            1,
            counters.counting, counters.grover, counters.classical,
            step_idx,
            sampler.center,                                  # last z = current walker center
            Ez[sampler.center + 1],
            first_hit,
            rng_snapshot(sampler.rng),
            Dict{Symbol, Any}(),                             # ball_indices reproducible; no extra cache
        ))
    end

    ChainResult(method_label(:HBClassical, radius), :HBClassical, radius, seed, seed_offset, samples, cum_oracle, is_sol, first_hit)
end

#--- 8) Quench-BH (DESIGN §2.2 Q5; Frobenius / Layden 2023 Nature mode) -----
# Only stage 1 method whose `evolve!` does real Trotter state-vector evolution
# — the only one whose `device` kwarg matters. `:cpu` calls
# `run_quench_bh_chain!`; `:gpu` calls `run_quench_bh_chain_gpu` (qADVCUDAExt).
function run_chain_QuenchBH!(io::IO, seed_offset::Int, Ez::Vector{Float64}, n_qubits::Int,
                              threshold::Float64;
                              T_max::Int, seed::Int,
                              device::Symbol = :cpu,
                              csv_path::String = "",
                              resume::Union{Nothing, ResumeState} = nothing,
                              channel::Union{Nothing, PauliNoiseChannel} = nothing)
    sampler = QuenchBHSampler(n_qubits, Ez; seed = seed, channel = channel)
    cum_oracle = Int[]
    is_sol = Bool[]

    # Markovian on (current_z, sampler.rng). On resume: restore RNG + last_z
    # → pass through to the inner chain runner via start_* kwargs so it skips
    # the n_qae bootstrap and continues from T_old.
    initial_state = 0
    start_cc::Int = -1     # -1 sentinel = fresh; non-negative = resume
    start_cg::Int = 0
    start_ccl::Int = 0
    start_step::Int = 0
    start_first_hit::Union{Int, Nothing} = nothing
    if resume !== nothing
        sampler.rng    = rng_restore(resume.rng_blob)
        initial_state  = resume.last_z
        start_cc       = resume.cum_counting
        start_cg       = resume.cum_grover
        start_ccl      = resume.cum_classical
        start_step     = resume.step_idx
        # ResumeState stores first_hit_oracle (cum_oracle at first hit), but
        # the inner runner expects first_hit_index (sample-array index). We
        # cannot reconstruct the index without the full samples array, but if
        # first_hit_oracle is set, it means the chain already had a hit before
        # the snapshot — passing any non-nothing value blocks the inner runner
        # from over-writing it on the next hit. Use 0 as a sentinel "already
        # hit" marker; the run_chain_QuenchBH! caller layer fixes up first_hit
        # for ChainResult below by combining resume + new hits.
        start_first_hit = resume.first_hit_oracle === nothing ? nothing : 0
    end

    result = if device === :gpu
        run_quench_bh_chain_gpu(sampler, initial_state, T_max;
            threshold = threshold, io = io, seed_for_csv = seed,
            cum_oracle_out = cum_oracle, is_solution_out = is_sol,
            start_cum_counting = start_cc, start_cum_grover = start_cg,
            start_cum_classical = start_ccl, start_step_idx = start_step,
            start_first_hit_index = start_first_hit)
    elseif device === :cpu
        run_quench_bh_chain!(sampler, initial_state, T_max;
            threshold = threshold, io = io, seed_for_csv = seed,
            cum_oracle_out = cum_oracle, is_solution_out = is_sol,
            start_cum_counting = start_cc, start_cum_grover = start_cg,
            start_cum_classical = start_ccl, start_step_idx = start_step,
            start_first_hit_index = start_first_hit)
    else
        error("Unsupported device $(device); use :cpu or :gpu")
    end

    # first_hit (cum_oracle at first hit). On resume the inner runner returns
    # first_hit_index pointing inside its NEW samples array; we look up
    # cum_oracle. If resume already had first_hit_oracle, prefer that
    # (chronologically earlier).
    first_hit_new = result.first_hit_index === nothing ? nothing :
                    cum_oracle[result.first_hit_index]
    first_hit = if resume !== nothing && resume.first_hit_oracle !== nothing
        resume.first_hit_oracle
    else
        first_hit_new
    end

    if !isempty(csv_path)
        last_z = isempty(result.samples) ? (resume === nothing ? -1 : resume.last_z) :
                                            result.samples[end]
        last_E = last_z < 0 ? 0.0 : Ez[last_z + 1]
        # cum_* at end: read out from cum_oracle_out (the cum totals written to
        # CSV). Inner runner appends to these arrays; last entry = current cum.
        cum_total_end = isempty(cum_oracle) ? start_cc + start_cg + start_ccl : cum_oracle[end]
        # We need split cum_counting / cum_grover / cum_classical separately;
        # the inner runner does NOT expose these per-step. Reconstruct from
        # sampler bookkeeping: bootstrap counting is sampler.n_qae (paid once
        # at fresh start; resume passes through unchanged in start_cc); the
        # rest of the increment goes to grover (per_sample_oracle) +
        # classical (1 per hill-climb step). We can't perfectly split without
        # logging per-step deltas — use the sidecar to record only the totals
        # captured from the CSV's last row at chain runner exit.
        # Simpler: on chain exit, parse the last row of csv_path to get the
        # split. The last row was just flushed by the inner runner.
        try
            last_row = ""
            open(csv_path, "r") do io2
                for line in eachline(io2)
                    !isempty(strip(line)) && (last_row = line)
                end
            end
            parts = split(last_row, ',')
            if length(parts) >= 9
                cc_end  = parse(Int, strip(parts[6]))
                cg_end  = parse(Int, strip(parts[7]))
                ccl_end = parse(Int, strip(parts[8]))
                step_end = parse(Int, strip(parts[2]))
                save_resume_state(csv_path, ResumeState(
                    1, cc_end, cg_end, ccl_end, step_end,
                    last_z, last_E, first_hit,
                    rng_snapshot(sampler.rng),
                    Dict{Symbol, Any}(),
                ))
            end
        catch e
            @warn "QuenchBH snapshot save failed (chain still complete)" csv=csv_path exception=(e, catch_backtrace())
        end
    end

    ChainResult(method_label(:QuenchBH, nothing), :QuenchBH, nothing, seed,
                seed_offset, result.samples, cum_oracle, is_sol, first_hit)
end

#--- 9) Quench-T-BH (DESIGN §2.2 Q6; paper2 §sec:engine direct-field threshold mode) -
function run_chain_QuenchTBH!(io::IO, seed_offset::Int, Ez::Vector{Float64}, n_qubits::Int,
                               threshold::Float64;
                               T_max::Int, seed::Int,
                               device::Symbol = :cpu,
                               csv_path::String = "",
                               resume::Union{Nothing, ResumeState} = nothing)
    # Defaults (locked spec 2026-04-28):
    #   c_init=1.0, c_step=0.1, c_max=2.0
    #   t = 7n auto from paper2 Theorem 1 (C_2 ≈ 7, M_d=1, d=2)
    # c_max=2.0 requires n ≥ 5 (so c/√n < 1). For tiny n the ctor throws.
    sampler = QuenchTBHSampler(n_qubits, Ez; seed = seed)
    cum_oracle = Int[]
    is_sol = Bool[]

    initial_state = 0
    start_cc::Int = -1
    start_cg::Int = 0
    start_ccl::Int = 0
    start_step::Int = 0
    start_first_hit::Union{Int, Nothing} = nothing
    if resume !== nothing
        sampler.rng    = rng_restore(resume.rng_blob)
        initial_state  = resume.last_z
        start_cc       = resume.cum_counting
        start_cg       = resume.cum_grover
        start_ccl      = resume.cum_classical
        start_step     = resume.step_idx
        start_first_hit = resume.first_hit_oracle === nothing ? nothing : 0
    end

    result = if device === :gpu
        run_quench_t_bh_chain_gpu(sampler, initial_state, T_max;
            threshold = threshold, io = io, seed_for_csv = seed,
            cum_oracle_out = cum_oracle, is_solution_out = is_sol,
            start_cum_counting = start_cc, start_cum_grover = start_cg,
            start_cum_classical = start_ccl, start_step_idx = start_step,
            start_first_hit_index = start_first_hit)
    elseif device === :cpu
        run_quench_t_bh_chain!(sampler, initial_state, T_max;
            threshold = threshold, io = io, seed_for_csv = seed,
            cum_oracle_out = cum_oracle, is_solution_out = is_sol,
            start_cum_counting = start_cc, start_cum_grover = start_cg,
            start_cum_classical = start_ccl, start_step_idx = start_step,
            start_first_hit_index = start_first_hit)
    else
        error("Unsupported device $(device); use :cpu or :gpu")
    end

    first_hit_new = result.first_hit_index === nothing ? nothing :
                    cum_oracle[result.first_hit_index]
    first_hit = if resume !== nothing && resume.first_hit_oracle !== nothing
        resume.first_hit_oracle
    else
        first_hit_new
    end

    if !isempty(csv_path)
        last_z = isempty(result.samples) ? (resume === nothing ? -1 : resume.last_z) :
                                            result.samples[end]
        last_E = last_z < 0 ? 0.0 : Ez[last_z + 1]
        try
            last_row = ""
            open(csv_path, "r") do io2
                for line in eachline(io2)
                    !isempty(strip(line)) && (last_row = line)
                end
            end
            parts = split(last_row, ',')
            if length(parts) >= 9
                cc_end  = parse(Int, strip(parts[6]))
                cg_end  = parse(Int, strip(parts[7]))
                ccl_end = parse(Int, strip(parts[8]))
                step_end = parse(Int, strip(parts[2]))
                save_resume_state(csv_path, ResumeState(
                    1, cc_end, cg_end, ccl_end, step_end,
                    last_z, last_E, first_hit,
                    rng_snapshot(sampler.rng),
                    Dict{Symbol, Any}(),
                ))
            end
        catch e
            @warn "QuenchTBH snapshot save failed (chain still complete)" csv=csv_path exception=(e, catch_backtrace())
        end
    end

    ChainResult(method_label(:QuenchTBH, nothing), :QuenchTBH, nothing, seed,
                seed_offset, result.samples, cum_oracle, is_sol, first_hit)
end

#==============================================================================#
# Aggregation: per (method, T_readout) → mean unique, ASR, first-hit stats
#==============================================================================#

"""
    unique_at_budget(samples, cum_oracle, T) -> Int

Number of distinct *solutions* observed in samples up to (inclusive) cumulative
oracle T. Caller filters by `is_solution` upstream — here we just count
distinct values in the prefix. (We pass solution-only samples in.)
"""
function unique_at_budget(samples::Vector{Int}, cum_oracle::Vector{Int}, T::Int)::Int
    n = 0
    seen = Set{Int}()
    @inbounds for i in 1:length(cum_oracle)
        cum_oracle[i] > T && break
        if !(samples[i] in seen)
            push!(seen, samples[i])
            n += 1
        end
    end
    n
end

"""
    aggregate_chains(chain_results, T_readouts) -> Vector{NamedTuple}

For each (method, T_readout): mean unique solutions, std, ASR, first-hit stats.
"""
function aggregate_chains(chain_results::Vector{ChainResult}, T_readouts::Vector{Int})
    rows = NamedTuple[]
    methods = unique(r.method for r in chain_results)
    for m in methods
        m_chains = filter(r -> r.method == m, chain_results)
        n_seeds = length(m_chains)
        for T in T_readouts
            uniques = Int[]
            for cr in m_chains
                # Solution-only sample stream: filter `samples` by `is_solution`
                sol_samples = Int[]
                sol_cumoracle = Int[]
                @inbounds for i in 1:length(cr.samples)
                    if cr.is_solution[i]
                        push!(sol_samples, cr.samples[i])
                        push!(sol_cumoracle, cr.cum_oracle[i])
                    end
                end
                push!(uniques, unique_at_budget(sol_samples, sol_cumoracle, T))
            end
            mean_u = isempty(uniques) ? 0.0 : mean(uniques)
            std_u  = (length(uniques) > 1) ? std(uniques) : 0.0
            # Bootstrap CI (per seed)
            if length(uniques) >= 2
                lo, hi = bootstrap_mean_ci(uniques; n_bootstrap = 1000, alpha = 0.05)
            else
                lo = mean_u; hi = mean_u
            end
            # First-hit stats
            hit_oracle_arr = [cr.first_hit_oracle for cr in m_chains
                              if cr.first_hit_oracle !== nothing &&
                                 cr.first_hit_oracle <= T]
            n_hit = length(hit_oracle_arr)
            ASR = n_hit / n_seeds
            mean_fh = isempty(hit_oracle_arr) ? NaN : mean(hit_oracle_arr)
            med_fh  = isempty(hit_oracle_arr) ? NaN : median(hit_oracle_arr)
            push!(rows, (
                method                = m,                   # already a String label (post-2026-04-28 schema)
                T_readout             = T,
                mean_unique           = mean_u,
                std_unique            = std_u,
                unique_ci_lo          = lo,
                unique_ci_hi          = hi,
                ASR_at_T              = ASR,
                mean_first_hit_oracle = mean_fh,
                median_first_hit_oracle = med_fh,
                n_hit_runs            = n_hit,
                n_seeds               = n_seeds,
            ))
        end
    end
    rows
end

"""
    bootstrap_mean_ci(x; n_bootstrap, alpha) -> (lo, hi)

Percentile bootstrap CI on the sample mean. Defaults: 1000 resamples, α=0.05.
"""
function bootstrap_mean_ci(x::Vector; n_bootstrap::Int = 1000, alpha::Float64 = 0.05,
                            rng::AbstractRNG = MersenneTwister(0))
    n = length(x)
    means = Vector{Float64}(undef, n_bootstrap)
    @inbounds for b in 1:n_bootstrap
        s = 0.0
        for _ in 1:n
            s += x[rand(rng, 1:n)]
        end
        means[b] = s / n
    end
    sort!(means)
    lo = means[max(1, ceil(Int, alpha / 2 * n_bootstrap))]
    hi = means[min(n_bootstrap, ceil(Int, (1 - alpha / 2) * n_bootstrap))]
    (lo, hi)
end

#==============================================================================#
# AF table — method-pair ratios with bootstrap CI
#==============================================================================#

"""
    compute_af_table(chain_results, method_pairs, T_readouts; n_bootstrap, alpha)
        -> Vector{NamedTuple}

For each (numerator, denominator, label, T_readout): compute three flavours of
AF — `:total` (cumulative unique solutions ratio), `:cold_start` (first-hit
oracle ratio), `:post_hit` (rate after first hit) — with bootstrap CIs
(percentile method, paired chains where seeds align).
"""
function compute_af_table(chain_results::Vector{ChainResult},
                            method_pairs::Vector,
                            T_readouts::Vector{Int};
                            n_bootstrap::Int = 1000, alpha::Float64 = 0.05,
                            rng::AbstractRNG = MersenneTwister(0))
    rows = NamedTuple[]
    # Pair on seed_offset (per-cell chain ID), not absolute seed — different
    # methods get different absolute seeds (per-method offset to avoid RNG
    # collision) but the same `seed_offset` within a cell maps "seed 1 of
    # method A" ↔ "seed 1 of method B" for paired AF.
    # 2026-04-28 schema: keys use String labels (e.g. "HBAA_d5") not Symbols.
    by_method_offset = Dict{Tuple{String, Int}, ChainResult}()
    for cr in chain_results
        by_method_offset[(cr.method, cr.seed_offset)] = cr
    end

    for (num_m, den_m, label) in method_pairs
        offsets = sort(unique(cr.seed_offset for cr in chain_results
                                if cr.method == num_m || cr.method == den_m))
        # Filter offsets where both chains exist
        offsets = filter(o -> haskey(by_method_offset, (num_m, o)) &&
                              haskey(by_method_offset, (den_m, o)), offsets)
        isempty(offsets) && continue

        for T in T_readouts, mt in (:total, :cold_start, :post_hit)
            num_vals = Float64[]; den_vals = Float64[]
            for o in offsets
                num_v = _af_metric(by_method_offset[(num_m, o)], T, mt)
                den_v = _af_metric(by_method_offset[(den_m, o)], T, mt)
                push!(num_vals, num_v); push!(den_vals, den_v)
            end
            af_mean_v, lo_v, hi_v = _bootstrap_af(num_vals, den_vals, mt;
                                                    n_bootstrap = n_bootstrap,
                                                    alpha = alpha, rng = rng)
            push!(rows, (
                numerator   = num_m,                # String label
                denominator = den_m,                # String label
                label       = String(label),        # pair-name Symbol → String for CSV
                T_readout   = T,
                metric_type = String(mt),
                af_mean     = af_mean_v,
                af_ci_lo    = lo_v,
                af_ci_hi    = hi_v,
            ))
        end
    end
    rows
end

# AF metric per chain at a given T_readout
function _af_metric(cr::ChainResult, T::Int, mt::Symbol)
    if mt == :total || mt == :post_hit
        # Solution-only stream
        sol_samples = Int[]; sol_cumoracle = Int[]
        first_hit = cr.first_hit_oracle === nothing ? nothing : cr.first_hit_oracle
        @inbounds for i in 1:length(cr.samples)
            if cr.is_solution[i]
                push!(sol_samples, cr.samples[i]); push!(sol_cumoracle, cr.cum_oracle[i])
            end
        end
        if mt == :total
            return Float64(unique_at_budget(sol_samples, sol_cumoracle, T))
        else  # :post_hit
            # Unique found AFTER first_hit, by post-budget T
            if first_hit === nothing
                return 0.0
            end
            post_samples = Int[]; post_cum = Int[]
            for i in 1:length(sol_samples)
                if sol_cumoracle[i] >= first_hit
                    # Account oracles since first hit
                    push!(post_samples, sol_samples[i])
                    push!(post_cum, sol_cumoracle[i] - first_hit)
                end
            end
            return Float64(unique_at_budget(post_samples, post_cum, T))
        end
    elseif mt == :cold_start
        # First-hit oracle (or T if not hit by T)
        if cr.first_hit_oracle === nothing || cr.first_hit_oracle > T
            return Float64(T)    # censored: chain didn't hit by T
        end
        return Float64(cr.first_hit_oracle)
    else
        error("unknown metric_type: $mt")
    end
end

function _bootstrap_af(num_vals::Vector{Float64}, den_vals::Vector{Float64},
                        mt::Symbol;
                        n_bootstrap::Int, alpha::Float64,
                        rng::AbstractRNG)
    n = length(num_vals)
    n == 0 && return (NaN, NaN, NaN)
    # Compute "advantage" so larger = better-quantum
    af = (mt == :cold_start) ?
          (mean(den_vals) / max(mean(num_vals), 1e-12)) :
          (mean(num_vals) / max(mean(den_vals), 1e-12))
    # Bootstrap (paired)
    af_samples = Vector{Float64}(undef, n_bootstrap)
    for b in 1:n_bootstrap
        idx = [rand(rng, 1:n) for _ in 1:n]
        nv = mean(num_vals[idx]); dv = mean(den_vals[idx])
        af_samples[b] = (mt == :cold_start) ?
                         (dv / max(nv, 1e-12)) :
                         (nv / max(dv, 1e-12))
    end
    sort!(af_samples)
    lo = af_samples[max(1, ceil(Int, alpha / 2 * n_bootstrap))]
    hi = af_samples[min(n_bootstrap, ceil(Int, (1 - alpha / 2) * n_bootstrap))]
    (af, lo, hi)
end

#==============================================================================#
# Documentation generators (README + summary + metadata)
#==============================================================================#

function _git_commit(dir::AbstractString)
    try
        out = read(pipeline(`git -C $dir rev-parse HEAD`; stderr = devnull), String)
        return strip(out)
    catch
        return "unknown"
    end
end

function _ez_sha256(Ez::Vector{Float64})::String
    bytes2hex(sha256(reinterpret(UInt8, Ez)))
end

function write_metadata_json(path::AbstractString, Ez::Vector{Float64},
                              config::NamedTuple, env::NamedTuple)
    data = Dict(
        "config"           => Dict(string(k) => v for (k, v) in pairs(config)),
        "env"              => Dict(string(k) => v for (k, v) in pairs(env)),
        "Ez_sha256"        => _ez_sha256(Ez),
        "Ez_length"        => length(Ez),
        "M_marked"         => count(e -> e <= config.threshold, Ez),
        "density"          => count(e -> e <= config.threshold, Ez) / length(Ez),
        "ball_sizes"       => Dict(r => sum(binomial(config.n_qubits, k) for k in 0:r)
                                    for r in config.radii),
    )
    open(path, "w") do io
        JSON.print(io, data, 2)
    end
end

function write_readme_md(path::AbstractString, config::NamedTuple,
                          metadata::Dict, env::NamedTuple)
    open(path, "w") do io
        println(io, "# Cell — generated by run_neurips_pipeline.jl")
        println(io)
        println(io, "**Generated**: ", env.timestamp)
        println(io, "**Host**: ", env.host)
        println(io, "**User**: ", env.user)
        println(io)
        println(io, "## How this data was generated")
        println(io)
        println(io, "Script: `qADV/scripts/run_neurips_pipeline.jl`")
        println(io)
        println(io, "```julia")
        println(io, "using qADV")
        println(io, "include(\"scripts/run_neurips_pipeline.jl\")")
        println(io, "Ez = h5read(", repr(get(metadata, "Ez_path", "<path>")), ", \"Ez\")")
        println(io, "run_neurips_pipeline(")
        println(io, "    Ez, ", config.n_qubits, ";")
        println(io, "    methods = ", String.(collect(config.methods)), ",")
        println(io, "    radii = ", config.radii, ",")
        println(io, "    T_max = ", config.T_max, ",")
        println(io, "    T_readouts = ", config.T_readouts, ",")
        println(io, "    n_seeds = ", config.n_seeds, ",")
        println(io, "    master_seed = ", config.master_seed, ",")
        println(io, "    output_dir = ", repr(config.output_dir), ",")
        println(io, ")")
        println(io, "```")
        println(io)
        println(io, "## Input")
        println(io)
        println(io, "- n_qubits: ", config.n_qubits)
        println(io, "- N: ", 1 << config.n_qubits)
        println(io, "- radii (d): ", config.radii)
        println(io, "- threshold: ", config.threshold)
        println(io, "- |S| (marked): ", get(metadata, "M_marked", "?"))
        println(io, "- density ρ: ", get(metadata, "density", "?"))
        println(io, "- ball sizes |B_d| per d: ", get(metadata, "ball_sizes", "?"))
        println(io, "- Ez SHA256: ", get(metadata, "Ez_sha256", "?"))
        println(io)
        println(io, "## Environment")
        println(io)
        println(io, "- Julia: ", env.julia_version)
        println(io, "- qADV git: ", env.qADV_git)
        println(io, "- nthreads: ", env.threads)
        println(io)
        println(io, "## Output files")
        println(io)
        println(io, "| Path | Schema | Generated |")
        println(io, "|---|---|---|")
        println(io, "| `raw/chain_history_<method>_<seed>.csv` | per-step append | step-by-step (red line #3) |")
        println(io, "| `aggregate/aggregate.csv` | (method, T_readout) → unique/ASR/first-hit | post-hoc |")
        println(io, "| `aggregate/af_table.csv` | (numerator, denominator, T_readout, metric_type) → AF + CI | post-hoc |")
        println(io, "| `aggregate/successful_solutions.csv` | (method, seed, step, z, cum_oracle) | post-hoc |")
        println(io, "| `summary.md` | human-readable summary | post-hoc |")
        println(io, "| `metadata.json` | machine-readable config dump | up-front |")
        println(io)
        println(io, "## Red-line compliance")
        println(io, "- ✓ Step-by-step append (CLAUDE.md red line #3)")
        println(io, "- ✓ Oracle-honest counting cost (FR §5.5)")
        println(io, "- ✓ Noiseless-only (FR §5.3 NISQ deferred)")
    end
end

function write_summary_md(path::AbstractString, agg_rows::Vector,
                            af_rows::Vector, config::NamedTuple,
                            metadata::Dict)
    open(path, "w") do io
        println(io, "# Cell summary")
        println(io)
        println(io, "Density ρ = ", get(metadata, "density", "?"))
        println(io, "n=", config.n_qubits, ", d=", config.radii,
                ", T_max=", config.T_max, ", n_seeds=", config.n_seeds)
        println(io)
        println(io, "## Aggregate (per method, last T_readout)")
        println(io)
        println(io, "| Method | T_readout | mean_unique | ASR | mean_first_hit_oracle |")
        println(io, "|---|---|---|---|---|")
        T_last = config.T_readouts[end]
        for r in agg_rows
            r.T_readout == T_last || continue
            println(io, "| ", r.method, " | ", r.T_readout, " | ",
                    @sprintf("%.2f", r.mean_unique), " | ",
                    @sprintf("%.3f", r.ASR_at_T), " | ",
                    isnan(r.mean_first_hit_oracle) ? "NaN" : @sprintf("%.0f", r.mean_first_hit_oracle),
                    " |")
        end
        println(io)
        println(io, "## AF table (last T_readout, total metric)")
        println(io)
        println(io, "| numerator / denominator | label | AF | 95% CI |")
        println(io, "|---|---|---|---|")
        for r in af_rows
            r.T_readout == T_last || continue
            r.metric_type == "total" || continue
            println(io, "| ", r.numerator, " / ", r.denominator, " | ", r.label,
                    " | ", @sprintf("%.3f", r.af_mean),
                    " | (", @sprintf("%.3f", r.af_ci_lo), ", ",
                          @sprintf("%.3f", r.af_ci_hi), ") |")
        end
    end
end

#==============================================================================#
# Successful solutions extract
#==============================================================================#

function write_successful_solutions_csv(path::AbstractString, chain_results::Vector{ChainResult})
    open(path, "w") do io
        println(io, "method,seed,step,z,cum_oracle,E_z,is_solution")
        for cr in chain_results
            for i in 1:length(cr.samples)
                cr.is_solution[i] || continue
                println(io, cr.method, ",", cr.seed, ",", i, ",", cr.samples[i], ",",
                        cr.cum_oracle[i], ",NaN,true")
            end
        end
    end
end

#==============================================================================#
# Aggregate CSV writer (no DataFrames dep)
#==============================================================================#

function write_aggregate_csv(path::AbstractString, rows::Vector)
    isempty(rows) && (open(io -> println(io, ""), path, "w"); return nothing)
    open(path, "w") do io
        keys_str = join(keys(rows[1]), ",")
        println(io, keys_str)
        for r in rows
            println(io, join((string(getfield(r, k)) for k in keys(rows[1])), ","))
        end
    end
end

function write_af_csv(path::AbstractString, rows::Vector)
    write_aggregate_csv(path, rows)
end

#==============================================================================#
# Top-level pipeline
#==============================================================================#

"""
    run_neurips_pipeline(Ez, n_qubits; ...) -> NamedTuple

End-to-end NeurIPS production pipeline. See FR §11.1 for the full kwargs reference.

# Required
- `Ez::Vector{Float64}`: landscape (length 2^n_qubits)
- `n_qubits::Int`

# Keywords
- `methods::Tuple/Vector{Symbol} = DEFAULT_METHODS`
- `radius::Int = 5`
- `threshold::Float64 = 0.0`
- `T_max::Int = 10_000`
- `T_readouts::Vector{Int} = [100, 200, 500, 1000, 2000, 3000, 5000, 7000, 10000]`
- `n_seeds::Int = 10`
- `master_seed::Int = 0`
- `output_dir::AbstractString`  (required)
- `metadata::Dict = Dict()`
- `parallel::Bool = true`  (Threads.@threads over (method, seed) pairs)
- `method_pairs::Vector = DEFAULT_METHOD_PAIRS`

# Returns
NamedTuple with `aggregate`, `af_table`, `chain_results`, `output_dir`.
"""
function run_neurips_pipeline(
    Ez::Vector{Float64}, n_qubits::Int;
    n_position_bits::Int,
    color_bits_per_channel::Vector{Int},
    n_pixels::Int = 1,
    pixel_layout::Symbol = :independent,
    methods = DEFAULT_METHODS,
    radii::Vector{Int} = [5],
    threshold::Float64 = 0.0,
    T_max::Int = 10_000,
    T_readouts::Vector{Int} = [100, 200, 500, 1000, 2000, 3000, 5000, 7000, 10000],
    n_seeds::Int = 10,
    master_seed::Int = 0,
    sparse_rs_p_init::Float64 = 0.3,
    output_dir::AbstractString,
    metadata::Dict = Dict(),
    parallel::Bool = false,
    method_pairs::Vector = DEFAULT_METHOD_PAIRS,
    merge_existing_raw::Bool = false,
    device::Symbol = :cpu,
)
    methods_vec = collect(Symbol, methods)
    @assert length(Ez) == 1 << n_qubits "Ez length mismatch"
    @assert all(m in METHOD_REGISTRY for m in methods_vec) "Unknown method in $methods_vec"
    @assert T_max >= maximum(T_readouts) "T_max < max(T_readouts)"
    @assert !isempty(radii) "radii must contain at least one value (used by HBAA / HB-Classical)"
    mkpath(output_dir)
    mkpath(joinpath(output_dir, "raw"))
    mkpath(joinpath(output_dir, "aggregate"))

    # Cross-product (method, radius): d-dependent methods get one chain per
    # radius; non-d-dependent methods run once with radius=nothing.
    method_specs = expand_method_specs(methods_vec, radii)

    M_marked = count(e -> e <= threshold, Ez)
    rho = M_marked / length(Ez)
    @info "Cell pipeline" n_qubits radii M_marked density=rho n_specs=length(method_specs)

    # Configuration record
    config = (
        n_qubits = n_qubits, radii = radii, threshold = threshold,
        T_max = T_max, T_readouts = T_readouts,
        n_seeds = n_seeds, master_seed = master_seed,
        sparse_rs_p_init = sparse_rs_p_init,
        methods = methods_vec,
        method_specs = method_specs,
        output_dir = output_dir,
    )

    # Environment
    env = (
        timestamp = format(now(), "yyyy-mm-ddTHH:MM:SS"),
        host = gethostname(), user = get(ENV, "USER", "unknown"),
        julia_version = string(VERSION),
        qADV_git = _git_commit(normpath(joinpath(@__DIR__, ".."))),
        threads = nthreads(),
    )

    # Up-front: metadata + README
    write_metadata_json(joinpath(output_dir, "metadata.json"), Ez, config, env)
    write_readme_md(joinpath(output_dir, "README.md"), config,
                     Dict("Ez_sha256" => _ez_sha256(Ez), "M_marked" => M_marked,
                          "density" => rho,
                          "ball_sizes" => Dict(r => sum(binomial(n_qubits, k) for k in 0:r) for r in radii),
                          "Ez_path" => get(metadata, "Ez_path", "<not provided>"),
                          ), env)

    # Run each (method-spec, seed) chain — serial by default for deterministic
    # output ordering (parallelism risks output interleaving in CSV / log).
    # method_specs is the cross-product: d-dependent methods × radii + non-d
    # methods (radius=nothing). Each spec gets its own display label that
    # appears in the chain CSV filename + aggregate.csv :method column.
    chain_results = ChainResult[]
    new_labels = Set{String}()    # track labels run THIS round (for merge_existing_raw)
    for spec in method_specs
        method, spec_radius = spec
        spec_label = method_label(method, spec_radius)
        push!(new_labels, spec_label)
        for seed_offset in 1:n_seeds
            chain_seed = master_seed * 10_000 + seed_offset + _method_seed_offset(spec)
            csv_path = joinpath(output_dir, "raw",
                "chain_history_$(spec_label)_seed$(chain_seed).csv")
            io = open_chain_csv(csv_path)
            try
                cr = _dispatch_chain(spec, io, seed_offset,
                                     Ez, n_qubits, threshold;
                                     T_max = T_max, seed = chain_seed,
                                     sparse_rs_p_init = sparse_rs_p_init,
                                     n_position_bits = n_position_bits,
                                     color_bits_per_channel = color_bits_per_channel,
                                     n_pixels = n_pixels,
                                     pixel_layout = pixel_layout,
                                     device = device)
                push!(chain_results, cr)
            finally
                close(io)
            end
        end
    end

    # If resume-overwrite mode: also pull in chains whose label we did NOT
    # rerun this round, so the rewritten aggregate.csv / af_table.csv reflect
    # the union (new chains + cached). Filename format:
    # chain_history_<label>_seed<N>.csv where <label> matches a method_label()
    # output (may contain hyphens, underscores, digits).
    if merge_existing_raw
        raw_dir = joinpath(output_dir, "raw")
        if isdir(raw_dir)
            for fn in readdir(raw_dir)
                m = match(r"^chain_history_(.+?)_seed(-?\d+)\.csv$", fn)
                m === nothing && continue
                cached_label = m.captures[1]
                cached_label in new_labels && continue   # already ran this round
                seed = parse(Int, m.captures[2])
                spec = _label_to_spec(cached_label)
                spec === nothing && continue
                seed_offset = (seed - _method_seed_offset(spec)) % 10_000
                seed_offset <= 0 && (seed_offset = seed - _method_seed_offset(spec))
                cr = _read_chain_csv(joinpath(raw_dir, fn), spec, seed, seed_offset)
                push!(chain_results, cr)
            end
        end
    end

    # Aggregate + AF
    agg_rows = aggregate_chains(chain_results, T_readouts)
    af_rows  = compute_af_table(chain_results, method_pairs, T_readouts)
    write_aggregate_csv(joinpath(output_dir, "aggregate", "aggregate.csv"), agg_rows)
    write_af_csv(joinpath(output_dir, "aggregate", "af_table.csv"), af_rows)
    write_successful_solutions_csv(
        joinpath(output_dir, "aggregate", "successful_solutions.csv"),
        chain_results,
    )
    write_summary_md(joinpath(output_dir, "summary.md"),
                       agg_rows, af_rows, config,
                       Dict("density" => rho))

    return (
        aggregate = agg_rows,
        af_table = af_rows,
        chain_results = chain_results,
        output_dir = output_dir,
    )
end

# Per-spec seed offset (so different (method, radius) pairs don't collide on
# the same seed). 2026-04-28 schema: spec is (method::Symbol, radius::Union{Int, Nothing}).
# Different radii of the same method get different offsets so HBAA_d3 / d5 / d7
# chains within one cell are RNG-independent.
function _method_seed_offset(spec::Tuple{Symbol, Union{Int, Nothing}})
    method, radius = spec
    base = method === :HBAA ? 0 :
           method === :VanillaGrover ? 2_000_000 :
           method === :GASBBHT ? 3_000_000 :
           method === :SparseRS ? 4_000_000 :
           method === :HBClassical ? 5_000_000 :
           method === :GASBBHTBH ? 6_000_000 :
           method === :QuenchBH ? 7_000_000 :
           method === :QuenchTBH ? 8_000_000 :
           error("unknown method: $method")
    radius === nothing && return base
    return base + radius * 100_000
end

# Inverse of method_label: parse a chain CSV's <label> back into a spec.
# Returns nothing if the label doesn't match any known method.
function _label_to_spec(label::AbstractString)
    # First try plain (no _d suffix): non-d-dependent methods
    for (sym, name) in METHOD_DISPLAY_NAME
        if !(sym in D_DEPENDENT_METHODS) && label == name
            return (sym, nothing)
        end
    end
    # Then try d-dependent: "<base>_d<radius>"
    for (sym, name) in METHOD_DISPLAY_NAME
        if sym in D_DEPENDENT_METHODS
            prefix = "$(name)_d"
            if startswith(label, prefix)
                radius_str = label[length(prefix)+1:end]
                radius = tryparse(Int, radius_str)
                radius === nothing && continue
                return (sym, radius)
            end
        end
    end
    return nothing
end

function _dispatch_chain(spec::Tuple{Symbol, Union{Int, Nothing}}, io, seed_offset::Int,
                          Ez, n_qubits, threshold;
                          T_max, seed,
                          sparse_rs_p_init::Float64 = 0.3,
                          n_position_bits::Int,
                          color_bits_per_channel::Vector{Int},
                          n_pixels::Int = 1,
                          pixel_layout::Symbol = :independent,
                          device::Symbol = :cpu,
                          csv_path::String = "",
                          resume::Union{Nothing, ResumeState} = nothing,
                          channel::Union{Nothing, PauliNoiseChannel} = nothing,
                          n_distinct_hits_target::Int = typemax(Int),
                          early_stop_on_first_hit::Bool = false)
    # `device` only changes Quench-BH / Quench-T-BH (the only methods that do
    # real Trotter state-vector evolution). The other 6 methods are closed-form
    # analytic samplers (HBAA / VanillaGrover / GASBBHT / GASBBHTBH) or pure
    # classical (SparseRS / HBClassical) — they are O(1) or O(n) per step on
    # CPU and don't benefit from GPU dispatch.
    #
    # `channel` (NISQ benchmark): non-nothing switches the 5 quantum methods
    # (HBAA / VanillaGrover / GASBBHT / GASBBHTBH / QuenchBH) to state-vector
    # MCWF noisy backends. Classical methods (SparseRS / HBClassical) ignore
    # the channel — Pauli noise has no effect on classical proposals.
    method, radius = spec
    if method === :HBAA
        radius === nothing && error(":HBAA requires a radius")
        return run_chain_HBAA!(io, seed_offset, Ez, n_qubits, radius, threshold;
            T_max = T_max, seed = seed,
            csv_path = csv_path, resume = resume, channel = channel)
    elseif method === :VanillaGrover
        return run_chain_VanillaGrover!(io, seed_offset, Ez, n_qubits, threshold;
            T_max = T_max, seed = seed,
            csv_path = csv_path, resume = resume, channel = channel,
            n_distinct_hits_target = n_distinct_hits_target,
            device = device, early_stop_on_first_hit = early_stop_on_first_hit)
    elseif method === :GASBBHT
        return run_chain_GASBBHT!(io, seed_offset, Ez, n_qubits, threshold;
            T_max = T_max, seed = seed,
            csv_path = csv_path, resume = resume, channel = channel,
            n_distinct_hits_target = n_distinct_hits_target,
            device = device, early_stop_on_first_hit = early_stop_on_first_hit)
    elseif method === :SparseRS
        return run_chain_SparseRS!(io, seed_offset, Ez, n_qubits, threshold;
            T_max = T_max, seed = seed, p_init = sparse_rs_p_init,
            n_position_bits = n_position_bits,
            color_bits_per_channel = color_bits_per_channel,
            n_pixels = n_pixels,
            pixel_layout = pixel_layout,
            csv_path = csv_path, resume = resume,
            n_distinct_hits_target = n_distinct_hits_target)
    elseif method === :HBClassical
        radius === nothing && error(":HBClassical requires a radius")
        return run_chain_HBClassical!(io, seed_offset, Ez, n_qubits, radius, threshold;
            T_max = T_max, seed = seed,
            csv_path = csv_path, resume = resume)
    elseif method === :GASBBHTBH
        return run_chain_GASBBHTBH!(io, seed_offset, Ez, n_qubits, threshold;
            T_max = T_max, seed = seed,
            csv_path = csv_path, resume = resume, channel = channel)
    elseif method === :QuenchBH
        return run_chain_QuenchBH!(io, seed_offset, Ez, n_qubits, threshold;
            T_max = T_max, seed = seed, device = device,
            csv_path = csv_path, resume = resume, channel = channel)
    elseif method === :QuenchTBH
        return run_chain_QuenchTBH!(io, seed_offset, Ez, n_qubits, threshold;
            T_max = T_max, seed = seed, device = device,
            csv_path = csv_path, resume = resume)
    else
        error("unknown method: $method")
    end
end

#==============================================================================#
# Rebuild aggregate from raw/ (FR §11.2: pure post-hoc derivation, no rerun)
#==============================================================================#

"""
    rebuild_aggregate(output_dir; T_readouts) -> NamedTuple

Re-derive the cell's `aggregate.csv` + `af_table.csv` + `successful_solutions.csv`
from `raw/chain_history_*.csv`. Triggered when adding new T_readouts or
changing aggregation logic without rerunning chains.
"""
function rebuild_aggregate(output_dir::AbstractString;
                            T_readouts::Vector{Int} = [100, 200, 500, 1000, 2000,
                                                        3000, 5000, 7000, 10000],
                            method_pairs::Vector = DEFAULT_METHOD_PAIRS)
    raw_dir = joinpath(output_dir, "raw")
    isdir(raw_dir) || error("raw/ dir missing: $raw_dir")
    chain_results = ChainResult[]
    for fn in readdir(raw_dir)
        startswith(fn, "chain_history_") && endswith(fn, ".csv") || continue
        m = match(r"^chain_history_(.+?)_seed(-?\d+)\.csv$", fn)
        m === nothing && continue
        label = m.captures[1]
        seed = parse(Int, m.captures[2])
        spec = _label_to_spec(label)
        spec === nothing && continue
        seed_offset = (seed - _method_seed_offset(spec)) % 10_000
        seed_offset <= 0 && (seed_offset = seed - _method_seed_offset(spec))
        cr = _read_chain_csv(joinpath(raw_dir, fn), spec, seed, seed_offset)
        push!(chain_results, cr)
    end
    agg_rows = aggregate_chains(chain_results, T_readouts)
    af_rows = compute_af_table(chain_results, method_pairs, T_readouts)
    mkpath(joinpath(output_dir, "aggregate"))
    write_aggregate_csv(joinpath(output_dir, "aggregate", "aggregate.csv"), agg_rows)
    write_af_csv(joinpath(output_dir, "aggregate", "af_table.csv"), af_rows)
    write_successful_solutions_csv(
        joinpath(output_dir, "aggregate", "successful_solutions.csv"),
        chain_results,
    )
    return (aggregate = agg_rows, af_table = af_rows, chain_results = chain_results)
end

function _read_chain_csv(path::AbstractString, spec::Tuple{Symbol, Union{Int, Nothing}},
                          seed::Int, seed_offset::Int)::ChainResult
    method, radius = spec
    label = method_label(method, radius)
    samples = Int[]
    cum_oracle = Int[]
    is_solution = Bool[]
    first_hit = nothing
    # CHAIN_HEADER columns (per DESIGN §6.5 schema):
    #   1: seed
    #   2: step
    #   3: z
    #   4: E_z
    #   5: is_solution
    #   6: cum_oracle_counting
    #   7: cum_oracle_grover
    #   8: cum_oracle_classical
    #   9: cum_oracle_total
    open(path, "r") do io
        readline(io)  # skip header
        for line in eachline(io)
            isempty(line) && continue
            parts = split(line, ',')
            length(parts) < 9 && continue
            z = parse(Int, parts[3])
            E_z = parse(Float64, parts[4])
            is_sol = parse(Bool, parts[5])
            cum_total = parse(Int, parts[9])
            push!(samples, z); push!(cum_oracle, cum_total); push!(is_solution, is_sol)
            if is_sol && first_hit === nothing
                first_hit = cum_total
            end
        end
    end
    ChainResult(label, method, radius, seed, seed_offset, samples, cum_oracle, is_solution, first_hit)
end
