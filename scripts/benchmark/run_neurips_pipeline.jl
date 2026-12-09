#!/usr/bin/env julia
# run_neurips_pipeline.jl — chain runners for the three NeurIPS-2026
# benchmark methods (Sparse-RS, GAS-BBHT, vanilla Grover).
#
# Trimmed slice of qADV/scripts/run_neurips_pipeline.jl. Removed: HBAA,
# HB-Classical, GAS-BBHT-BH, Quench-BH, Quench-T-BH, multi-radius dispatch,
# bit-exact resume sidecars (not needed for the three core methods at the
# T_max budgets reported in the paper). All oracle accounting matches the
# upstream production pipeline (DESIGN §6.5; 1 oracle = 1 E(z) query) and the
# numbers in main_v2.tex were produced with the exact same per-method logic.
#
# Usage (Julia ≥ 1.9):
#     julia --project=qADV \
#           qADV/scripts/benchmark/run_neurips_pipeline.jl
#
# `include` this file inside another driver to access METHOD_REGISTRY +
# the chain runners + run_neurips_pipeline().

using qADV
using qADV: PauliNoiseChannel, sample_grover, p_match,
            noisy_grover_search, GroverEvolution,
            sample as sample_state, step_gas!, noisy_step_gas!,
            GroverAnalytic_with_counting   # A6 (GAS-Count) re-counts per τ drop
using Random: MersenneTwister, AbstractRNG, rand
using Statistics: mean, median, std
using Dates: now, format
using Printf: @sprintf
using Base.Threads: nthreads
using SHA: bytes2hex, sha256
using JSON

#==============================================================================#
# Method registry + display labels (paper Sec. 4 + Appendix references)
#==============================================================================#

const METHOD_REGISTRY = (:VanillaGrover, :GASBBHT, :SparseRS,
                         :BBHTOnly, :GASBBHT_NoFloor, :GASCount,
                         :GASBBHT_NoReset, :BBHTOnly_NoReset)
# Paper methods only — the three ablation variants are opt-in via --methods.
const DEFAULT_METHODS = (:VanillaGrover, :GASBBHT, :SparseRS)

const METHOD_DISPLAY_NAME = Dict(
    :VanillaGrover   => "vanilla_Grover",
    :GASBBHT         => "GAS-BBHT",
    :SparseRS        => "Sparse-RS",
    # Component-ablation variants (Experiments/Component_Ablation_2026).
    :BBHTOnly        => "BBHT-only",         # A2: fixed success oracle, no tightening
    :GASBBHT_NoFloor => "GAS-BBHT-NoFloor",  # A1: tightening without floor-capping
    :GASCount        => "GAS-Count",         # A6: tightening without BBHT (re-count per drop)
    :GASBBHT_NoReset  => "GAS-BBHT-NoReset",  # A7: full method, window never resets
    :BBHTOnly_NoReset => "BBHT-only-NoReset", # A8: pinned at 0, window never resets
)

method_label(method::Symbol)::String = METHOD_DISPLAY_NAME[method]

# Paper-relevant AF pairs (Sec. 4.2 main numbers).
const DEFAULT_METHOD_PAIRS = [
    ("vanilla_Grover", "Sparse-RS", :grover_vs_sparse),
    ("GAS-BBHT",       "Sparse-RS", :gas_vs_sparse),
]

#==============================================================================#
# Per-step CSV writer (CLAUDE.md red line #3: streaming append, no buffer)
#==============================================================================#

const CHAIN_HEADER = "seed,step,z,E_z,is_solution,cum_oracle_counting,cum_oracle_grover,cum_oracle_classical,cum_oracle_total"

function open_chain_csv(path::AbstractString)::IO
    io = open(path, "w")
    println(io, CHAIN_HEADER)
    flush(io)
    io
end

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
# ChainResult / OracleCounters
#==============================================================================#

struct ChainResult
    method::String                       # display label
    method_symbol::Symbol
    seed::Int
    seed_offset::Int
    samples::Vector{Int}
    cum_oracle::Vector{Int}
    is_solution::Vector{Bool}
    first_hit_oracle::Union{Int, Nothing}
end

mutable struct OracleCounters
    counting::Int    # quantum counting subroutine (vanilla Grover bootstrap only)
    grover::Int      # Grover / AA iterations
    classical::Int   # classical E(z) lookups (marked check + Sparse-RS proposals)
end
OracleCounters() = OracleCounters(0, 0, 0)
total(c::OracleCounters) = c.counting + c.grover + c.classical

#==============================================================================#
# 1) vanilla Grover  (Sec. 3.2 + App. C "Implementation of vanilla Grover")
#==============================================================================#

function run_chain_VanillaGrover!(io::IO, seed_offset::Int,
                                   Ez::Vector{Float64}, n_qubits::Int,
                                   threshold::Float64;
                                   T_max::Int, seed::Int,
                                   channel::Union{Nothing, PauliNoiseChannel} = nothing,
                                   n_distinct_hits_target::Int = typemax(Int),
                                   early_stop_on_first_hit::Bool = false)
    sampler = VanillaGroverSampler(n_qubits, Ez;
                                    threshold = threshold, seed = seed,
                                    channel = channel)
    counters = OracleCounters()
    last_z = -1
    first_hit = nothing
    step_idx = 0
    k_star = max(1, sampler.k_star)

    # One-shot bootstrap counting cost (Brassard 2002 quantum counting,
    # paid once at chain start — see App. C).
    counters.counting = sampler.counting_oracle
    # Completion record for a budget exhausted entirely by bootstrap counting.
    # z = -1 and E_z = NaN denote that no candidate was queried.
    if total(counters) >= T_max
        write_step_row!(io, seed, 0, -1, NaN, false,
                        counters.counting, counters.grover, counters.classical)
    end

    target_distinct = n_distinct_hits_target
    distinct_hits = Set{Int}()

    # Per attempt: k_star quantum Grover iterations + 1 classical marked check.
    while total(counters) < T_max && length(distinct_hits) < target_distinct
        step_idx += 1
        attempts = 0
        z = -1
        e_cand = 0.0
        budget_remaining = T_max - total(counters)
        while true
            attempts += 1
            if sampler.channel === nothing
                z_cand = sample_grover(sampler.g, k_star, 1; rng = sampler.rng,
                                        marked_indices = sampler.solution_set)[1]
            else
                state = noisy_grover_search(sampler.ge, sampler.channel;
                                             iterations = k_star)
                z_cand = sample_state(state, 1; rng = sampler.rng)[1]
            end
            e_cand = Ez[z_cand + 1]
            if e_cand <= threshold
                z = z_cand
                break
            end
            # Retry-loop cap: stop attempting once we'd burn the remaining
            # budget for this step.
            if attempts * (k_star + 1) >= budget_remaining
                z = z_cand
                break
            end
            if attempts >= 10_000
                z = z_cand
                break
            end
        end
        counters.grover    += attempts * k_star
        counters.classical += attempts
        E_z = e_cand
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
        if early_stop_on_first_hit && is_solution
            break
        end
    end
    ChainResult(method_label(:VanillaGrover), :VanillaGrover,
                seed, seed_offset, Int[], Int[], Bool[], first_hit)
end

#==============================================================================#
# 2) GAS-BBHT  (Sec. 3.3 + App. E "GAS-BBHT")
#==============================================================================#

function run_chain_GASBBHT!(io::IO, seed_offset::Int,
                             Ez::Vector{Float64}, n_qubits::Int,
                             threshold::Float64;
                             T_max::Int, seed::Int,
                             channel::Union{Nothing, PauliNoiseChannel} = nothing,
                             n_distinct_hits_target::Int = typemax(Int),
                             early_stop_on_first_hit::Bool = false,
                             E_init::Union{Float64, Nothing} = nothing,
                             threshold_floor::Union{Float64, Nothing} = 0.0,
                             stop_on_exhausted::Bool = false,
                             reset_on_success::Bool = true,
                             method_tag::Symbol = :GASBBHT)
    # Defaults reproduce the paper method (A0) exactly. The two kwargs above are
    # the component-ablation knobs (Experiments/Component_Ablation_2026 §3):
    #   E_init = 0.0, threshold_floor = 0.0  -> A2 BBHT-only (fixed success oracle)
    #   threshold_floor = nothing            -> A1 GAS-BBHT without floor-capping
    #   reset_on_success = false             -> A7/A8 BBHT window never resets
    #
    # Why the no-reset variant is worth measuring. The textbook BBHT stops at the
    # first solution, so it never specifies what the window should do afterwards;
    # reset-on-success is inherited from Durr-Hoyer minimum finding, where each
    # improvement genuinely shrinks the marked set. Here two things break that
    # rationale: (i) the threshold is non-increasing, so the marked set only
    # shrinks and the required iteration count only grows -- resetting to m = 1
    # discards the scale that has just been paid for; (ii) after floor-capping
    # freezes tau at 0, the marked set stops changing altogether, so re-climbing
    # the geometric ladder for every subsequent solution is pure overhead. The
    # ladder is exactly where the 4.5 in the 4.5/sqrt(rho) bound comes from.
    # `stop_on_exhausted` truncates the chain once τ ≤ min(Ez) instead of padding
    # the remaining budget with re-measurements of best_z. Only A1 can reach that
    # state; after it, best_z is argmin(Ez) and no new distinct solution is
    # reachable, so every metric is analytically extendable past the cut.
    sampler = GASBBHTSampler(n_qubits, Ez; seed = seed, channel = channel,
                              E_init = E_init, threshold_floor = threshold_floor)
    counters = OracleCounters()
    last_z = -1
    first_hit = nothing
    step_idx = 0
    E_min = minimum(Ez)
    target_distinct = n_distinct_hits_target
    distinct_hits = Set{Int}()

    while total(counters) < T_max && length(distinct_hits) < target_distinct
        # τ has clamped at the attack-success boundary (and threshold_floor=0
        # is the paper-default). If the floor is disabled and τ converges to
        # min(Ez), pad the rest of the budget with classical re-measurements
        # of the global minimum (1 oracle/step), uniform with how the other
        # methods exhaust T_max.
        if sampler.gas.current_threshold <= E_min
            best_z = sampler.gas.best_z
            best_E = sampler.gas.best_energy
            if stop_on_exhausted
                # Write one sentinel row marking the exhaustion point, then stop.
                step_idx += 1
                counters.classical += 1
                last_z = best_z
                first_hit === nothing && (first_hit = total(counters))
                write_step_row!(io, seed, step_idx, best_z, best_E, true,
                                 counters.counting, counters.grover, counters.classical)
                break
            end
            while total(counters) < T_max
                step_idx += 1
                counters.classical += 1
                last_z = best_z
                first_hit === nothing && (first_hit = total(counters))
                write_step_row!(io, seed, step_idx, best_z, best_E, true,
                                 counters.counting, counters.grover, counters.classical)
            end
            break
        end

        step_idx += 1
        # BBHT window before the round. Needed by the no-reset ablation below:
        # step_gas! calls reset!(schedule) on every success (m -> 1), so to get
        # "window never resets, only grows" we restore m afterwards. Restoring
        # after the fact is equivalent to never resetting, because m is only
        # read at the start of the NEXT round (j ~ Uniform(0, m-1)); the RNG
        # stream is untouched, so this stays on the same code path as A0.
        m_before = sampler.gas.schedule.m_current
        result = sampler.channel === nothing ?
                    step_gas!(sampler.gas) :
                    noisy_step_gas!(sampler.gas, sampler.channel)
        if !reset_on_success && result.improved
            sampler.gas.schedule.m_current = m_before
        end
        z = result.z_out
        k_used = sampler.gas.trajectory[end].k_used
        # Per round: k_used quantum Grover iterations + 1 classical marked check.
        counters.grover    += k_used
        counters.classical += 1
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
        if early_stop_on_first_hit && is_solution
            break
        end
    end

    ChainResult(method_label(method_tag), method_tag,
                seed, seed_offset, Int[], Int[], Bool[], first_hit)
end

#==============================================================================#
# 2b) GAS-Count — A6: threshold tightening WITHOUT the BBHT schedule
#      (Experiments/Component_Ablation_2026, first-hit 2x2 cell
#       [counting + fixed k*] x [tightening])
#==============================================================================#

"""
    run_chain_GASCount!(io, seed_offset, Ez, n_qubits, threshold; T_max, seed, ...)

Ablation variant A6. Same threshold-tightening loop as GAS-BBHT (identical
cold start `τ₀ = E(z₀)` for a uniformly random `z₀`, identical floor-capping at
`τ = 0`), but the per-round iteration count comes from **two-stage QPE counting**
instead of the BBHT randomized window.

Because the marked set `{z : E(z) < τ}` changes every time τ drops, `M_t` changes
with it, so a fixed optimal `k* = ⌊π/(4θ)-1/2⌋` is only valid for the current τ:
the count is re-paid at every threshold drop. That is the whole point of the
variant — it prices the alternative to BBHT rather than assuming it away. The
cheaper-but-broken alternative (count once, reuse a stale `k*` as τ drops) is a
straw man: a stale `k*` over-rotates the amplitude and collapses the per-shot
success probability, so it would lose for implementation reasons rather than for
the structural reason we want to measure.

Marking convention matches GAS exactly: GAS marks the strict set `{E < τ}`, and
`GroverAnalytic_with_counting` marks `{E ≤ E0}`, so we pass `E0 = prevfloat(τ)`
(the largest Float64 strictly below τ) rather than τ itself.

Oracle accounting (1 oracle = 1 E(z) query, per DESIGN §6.5):
- `counting`: `counting_oracle_charge` of every `GroverAnalytic_with_counting`
  call (bootstrap + adaptive main attempt), summed over all threshold drops.
- `grover`: `k*` per Grover attempt, including the attempts that miss under
  retry-until-marked.
- `classical`: 1 post-measurement marked check per attempt.
"""
function run_chain_GASCount!(io::IO, seed_offset::Int,
                              Ez::Vector{Float64}, n_qubits::Int,
                              threshold::Float64;
                              T_max::Int, seed::Int,
                              threshold_floor::Union{Float64, Nothing} = 0.0,
                              n_distinct_hits_target::Int = typemax(Int),
                              early_stop_on_first_hit::Bool = false)
    N = 1 << n_qubits
    rng = MersenneTwister(seed)
    E_min = minimum(Ez)

    # Cold start identical to GASBBHTSampler / GroverAdaptiveSearch: a uniformly
    # random z₀ whose energy becomes τ₀ (Dürr-Høyer Stage 1). Drawing it from the
    # same RNG as the first draw of the GAS constructor keeps A6 paired with
    # A0/A1/A2 on the initial state.
    z0 = rand(rng, 0:N-1)
    tau = Ez[z0 + 1]
    if threshold_floor !== nothing && tau < threshold_floor
        tau = threshold_floor
    end
    best_z = z0
    best_E = Ez[z0 + 1]

    counters = OracleCounters()
    first_hit = nothing
    step_idx = 0
    distinct_hits = Set{Int}()
    target_distinct = n_distinct_hits_target

    while total(counters) < T_max && length(distinct_hits) < target_distinct
        E0 = prevfloat(tau)                      # mark {E < τ} exactly
        if E0 <= E_min || count(e -> e <= E0, Ez) == 0
            # No marked state left: τ has reached min(Ez) (only possible when the
            # floor is disabled) or the landscape has no state below τ. Terminal.
            step_idx += 1
            counters.classical += 1
            first_hit === nothing && (first_hit = total(counters))
            write_step_row!(io, seed, step_idx, best_z, best_E, best_E <= threshold,
                             counters.counting, counters.grover, counters.classical)
            break
        end

        # Re-count the current marked set and derive k* from the ESTIMATE M̂
        # (never from the true M) — same contract as VanillaGroverSampler.
        g = GroverAnalytic_with_counting(n_qubits, Ez; E0 = E0, rng = rng)
        counters.counting += g.counting_oracle_charge
        k_star = max(1, g.k_opt)

        # Retry-until-marked at this τ. Each attempt costs k* grover + 1 check.
        z = -1
        E_z = 0.0
        attempts = 0
        budget_remaining = T_max - total(counters)
        while true
            attempts += 1
            z_cand = sample_grover(g, k_star, 1; rng = rng)[1]
            e_cand = Ez[z_cand + 1]
            if e_cand <= E0
                z = z_cand; E_z = e_cand
                break
            end
            if attempts * (k_star + 1) >= budget_remaining || attempts >= 10_000
                z = z_cand; E_z = e_cand
                break
            end
        end
        counters.grover    += attempts * k_star
        counters.classical += attempts

        step_idx += 1
        is_solution = E_z <= threshold
        if is_solution && first_hit === nothing
            first_hit = total(counters)
        end
        if is_solution
            push!(distinct_hits, z)
        end
        write_step_row!(io, seed, step_idx, z, E_z, is_solution,
                         counters.counting, counters.grover, counters.classical)

        # Threshold tightening with the same floor-capping rule as GAS.
        if E_z < tau
            best_z = z
            best_E = E_z
            new_tau = E_z
            if threshold_floor !== nothing && new_tau < threshold_floor
                new_tau = threshold_floor
            end
            tau = new_tau
        end

        if early_stop_on_first_hit && is_solution
            break
        end
    end

    ChainResult(method_label(:GASCount), :GASCount,
                seed, seed_offset, Int[], Int[], Bool[], first_hit)
end

#==============================================================================#
# 3) Sparse-RS  (Croce 2022 §4 verbatim; see App. B "Sparse-RS in encoded space")
#==============================================================================#

function run_chain_SparseRS!(io::IO, seed_offset::Int,
                              Ez::Vector{Float64}, n_qubits::Int,
                              threshold::Float64;
                              T_max::Int, seed::Int,
                              n_position_bits::Int,
                              color_bits_per_channel::Vector{Int},
                              n_pixels::Int = 1,
                              pixel_layout::Symbol = :independent,
                              p_init::Float64 = 0.3,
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
    first_hit = nothing
    step_idx = 0
    last_z = -1

    rng_init = MersenneTwister(seed)
    initial_state = rand(rng_init, 0:(1 << n_qubits) - 1)
    counters.classical = 1
    best_state = initial_state
    best_E = Ez[initial_state + 1]

    target_distinct = n_distinct_hits_target
    distinct_hits = Set{Int}()
    n_steps_target = T_max  # used by sparse_rs_p_schedule's rescale denominator

    while counters.classical < T_max && length(distinct_hits) < target_distinct
        step_idx += 1
        p_t = sparse_rs_p_schedule(step_idx, sampler.p_init, n_steps_target;
                                    rescale = sampler.rescale_schedule)
        m_t = max(round(Int, p_t * sampler.n_pixels), 1)
        proposed_state = qADV.propose(sampler, best_state, m_t)
        proposed_E = Ez[proposed_state + 1]
        counters.classical += 1
        is_solution = proposed_E <= threshold
        # Greedy accept: improve over best OR cross the success boundary.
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
    end

    ChainResult(method_label(:SparseRS), :SparseRS,
                seed, seed_offset, Int[], Int[], Bool[], first_hit)
end

#==============================================================================#
# Dispatch + per-method seed offset
#==============================================================================#

function _method_seed_offset(method::Symbol)::Int
    method === :VanillaGrover ? 2_000_000 :
    method === :GASBBHT       ? 3_000_000 :
    method === :SparseRS      ? 4_000_000 :
    # Ablation variants share GAS-BBHT's offset on purpose: the chain seed then
    # matches A0's, so every variant's GAS/GAS-like cold start draws the SAME
    # random z₀ from MersenneTwister(seed). That pairs the variants on the
    # initial state (common random numbers); the streams diverge afterwards
    # because RNG consumption differs. Chain filenames stay distinct because the
    # method display label differs.
    method === :BBHTOnly        ? 3_000_000 :
    method === :GASBBHT_NoFloor ? 3_000_000 :
    method === :GASCount        ? 3_000_000 :
    method === :GASBBHT_NoReset  ? 3_000_000 :
    method === :BBHTOnly_NoReset ? 3_000_000 :
    error("unknown method: $method")
end

function _dispatch_chain(method::Symbol, io, seed_offset::Int,
                          Ez, n_qubits, threshold;
                          T_max, seed,
                          n_position_bits::Int,
                          color_bits_per_channel::Vector{Int},
                          n_pixels::Int = 1,
                          pixel_layout::Symbol = :independent,
                          sparse_rs_p_init::Float64 = 0.3,
                          channel::Union{Nothing, PauliNoiseChannel} = nothing,
                          n_distinct_hits_target::Int = typemax(Int),
                          early_stop_on_first_hit::Bool = false)
    if method === :VanillaGrover
        return run_chain_VanillaGrover!(io, seed_offset, Ez, n_qubits, threshold;
            T_max = T_max, seed = seed, channel = channel,
            n_distinct_hits_target = n_distinct_hits_target,
            early_stop_on_first_hit = early_stop_on_first_hit)
    elseif method === :GASBBHT
        return run_chain_GASBBHT!(io, seed_offset, Ez, n_qubits, threshold;
            T_max = T_max, seed = seed, channel = channel,
            n_distinct_hits_target = n_distinct_hits_target,
            early_stop_on_first_hit = early_stop_on_first_hit)
    elseif method === :SparseRS
        return run_chain_SparseRS!(io, seed_offset, Ez, n_qubits, threshold;
            T_max = T_max, seed = seed, p_init = sparse_rs_p_init,
            n_position_bits = n_position_bits,
            color_bits_per_channel = color_bits_per_channel,
            n_pixels = n_pixels, pixel_layout = pixel_layout,
            n_distinct_hits_target = n_distinct_hits_target)
    # ---- Component-ablation variants (Experiments/Component_Ablation_2026) ----
    elseif method === :BBHTOnly
        # A2: τ pinned at the success boundary from step 0 (E_init = floor = 0),
        # so the marked set is frozen to {z : E(z) < 0}. No tightening.
        return run_chain_GASBBHT!(io, seed_offset, Ez, n_qubits, threshold;
            T_max = T_max, seed = seed, channel = channel,
            n_distinct_hits_target = n_distinct_hits_target,
            early_stop_on_first_hit = early_stop_on_first_hit,
            E_init = 0.0, threshold_floor = 0.0, method_tag = :BBHTOnly)
    elseif method === :GASBBHT_NoFloor
        # A1: tightening runs all the way to argmin(Ez) (vanilla Dürr-Høyer).
        return run_chain_GASBBHT!(io, seed_offset, Ez, n_qubits, threshold;
            T_max = T_max, seed = seed, channel = channel,
            n_distinct_hits_target = n_distinct_hits_target,
            early_stop_on_first_hit = early_stop_on_first_hit,
            E_init = nothing, threshold_floor = nothing,
            stop_on_exhausted = true, method_tag = :GASBBHT_NoFloor)
    elseif method === :GASBBHT_NoReset
        # A7: full method (tightening + floor-capping) but the BBHT window is
        # never reset on success -- it only grows on failure.
        return run_chain_GASBBHT!(io, seed_offset, Ez, n_qubits, threshold;
            T_max = T_max, seed = seed, channel = channel,
            n_distinct_hits_target = n_distinct_hits_target,
            early_stop_on_first_hit = early_stop_on_first_hit,
            reset_on_success = false, method_tag = :GASBBHT_NoReset)
    elseif method === :BBHTOnly_NoReset
        # A8: threshold pinned at the success boundary AND no window reset.
        # This is the cleanest test of the enumeration-phase claim, because the
        # marked set is the fixed success set for the whole chain.
        return run_chain_GASBBHT!(io, seed_offset, Ez, n_qubits, threshold;
            T_max = T_max, seed = seed, channel = channel,
            n_distinct_hits_target = n_distinct_hits_target,
            early_stop_on_first_hit = early_stop_on_first_hit,
            E_init = 0.0, threshold_floor = 0.0,
            reset_on_success = false, method_tag = :BBHTOnly_NoReset)
    elseif method === :GASCount
        # A6: tightening with QPE counting + fixed k* re-derived at every drop.
        return run_chain_GASCount!(io, seed_offset, Ez, n_qubits, threshold;
            T_max = T_max, seed = seed,
            n_distinct_hits_target = n_distinct_hits_target,
            early_stop_on_first_hit = early_stop_on_first_hit)
    else
        error("unknown method: $method")
    end
end

#==============================================================================#
# Top-level cell pipeline: 3 methods × n_seeds chains, write CSV per chain.
#==============================================================================#

"""
    run_neurips_pipeline(Ez, n_qubits;
                         n_position_bits, color_bits_per_channel,
                         n_pixels = 1, pixel_layout = :independent,
                         methods = DEFAULT_METHODS,
                         threshold = 0.0,
                         T_max = 10_000,
                         n_seeds = 10,
                         master_seed = 0,
                         sparse_rs_p_init = 0.3,
                         output_dir,
                         channel = nothing) -> NamedTuple

Runs `n_seeds` chains for each of the `methods` on a fixed energy landscape
`Ez` (length 2^n_qubits). Each chain runs until cumulative oracle ≥ T_max.
Output: `<output_dir>/raw/chain_history_<method>_seed<seed>.csv`.

Returns a NamedTuple with `chain_results` (Vector{ChainResult}) and
`output_dir`. The aggregator (Python) reads the per-chain CSVs to build
density-binned tables and figures.
"""
function run_neurips_pipeline(
    Ez::Vector{Float64}, n_qubits::Int;
    n_position_bits::Int,
    color_bits_per_channel::Vector{Int},
    n_pixels::Int = 1,
    pixel_layout::Symbol = :independent,
    methods = DEFAULT_METHODS,
    threshold::Float64 = 0.0,
    T_max::Int = 10_000,
    n_seeds::Int = 10,
    master_seed::Int = 0,
    sparse_rs_p_init::Float64 = 0.3,
    output_dir::AbstractString,
    channel::Union{Nothing, PauliNoiseChannel} = nothing,
)
    methods_vec = collect(Symbol, methods)
    @assert length(Ez) == 1 << n_qubits "Ez length mismatch"
    @assert all(m in METHOD_REGISTRY for m in methods_vec) "Unknown method"
    mkpath(output_dir)
    raw_dir = mkpath(joinpath(output_dir, "raw"))

    M = count(e -> e <= threshold, Ez)
    rho = M / length(Ez)
    @info "Cell pipeline" n_qubits M density=rho methods=methods_vec T_max n_seeds

    chain_results = ChainResult[]
    for method in methods_vec
        label = method_label(method)
        for seed_offset in 1:n_seeds
            chain_seed = master_seed * 10_000 + seed_offset + _method_seed_offset(method)
            csv_path = joinpath(raw_dir, "chain_history_$(label)_seed$(chain_seed).csv")
            io = open_chain_csv(csv_path)
            try
                cr = _dispatch_chain(method, io, seed_offset,
                                      Ez, n_qubits, threshold;
                                      T_max = T_max, seed = chain_seed,
                                      sparse_rs_p_init = sparse_rs_p_init,
                                      n_position_bits = n_position_bits,
                                      color_bits_per_channel = color_bits_per_channel,
                                      n_pixels = n_pixels,
                                      pixel_layout = pixel_layout,
                                      channel = channel)
                push!(chain_results, cr)
            finally
                close(io)
            end
        end
    end
    return (chain_results = chain_results, output_dir = output_dir)
end
