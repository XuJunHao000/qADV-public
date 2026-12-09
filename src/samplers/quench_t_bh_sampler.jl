"""
Quench-T-BH sampler (locked spec 2026-04-28).

Threshold-direct-field variant of Quench-BH. Hamming-1 best-neighbor
steepest-descent hill-climb (classical) + transverse-field quench batch
on threshold-binarised landscape (quantum) + 3-point time smoothing +
c-escalation on full batch rejection.

Locked Hamiltonian (paper2 §sec:engine, paper2 §sec:hamiltonian):

    H = diag(Ez_thr) + B_perp · Σᵢ σ_x⁽ⁱ⁾,    B_perp = c / √n

with paper2 sign convention

    Ez_thr[z] = -1   if Ez[z] < 0     (marked / attack success)
              =  0   otherwise         (unmarked plateau)

Threshold for binarisation is locked at 0 (Ez < 0 ⇔ solution).

The direct-field Hamiltonian is implemented through qADV's
`ExactTrotterEvolution` Frobenius engine by overriding γ = B_perp and
α = 1 / (1 − B_perp), so that

    (1 − γ) · α · diag(Ez_thr) + γ · Σ σ_x = diag(Ez_thr) + B_perp · Σ σ_x

reproduces the direct-field convention exactly.

Locked t formula (paper2 §sec:results Theorem 1, fixed-distance case at d=2):

    t(n) = C₂(c=1, d=2) · n^{d/2} / √M_d ≈ 7 · n   (M_d=1 worst case)

C₂ ≈ 7 is read off paper2 Fig 1 numerical fit (R² = 1.0000 across
n = 10–24, c = 1.0, M_d = 1 at d ∈ {1, 2, 3}). M_d is not probed; we
adopt the conservative M_d = 1 worst case.

3-point time-smoothed averaging across t_grid = [t − 6·dt, t, t + 6·dt]
(spacing 6·dt = 1.2 at dt = 0.2). Time-averaged probability distribution
is used to draw K=5 i.i.d. candidates per batch.

Algorithm sketch (matches user spec 2026-04-28; per-event chain-step
schema seed,step,z,E_z,is_solution,cum_oracle_counting,
cum_oracle_grover,cum_oracle_classical,cum_oracle_total):

    setup once per landscape:
        Ez_thr ← {-1 if Ez<0 else 0}
        t_target ← 7 · n  (or user override)
        t_grid ← [t_target − 6·dt, t_target, t_target + 6·dt]
        per_sample_oracle ← round(t_target / dt)
        # No QAE bootstrap, no M_d probing → cum_oracle_counting always 0.

    while cum_oracle_total < T_budget:
        if E(z_current) ≥ threshold = 0:
            # ----- stage A: classical hill-climb (continuous Ez) -----
            traverse all n Hamming-1 neighbours; charge 1 classical oracle each;
            jump to strict-best neighbour; repeat until local minimum or budget.
            # If E(z_current) < 0 (already in solution set) skip stage —
            # use only quench dynamics to keep enumerating further solutions.

        # ----- stage B: quench batch + c escalation -----
        c_local ← c_init                      # reset to 1.0 every entry
        z_pre ← z_current                     # MH compares against this fixed pivot
        E_pre ← Ez[z_pre]                     # continuous energy of pivot
        accepted ← false
        while not accepted and cum_oracle_total < T_budget:
            B_perp ← c_local / √n
            te ← ExactTrotterEvolution(n, Ez_thr; gamma=B_perp,
                                       alpha=1/(1−B_perp), dt=dt)
            |ψ⟩ ← |z_pre⟩
            P_total ← 0
            prev_t ← 0
            for τ in t_grid:                  # [t−6dt, t, t+6dt]
                evolve! incrementally (round((τ − prev_t)/dt) Trotter steps)
                P_total += |ψ|²
                prev_t ← τ
            P_avg ← P_total / 3
            (z₁..z_K) ← K i.i.d. samples from P_avg     # K = 5
            for i = 1..K:
                if cum_oracle_total ≥ T_budget: break
                ΔE ← Ez[z_i] − E_pre               # continuous energy diff
                cum_oracle_grover += per_sample_oracle    # per-candidate billing
                record chain step (z_i, Ez[z_i], is_solution = Ez[z_i]<0)
                if ΔE ≤ 0 or rand() < exp(−β · ΔE):
                    z_current ← z_i; accepted ← true; break
            if not accepted:
                c_local ← min(c_local + c_step, c_max)    # cap 2.0

Oracle accounting (per DESIGN §6.5; columns match
run_neurips_pipeline.jl::CHAIN_HEADER):

| column                | source                                            |
| --------------------- | ------------------------------------------------- |
| cum_oracle_counting   | always 0 (no QAE bootstrap, no M_d probing)        |
| cum_oracle_grover     | per_sample_oracle = round(t_target/dt) per        |
|                       | quench candidate (whether accepted or rejected;   |
|                       | hack billing — preserves oracle-honest comparison |
|                       | with hardware that would run K independent shots) |
| cum_oracle_classical  | 1 per Hamming-1 neighbour query in stage A           |
| cum_oracle_total      | sum of the three                                  |

Wall-time hack: simulator runs **one** evolution per (c_local, t_grid) batch
and samples K times from the resulting averaged distribution. Grover oracle
is charged as if K independent evolutions had been run, preserving
oracle-honest comparison.

Constraints:
- c_max < √n (otherwise B_perp = c/√n ≥ 1 invalidates the
  α = 1/(1−B_perp) parameterisation; default c_max = 2.0 requires n ≥ 5).
- t_target > 6·dt (otherwise t_grid[1] = t − 6·dt ≤ 0; for default t = 7n
  and dt = 0.2 this requires 7n > 1.2, i.e. n ≥ 1).

GPU entry point left as `run_quench_t_bh_chain_gpu` (declaration only); CUDA
implementation reserved for the sampling-focused follow-up paper.
"""

using Random: MersenneTwister, AbstractRNG, default_rng


# =============================================================================
# QuenchTBHSampler (CPU)
# =============================================================================

"""
    QuenchTBHSampler

Direct-field threshold-quench + Hamming-1 hill-climb + 3-point time-smoothed
averaging + c-escalation. Continuous energy `Ez` is kept for the classical
hill-climb (stage A); the threshold-binarised `Ez_thr` ∈ {-1, 0} drives the
quantum Hamiltonian (stage B).

# Fields
- `n_qubits::Int`
- `Ez::Vector{Float64}`: continuous energy (for hill-climb), E(z) = Ez[z+1]
- `Ez_thr::Vector{Float64}`: binarised energy ∈ {-1, 0} (paper2 sign convention)
- `c_init::Float64`: c at the start of every stage B (default 1.0)
- `c_step::Float64`: escalation step on full-batch rejection (default 0.1)
- `c_max::Float64`: c cap (default 2.0); requires `c_max < √n`
- `t::Float64`: target evolution time; default = 7·n (paper2 Theorem 1, d=2,
  C₂ ≈ 7, M_d = 1 worst case)
- `t_grid::Vector{Float64}`: 3-point time-smoothing grid
  [t − 6·dt, t, t + 6·dt]
- `dt::Float64`: Trotter step (default 0.2)
- `n_quench_samples::Int`: K (default 5)
- `beta::Float64`: MH inverse temperature (default 1.0)
- `per_sample_oracle::Int`: round(t / dt); 1 quench candidate is billed as
  one independent evolution to t
- `rng::AbstractRNG`
- `c_history::Vector{Float64}`: instrumentation — pushed every quench
  inner-loop entry (analogue of `QuenchBHSampler.gamma_history`); production
  path does not read it
"""
mutable struct QuenchTBHSampler
    n_qubits::Int
    Ez::Vector{Float64}
    Ez_thr::Vector{Float64}
    c_init::Float64
    c_step::Float64
    c_max::Float64
    t::Float64
    t_grid::Vector{Float64}
    dt::Float64
    n_quench_samples::Int
    beta::Float64
    per_sample_oracle::Int
    rng::AbstractRNG
    c_history::Vector{Float64}
end


"""
    QuenchTBHSampler(n_qubits, Ez; c_init, c_step, c_max,
                                    t, dt, n_quench_samples, beta, seed)

Build a Quench-T-BH sampler. Trotter evolvers are constructed lazily inside
`run_quench_t_bh_chain!` because B_perp (hence γ and α) varies between
batches when c escalates.

# Defaults
- `c_init = 1.0`, `c_step = 0.1`, `c_max = 2.0`
- `t = nothing` → auto-derived as 7·n (paper2 Theorem 1, d=2, M_d=1)
- `dt = 0.2`, `n_quench_samples = 5`, `beta = 1.0`

# Throws
`ArgumentError` for: c_init / c_step / c_max ∉ valid ranges,
c_max ≥ √n (B_perp out of [0, 1)), non-positive `dt`, non-positive `t`,
t ≤ 6·dt (otherwise t_grid[1] ≤ 0), non-positive `n_quench_samples`,
non-positive `beta`. `DimensionMismatch` for `length(Ez) != 2^n`.
"""
function QuenchTBHSampler(
    n_qubits::Integer,
    Ez::Vector{Float64};
    c_init::Real = 1.0,
    c_step::Real = 0.1,
    c_max::Real = 2.0,
    t::Union{Real, Nothing} = nothing,
    dt::Real = 0.2,
    n_quench_samples::Integer = 5,
    beta::Real = 1.0,
    seed::Integer = 42,
)
    n = Int(n_qubits)
    N = 1 << n
    length(Ez) == N || throw(DimensionMismatch(
        "Ez length $(length(Ez)) != 2^$n_qubits = $N"))

    c_init_v = Float64(c_init)
    c_step_v = Float64(c_step)
    c_max_v  = Float64(c_max)
    sqrt_n = sqrt(Float64(n))
    c_init_v ≥ 0.0 || throw(ArgumentError(
        "c_init must be ≥ 0; got $c_init_v"))
    c_max_v ≥ 0.0 || throw(ArgumentError(
        "c_max must be ≥ 0; got $c_max_v"))
    c_step_v > 0.0 || throw(ArgumentError(
        "c_step must be positive; got $c_step_v"))
    c_init_v ≤ c_max_v || throw(ArgumentError(
        "c_init ($c_init_v) must be ≤ c_max ($c_max_v)"))
    c_max_v < sqrt_n || throw(ArgumentError(
        "c_max ($c_max_v) must be < √n ($sqrt_n) so B_perp = c/√n stays " *
        "in [0, 1) for the direct-field α = 1/(1−B_perp) parameterisation"))

    dt_v = Float64(dt)
    dt_v > 0.0 || throw(ArgumentError("dt must be positive; got $dt_v"))

    t_target = t === nothing ? 7.0 * Float64(n) : Float64(t)
    t_target > 0.0 || throw(ArgumentError("t must be positive; got $t_target"))
    offset = 6.0 * dt_v
    t_target > offset || throw(ArgumentError(
        "t ($t_target) must be > 6·dt ($offset) so t_grid[1] = t − 6·dt > 0"))
    t_grid = [t_target - offset, t_target, t_target + offset]

    K = Int(n_quench_samples)
    K > 0 || throw(ArgumentError("n_quench_samples must be positive; got $K"))

    β_val = Float64(beta)
    β_val > 0.0 || throw(ArgumentError("beta must be positive; got $β_val"))

    # Threshold-binarise: Ez_thr[z] = -1 if Ez[z] < 0 else 0  (paper2 §sec:hamiltonian)
    Ez_thr = Vector{Float64}(undef, N)
    @inbounds for i in 1:N
        Ez_thr[i] = Ez[i] < 0.0 ? -1.0 : 0.0
    end

    # Hack billing: each quench sample is charged as one independent evolution
    # to t_target. Mean of the symmetric 3-point grid equals t_target.
    per_sample_oracle = max(1, round(Int, t_target / dt_v))

    return QuenchTBHSampler(
        n, copy(Ez), Ez_thr,
        c_init_v, c_step_v, c_max_v,
        t_target, t_grid, dt_v,
        K, β_val, per_sample_oracle,
        MersenneTwister(Int(seed)),
        Float64[],   # c_history (instrumentation, push by chain runner)
    )
end


# =============================================================================
# Chain runner
# =============================================================================

"""
    run_quench_t_bh_chain!(sampler, initial_state, T_budget;
                           solution_set=nothing,
                           threshold=0.0,
                           io=nothing, seed_for_csv=0,
                           record_first_P_avg=nothing)
        -> SamplerResult

Run the Quench-T-BH chain until cumulative oracle calls reach `T_budget`.

`threshold` (default 0.0): solution iff Ez(z) < threshold; also gates stage A
(hill-climb only fires when `Ez(z_current) ≥ threshold`).

If `io` is given, append per-chain-step rows in the 9-column NeurIPS pipeline
schema (`scripts/run_neurips_pipeline.jl::CHAIN_HEADER`); the caller is
responsible for writing the header and closing the handle.

`record_first_P_avg`: test instrumentation. If a length-2^n Vector{Float64}
is supplied, the runner copies P_avg into it after the first quench batch.
This observation does not change sampling and tests the time-averaging formula.
"""
function run_quench_t_bh_chain!(
    sampler::QuenchTBHSampler,
    initial_state::Integer,
    T_budget::Integer;
    solution_set::Union{Set{Int}, Nothing} = nothing,
    threshold::Float64 = 0.0,
    io::Union{IO, Nothing} = nothing,
    seed_for_csv::Int = 0,
    record_first_P_avg::Union{Vector{Float64}, Nothing} = nothing,
    cum_oracle_out::Union{Vector{Int}, Nothing} = nothing,
    is_solution_out::Union{Vector{Bool}, Nothing} = nothing,
    # Resume kwargs (lock 2026-04-30, parity with QuenchBH). Quench-T-BH has
    # no QAE bootstrap so cum_counting is always 0 — start_cum_counting=0
    # both in fresh and resume mode (sentinel -1 maps to 0 here).
    start_cum_counting::Int = -1,
    start_cum_grover::Int = 0,
    start_cum_classical::Int = 0,
    start_step_idx::Int = 0,
    start_first_hit_index::Union{Int, Nothing} = nothing,
)::SamplerResult

    n  = sampler.n_qubits
    Ez = sampler.Ez
    Ez_thr = sampler.Ez_thr
    rng = sampler.rng
    dt  = sampler.dt
    t_grid = sampler.t_grid
    K  = sampler.n_quench_samples
    β  = sampler.beta
    c_init = sampler.c_init
    c_step = sampler.c_step
    c_max  = sampler.c_max
    per_sample_oracle = sampler.per_sample_oracle
    sqrt_n = sqrt(Float64(n))
    N = 1 << n

    T = Int(T_budget)
    samples = Int[]
    proposals = ProposalInfo[]
    first_hit_index = start_first_hit_index

    # Quench-T-BH has no QAE bootstrap (cum_counting always 0); resume just
    # carries over the previous run's grover + classical totals.
    cum_counting  = 0
    cum_grover    = start_cum_grover
    cum_classical = start_cum_classical
    total() = cum_counting + cum_grover + cum_classical

    # Instrumentation reset (per-run; tests inspect after run completes).
    empty!(sampler.c_history)
    first_p_avg_recorded = false
    if record_first_P_avg !== nothing
        length(record_first_P_avg) == N || throw(DimensionMismatch(
            "record_first_P_avg length $(length(record_first_P_avg)) != 2^n = $N"))
    end

    if total() ≥ T
        return SamplerResult(samples, 0.0, proposals, first_hit_index)
    end

    current_z = Int(initial_state)
    current_E = Ez[current_z + 1]

    n_climb_explores = 0
    n_climb_accepts  = 0
    step_idx = start_step_idx

    state_buf = zeros(ComplexF64, N)
    P_total   = zeros(Float64, N)
    P_avg     = zeros(Float64, N)

    function record_step!(z::Int, E_z::Float64, is_sol::Bool)
        step_idx += 1
        push!(samples, z)
        if is_sol && first_hit_index === nothing
            first_hit_index = step_idx
        end
        cum_total_now = cum_counting + cum_grover + cum_classical
        if io !== nothing
            println(io, seed_for_csv, ",", step_idx, ",", z, ",", E_z, ",",
                    is_sol, ",", cum_counting, ",", cum_grover, ",",
                    cum_classical, ",", cum_total_now)
            flush(io)
        end
        cum_oracle_out !== nothing && push!(cum_oracle_out, cum_total_now)
        is_solution_out !== nothing && push!(is_solution_out, is_sol)
        return nothing
    end

    while total() < T
        # ============ stage A: classical hill-climb (only if E ≥ threshold) =====
        if current_E ≥ threshold
            local exhausted_in_climb = false
            while total() < T
                best_z = current_z
                best_E = current_E
                ring_done = true
                for bit_i in 0:(n - 1)
                    if total() ≥ T
                        ring_done = false
                        exhausted_in_climb = true
                        break
                    end
                    nb_z = current_z ⊻ (1 << bit_i)
                    nb_E = Ez[nb_z + 1]
                    cum_classical += 1
                    n_climb_explores += 1
                    push!(proposals, ProposalInfo(current_z, nb_z, current_E, nb_E))
                    is_sol = nb_E < threshold
                    record_step!(nb_z, nb_E, is_sol)
                    if solution_set !== nothing &&
                       first_hit_index === nothing && nb_z in solution_set
                        first_hit_index = step_idx
                    end
                    if nb_E < best_E
                        best_E = nb_E
                        best_z = nb_z
                    end
                end
                if !ring_done
                    break
                end
                if best_E < current_E
                    current_z = best_z
                    current_E = best_E
                    n_climb_accepts += 1
                    if current_E < threshold
                        break
                    end
                else
                    break
                end
            end
            if exhausted_in_climb
                break
            end
        end

        if total() ≥ T
            break
        end

        # ============ stage B: quench batch + c escalation ======================
        c_local = c_init
        z_pre   = current_z
        E_pre   = current_E
        accepted = false

        while !accepted && total() < T
            push!(sampler.c_history, c_local)
            B_perp = c_local / sqrt_n
            α_direct = 1.0 / (1.0 - B_perp)
            te = ExactTrotterEvolution(n, Ez_thr;
                gamma = B_perp, alpha = α_direct,
                dt = dt, num_threads = 1)

            # 3-point time-smoothed averaging across t_grid (incremental evolution)
            fill!(state_buf, zero(ComplexF64))
            state_buf[z_pre + 1] = one(ComplexF64)
            fill!(P_total, 0.0)
            prev_t = 0.0
            for τ in t_grid
                incr_steps = max(1, round(Int, (τ - prev_t) / dt))
                evolve!(state_buf, te; steps = incr_steps)
                @inbounds for k in 1:N
                    P_total[k] += abs2(state_buf[k])
                end
                prev_t = τ
            end
            inv_grid_len = 1.0 / length(t_grid)
            @inbounds for k in 1:N
                P_avg[k] = P_total[k] * inv_grid_len
            end

            if !first_p_avg_recorded && record_first_P_avg !== nothing
                copyto!(record_first_P_avg, P_avg)
                first_p_avg_recorded = true
            end

            z_samples = _sample_from_probabilities(P_avg, K; rng = rng)

            for i in 1:K
                if total() ≥ T
                    break
                end
                z_i = z_samples[i]
                E_i = Ez[z_i + 1]              # continuous energy (for MH)
                ΔE  = E_i - E_pre
                cum_grover += per_sample_oracle           # hack billing
                push!(proposals, ProposalInfo(z_pre, z_i, E_pre, E_i))
                is_sol = E_i < threshold
                record_step!(z_i, E_i, is_sol)
                if solution_set !== nothing &&
                   first_hit_index === nothing && z_i in solution_set
                    first_hit_index = step_idx
                end
                # MH acceptance against the fixed pre-quench pivot z_pre
                if ΔE ≤ 0.0 || rand(rng) < exp(-β * ΔE)
                    current_z = z_i
                    current_E = E_i
                    accepted = true
                    break
                end
            end

            if !accepted
                # Full rejection — escalate c (capped at c_max)
                new_c = c_local + c_step
                c_local = new_c > c_max ? c_max : new_c
            end
        end
    end

    accept_rate = n_climb_explores > 0 ?
        (n_climb_accepts / n_climb_explores) : 0.0
    return SamplerResult(samples, accept_rate, proposals, first_hit_index)
end


# =============================================================================
# GPU quench-jump entry point (extension-provided)
# =============================================================================

"""
    run_quench_t_bh_chain_gpu(sampler_cfg::NamedTuple, initial_state, T_budget;
                              solution_set=nothing, threshold=0.0,
                              io=nothing, seed_for_csv=0,
                              rng=default_rng(),
                              precision=Float32) -> SamplerResult

GPU-accelerated Quench-T-BH. Implementation lives in `ext/qADVCUDAExt.jl` and
is only defined when CUDA is loaded.
"""
function run_quench_t_bh_chain_gpu end
