"""
Quench-BH sampler.

Hybrid: classical Hamming-1 best-neighbor steepest-descent hill-climb +
quantum quench-evolution batch with time-smoothed averaging, 5-sample
Metropolis-Hastings filter, and γ escalation on full rejection.

Hamiltonian (Frobenius / Layden 2023 Nature mode, by way of qADV's
ExactTrotterEvolution):

    H(γ) = (1 − γ) · α · diag(Ez) + γ · Σᵢ σ_x⁽ⁱ⁾

α = ‖H_mix‖_F / ‖H_prob‖_F = √(n · 2ⁿ) / ‖Ez‖₂ is auto-computed by qADV
(Frobenius normalisation), so γ ∈ [0, 1] is a dimensionless mixer fraction.

Algorithm sketch (matches user spec 2026-04-28):

    setup once per landscape:
        N_QAE ← ⌈2π / (δ √â)⌉              # BHMT 2002 Theorem 12
        cum_oracle_counting += N_QAE        # Frobenius α QAE bootstrap
        per_sample_oracle ← round(mean(t_grid) / dt)
                                            # hack: every quench sample is
                                            # billed as if it were one
                                            # independent (mean t)-evolution

    while cum_oracle_total < T_budget:
        if E(z_current) >= threshold:
            # ----- stage A: classical hill-climb -----
            traverse all n Hamming-1 neighbours; charge 1 classical oracle each;
            jump to strict-best neighbour; repeat until local minimum or budget.
            # If E(z_current) < threshold (already a solution) skip this stage —
            # use only quench dynamics to find further solutions via population
            # transfer.

        # ----- stage B: quench batch + γ escalation -----
        γ_local ← γ_init                    # reset to 0.3 every entry
        z_pre ← z_current                   # MH compares against this fixed pivot
        E_pre ← E(z_pre)
        accepted ← false
        while not accepted and cum_oracle_total < T_budget:
            te ← ExactTrotterEvolution(n, Ez; gamma=γ_local, dt=dt)
            |ψ⟩ ← |z_pre⟩
            P_total ← 0
            prev_t ← 0
            for τ in t_grid:                # default [7, 8, 9]
                evolve! incrementally (round((τ − prev_t)/dt) Trotter steps)
                P_total += |ψ|²
                prev_t ← τ
            P_avg ← P_total / |t_grid|
            (z₁..z_K) ← K i.i.d. samples from P_avg   # K = n_quench_samples = 5
            for i = 1..K:
                if cum_oracle_total ≥ T_budget: break
                ΔE ← E(z_i) − E_pre
                cum_oracle_grover += per_sample_oracle  # hack: 40/sample
                record chain step (z_i, E(z_i), is_solution)
                if ΔE ≤ 0 or rand() < exp(−β · ΔE):
                    z_current ← z_i; accepted ← true; break
            if not accepted:
                γ_local ← min(γ_local + γ_step, γ_max)   # cap 0.8

Oracle accounting (per DESIGN §6.5; columns match
run_neurips_pipeline.jl::CHAIN_HEADER):

| column                | source                                            |
| --------------------- | ------------------------------------------------- |
| cum_oracle_counting   | N_QAE Frobenius bootstrap, once at setup          |
| cum_oracle_grover     | per_sample_oracle = round(mean(t_grid)/dt) per    |
|                       | quench sample (whether accepted or rejected; hack |
|                       | bills as if each sample were an independent       |
|                       | evolution)                                        |
| cum_oracle_classical  | 1 per Hamming-1 neighbour query in stage A           |
| cum_oracle_total      | sum of the three                                  |

Wall-time hack: simulator runs **one** evolution per (γ_local, t_grid) batch
and samples K times from the resulting averaged distribution. The grover
oracle is charged as if K independent evolutions had been run, preserving
oracle-honest comparison with a real-hardware implementation that would
indeed run K independent evolutions.

GPU entry point left as `run_quench_bh_chain_gpu` (declaration only); CUDA
implementation reserved for the sampling-focused follow-up paper.
"""

using Random: MersenneTwister, AbstractRNG, default_rng


# =============================================================================
# QuenchBHSampler (CPU)
# =============================================================================

"""
    QuenchBHSampler

# Fields
- `n_qubits::Int`
- `Ez::Vector{Float64}`: energy landscape, E(z) = Ez[z+1]
- `gamma_init::Float64`: γ at the start of every stage B (default 0.3)
- `gamma_step::Float64`: escalation step on full-batch rejection (default 0.1)
- `gamma_max::Float64`: γ cap (default 0.8); once reached, batches keep
  retrying at γ_max until acceptance or budget exhaustion
- `t_grid::Vector{Float64}`: fixed evolution time-points for the time-
  smoothed averaging (default [7.0, 8.0, 9.0]); the average evolution time
  `mean(t_grid)` (default 8.0) drives `per_sample_oracle`
- `dt::Float64`: Trotter step (default 0.2)
- `n_quench_samples::Int`: K, samples drawn from the averaged distribution
  per batch (default 5)
- `beta::Float64`: MH inverse temperature (default 1.0)
- `qae_relative_precision::Float64`: δ for the Frobenius α QAE bootstrap
  (default 0.1)
- `frobenius_alpha::Float64`: cached α from a throwaway ExactTrotterEvolution
- `n_qae::Int`: BHMT 2002 cost = ⌈2π / (δ √â)⌉, charged once
- `per_sample_oracle::Int`: round(mean(t_grid) / dt); 1 quench sample is
  billed as if it had been an independent evolution to mean(t_grid)
- `rng::AbstractRNG`
- `gamma_history::Vector{Float64}`: test instrumentation recording gamma at each quench
  inner-loop entry, including escalation rounds, to verify reset and cap behavior.
  Observational only; defaults to an empty vector.
"""
mutable struct QuenchBHSampler
    n_qubits::Int
    Ez::Vector{Float64}
    gamma_init::Float64
    gamma_step::Float64
    gamma_max::Float64
    t_grid::Vector{Float64}
    dt::Float64
    n_quench_samples::Int
    beta::Float64
    qae_relative_precision::Float64
    frobenius_alpha::Float64
    n_qae::Int
    per_sample_oracle::Int
    rng::AbstractRNG
    gamma_history::Vector{Float64}
    channel::Union{Nothing, PauliNoiseChannel}
end


"""
    QuenchBHSampler(n_qubits, Ez; gamma_init, gamma_step, gamma_max, t_grid,
                                  dt, n_quench_samples, beta,
                                  qae_relative_precision, seed)

Build a Quench-BH sampler. All Trotter evolvers are constructed lazily inside
`run_quench_bh_chain!` (γ varies between batches), so the constructor only
caches the landscape-dependent quantities.

Throws `ArgumentError` for: γ_init / γ_max / γ_step ∉ valid ranges,
non-positive `dt`, empty or non-positive `t_grid`, non-positive
`n_quench_samples`, non-positive `qae_relative_precision`, and any γ value in
the escalation chain that would exceed [0, 1] (qADV requirement).
"""
function QuenchBHSampler(
    n_qubits::Integer,
    Ez::Vector{Float64};
    gamma_init::Real = 0.3,
    gamma_step::Real = 0.1,
    gamma_max::Real = 0.8,
    t_grid::AbstractVector{<:Real} = [7.0, 8.0, 9.0],
    dt::Real = 0.2,
    n_quench_samples::Integer = 5,
    beta::Real = 1.0,
    qae_relative_precision::Real = 0.1,
    seed::Integer = 42,
    channel::Union{Nothing, PauliNoiseChannel} = nothing,
)
    n = Int(n_qubits)
    N = 1 << n
    length(Ez) == N || throw(DimensionMismatch(
        "Ez length $(length(Ez)) != 2^$n_qubits = $N"))
    if channel !== nothing
        channel.n_qubits == n || throw(DimensionMismatch(
            "channel.n_qubits $(channel.n_qubits) != n_qubits $n"))
    end

    γ_init = Float64(gamma_init)
    γ_step = Float64(gamma_step)
    γ_max  = Float64(gamma_max)
    (γ_init ≥ 0.0 && γ_init ≤ 1.0) || throw(ArgumentError(
        "gamma_init must be in [0, 1]; got $γ_init"))
    (γ_max  ≥ 0.0 && γ_max  ≤ 1.0) || throw(ArgumentError(
        "gamma_max must be in [0, 1]; got $γ_max"))
    γ_step > 0.0 || throw(ArgumentError(
        "gamma_step must be positive; got $γ_step"))
    γ_init ≤ γ_max || throw(ArgumentError(
        "gamma_init ($γ_init) must be ≤ gamma_max ($γ_max)"))

    dt_val = Float64(dt)
    dt_val > 0.0 || throw(ArgumentError("dt must be positive; got $dt_val"))

    t_grid_v = Float64.(collect(t_grid))
    !isempty(t_grid_v) || throw(ArgumentError("t_grid must be non-empty"))
    all(>(0.0), t_grid_v) || throw(ArgumentError(
        "all t_grid entries must be positive; got $t_grid_v"))
    issorted(t_grid_v) || throw(ArgumentError(
        "t_grid must be sorted in non-decreasing order; got $t_grid_v"))

    K = Int(n_quench_samples)
    K > 0 || throw(ArgumentError("n_quench_samples must be positive; got $K"))

    β_val = Float64(beta)
    β_val > 0.0 || throw(ArgumentError("beta must be positive; got $β_val"))

    δ = Float64(qae_relative_precision)
    δ > 0.0 || throw(ArgumentError(
        "qae_relative_precision must be positive; got $δ"))

    # Frobenius α via a throwaway ExactTrotterEvolution; α depends only on Ez,
    # so any γ value in [0, 1] yields the same α.
    te_throwaway = ExactTrotterEvolution(n, Ez;
        gamma = 0.5, dt = dt_val, num_threads = 1)
    α = te_throwaway.alpha

    # N_QAE per BHMT 2002 Theorem 12 (cf. DESIGN §6.5):
    Ez_sq  = Ez .^ 2
    max_sq = maximum(Ez_sq)
    a_hat  = max_sq > 0.0 ? (sum(Ez_sq) / length(Ez_sq)) / max_sq : 1.0
    a_hat  = clamp(a_hat, 1e-12, 1.0)
    n_qae  = ceil(Int, 2π / (δ * sqrt(a_hat)))

    # Hack billing: each quench sample is charged as if it were one
    # independent evolution to mean(t_grid).
    avg_t  = sum(t_grid_v) / length(t_grid_v)
    per_sample_oracle = max(1, round(Int, avg_t / dt_val))

    return QuenchBHSampler(
        n, Ez, γ_init, γ_step, γ_max, t_grid_v, dt_val,
        K, β_val, δ, α, n_qae, per_sample_oracle,
        MersenneTwister(Int(seed)),
        Float64[],   # gamma_history (instrumentation, push by chain runner)
        channel,
    )
end


# =============================================================================
# Internal helpers
# =============================================================================

"Sample `n` i.i.d. integers in 0..length(P)-1 from probability vector `P`."
function _sample_from_probabilities(
    P::Vector{Float64}, n::Int; rng::AbstractRNG,
)::Vector{Int}
    cum = cumsum(P)
    total = cum[end]
    total > 0.0 || error("_sample_from_probabilities: zero probability mass")
    samples = Vector{Int}(undef, n)
    @inbounds for i in 1:n
        u = rand(rng) * total
        idx = searchsortedfirst(cum, u)
        idx = clamp(idx, 1, length(cum))
        samples[i] = idx - 1
    end
    return samples
end


# =============================================================================
# Chain runner
# =============================================================================

"""
    run_quench_bh_chain!(sampler, initial_state, T_budget;
                         solution_set=nothing,
                         threshold=0.0,
                         io=nothing, seed_for_csv=0,
                         record_first_P_avg=nothing)
        -> SamplerResult

Run the Quench-BH chain until cumulative oracle calls reach `T_budget`.

`threshold` (default 0.0): solution iff E(z) < threshold; also gates stage A
(hill-climb only fires when `E(z_current) ≥ threshold`).

If `io` is given, append per-chain-step rows in the 9-column NeurIPS pipeline
schema (matches `scripts/run_neurips_pipeline.jl::CHAIN_HEADER`); the caller
is responsible for writing the header and closing the handle.

`record_first_P_avg`: test instrumentation. If a length-2^n Vector{Float64}
is supplied, the runner copies P_avg into it after the first quench batch.
This observation does not change sampling and tests the time-averaging formula.
"""
function run_quench_bh_chain!(
    sampler::QuenchBHSampler,
    initial_state::Integer,
    T_budget::Integer;
    solution_set::Union{Set{Int}, Nothing} = nothing,
    threshold::Float64 = 0.0,
    io::Union{IO, Nothing} = nothing,
    seed_for_csv::Int = 0,
    record_first_P_avg::Union{Vector{Float64}, Nothing} = nothing,
    cum_oracle_out::Union{Vector{Int}, Nothing} = nothing,
    is_solution_out::Union{Vector{Bool}, Nothing} = nothing,
    # Resume kwargs (lock 2026-04-30, bit-exact resume protocol). Defaults give
    # legacy fresh-chain behaviour (n_qae bootstrap charged at start, all
    # counters zeroed). When resuming, the caller passes the cum_* values from
    # the chain CSV's last row + step_idx; the bootstrap counting is NOT
    # re-charged because it is already inside `start_cum_counting`.
    start_cum_counting::Int = -1,
    start_cum_grover::Int = 0,
    start_cum_classical::Int = 0,
    start_step_idx::Int = 0,
    start_first_hit_index::Union{Int, Nothing} = nothing,
)::SamplerResult

    n  = sampler.n_qubits
    Ez = sampler.Ez
    rng = sampler.rng
    dt  = sampler.dt
    t_grid = sampler.t_grid
    K   = sampler.n_quench_samples
    β   = sampler.beta
    γ_init = sampler.gamma_init
    γ_step = sampler.gamma_step
    γ_max  = sampler.gamma_max
    per_sample_oracle = sampler.per_sample_oracle
    N = 1 << n

    T = Int(T_budget)
    samples = Int[]
    proposals = ProposalInfo[]
    first_hit_index = start_first_hit_index

    # Resume protocol: start_cum_counting < 0 sentinel = fresh chain → charge
    # the one-shot Frobenius α QAE bootstrap. Else (resume): the bootstrap is
    # already accumulated inside start_cum_counting, do NOT re-charge.
    cum_counting  = start_cum_counting < 0 ? sampler.n_qae : start_cum_counting
    cum_grover    = start_cum_grover
    cum_classical = start_cum_classical
    total() = cum_counting + cum_grover + cum_classical

    # Instrumentation reset (per-run; tests inspect after run completes).
    empty!(sampler.gamma_history)
    first_p_avg_recorded = false
    if record_first_P_avg !== nothing
        length(record_first_P_avg) == N || throw(DimensionMismatch(
            "record_first_P_avg length $(length(record_first_P_avg)) != 2^n = $N"))
    end

    if total() ≥ T
        # Pathological: budget below setup cost.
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
                    # strict descent — jump to best neighbour, no extra oracle
                    current_z = best_z
                    current_E = best_E
                    n_climb_accepts += 1
                    if current_E < threshold
                        # Stepped into the solution set; skip stage A from now on
                        break
                    end
                else
                    # Hamming-1 local minimum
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

        # ============ stage B: quench batch + γ escalation ======================
        γ_local = γ_init
        z_pre   = current_z
        E_pre   = current_E
        accepted = false

        while !accepted && total() < T
            push!(sampler.gamma_history, γ_local)   # instrumentation (T7/T8)
            te = ExactTrotterEvolution(n, Ez;
                gamma = γ_local, dt = dt, num_threads = 1)

            # Time-smoothed averaging across t_grid (incremental evolution)
            fill!(state_buf, zero(ComplexF64))
            state_buf[z_pre + 1] = one(ComplexF64)
            fill!(P_total, 0.0)
            prev_t = 0.0
            for τ in t_grid
                incr_steps = max(1, round(Int, (τ - prev_t) / dt))
                if sampler.channel === nothing
                    evolve!(state_buf, te; steps = incr_steps)
                else
                    # NISQ: per-Trotter-step Pauli MCWF noise. Initial state
                    # is the classical basis state |z_pre⟩ — no superposition,
                    # so no separate prep-noise injection (the first
                    # noisy_evolve! step covers the prep-to-Trotter handoff).
                    noisy_evolve!(state_buf, te, sampler.channel;
                                  trotter_steps = incr_steps)
                end
                @inbounds for k in 1:N
                    P_total[k] += abs2(state_buf[k])
                end
                prev_t = τ
            end
            inv_grid_len = 1.0 / length(t_grid)
            @inbounds for k in 1:N
                P_avg[k] = P_total[k] * inv_grid_len
            end

            # Instrumentation (T9): record P_avg of the first quench batch only.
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
                E_i = Ez[z_i + 1]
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
                # Full rejection — escalate γ (capped at γ_max)
                new_γ = γ_local + γ_step
                γ_local = new_γ > γ_max ? γ_max : new_γ
            end
        end
    end

    accept_rate = n_climb_explores > 0 ?
        (n_climb_accepts / n_climb_explores) : 0.0
    return SamplerResult(samples, accept_rate, proposals, first_hit_index)
end


# =============================================================================
# GPU entry point (extension-provided)
# =============================================================================

"""
    run_quench_bh_chain_gpu(sampler_cfg::NamedTuple, initial_state, T_budget;
                            solution_set=nothing, threshold=0.0,
                            io=nothing, seed_for_csv=0,
                            rng=default_rng(),
                            precision=Float32) -> SamplerResult

GPU-accelerated Quench-BH. Implementation lives in `ext/qADVCUDAExt.jl` and
is only defined when CUDA is loaded.
"""
function run_quench_bh_chain_gpu end
