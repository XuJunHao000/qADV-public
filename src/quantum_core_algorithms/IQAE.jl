# IQAE.jl
# Iterative Quantum Amplitude Estimation (Grinko, Gacon, Zoufal, Woerner, 2021).
#
# Grinko et al. Algorithm 1 + FINDNEXTK (Algorithm 2) — no QFT, pure Grover iterator.
# Output: amplitude estimate â ≈ sin²(θ_a) with a (1-α) confidence interval.
#
# Three modes:
#   :analytic     — binomial-sample P = sin²((2k+1)θ) directly (no state vector; any n)
#   :state_vector — simulate Q^k on |ψ₀⟩, sample measurements (CPU C backend; n ≤ 20)
#   :state_vector_gpu — same, on CuArray state via CUDA kernels (ext)
#
# Oracle convention matches qADV: marked iff Ez[i] <= threshold (minimization).
#
# References
#   Grinko, Gacon, Zoufal, Woerner, npj Quantum Information 7, 52 (2021); arXiv:1912.05559
#   Brassard, Høyer, Mosca, Tapp, AMS Contemp. Math. 305, 53–74 (2002); quant-ph/0005055
#
# API
#   sched = IQAESchedule(epsilon_target=0.01, alpha=0.05)
#   iqae  = IterativeQuantumAmplitudeEstimation(n, Ez, threshold; schedule=sched,
#                                                mode=:analytic, rng=Xoshiro(42))
#   step_iqae!(iqae)
#   result = run_iqae!(iqae; max_queries=10^6)
#   verdict = decide_detection(iqae; M_null_max=..., M_signal_min=..., max_queries=...)

using Random: AbstractRNG, default_rng, rand
using Distributions: Binomial, Beta, quantile

#==============================================================================#
# IQAESchedule
#==============================================================================#

"""
    IQAESchedule(; epsilon_target, alpha, n_shots_per_round, T_max, ci_method)

Configuration for IQAE convergence.

# Fields
- `epsilon_target::Float64`: target half-width on amplitude a = M/N. Default 0.01.
- `alpha::Float64`: significance 1-α is confidence. Default 0.05.
- `n_shots_per_round::Int`: shots per iteration. Default 100.
- `T_max::Int`: maximum rounds. Default = ⌈log₂(π / (8·ε))⌉ + 2 (Grinko Theorem 1).
- `ci_method::Symbol`: `:chernoff` (Chernoff-Hoeffding, default) or `:clopper_pearson` (tighter).

Reference: Grinko et al. (2021), §3 and Supplementary.
"""
struct IQAESchedule
    epsilon_target::Float64
    alpha::Float64
    n_shots_per_round::Int
    T_max::Int
    ci_method::Symbol
end

function IQAESchedule(;
    epsilon_target::Float64 = 0.01,
    alpha::Float64 = 0.05,
    n_shots_per_round::Int = 100,
    T_max::Int = 0,
    ci_method::Symbol = :chernoff,
)
    0.0 < epsilon_target <= 0.5 || throw(ArgumentError(
        "epsilon_target must be in (0, 0.5], got $epsilon_target"))
    0.0 < alpha < 1.0 || throw(ArgumentError("alpha must be in (0, 1), got $alpha"))
    n_shots_per_round >= 1 || throw(ArgumentError(
        "n_shots_per_round must be >= 1, got $n_shots_per_round"))
    ci_method in (:chernoff, :clopper_pearson) || throw(ArgumentError(
        "ci_method must be :chernoff or :clopper_pearson, got $ci_method"))

    # Grinko Theorem 1: T_max = ⌈log₂(π/(8ε))⌉ is sufficient for convergence.
    # Add +2 margin for numerical slack (matches qiskit-algorithms).
    t_default = max(1, ceil(Int, log2(pi / (8 * epsilon_target))) + 2)
    T_max_resolved = T_max <= 0 ? t_default : T_max

    IQAESchedule(epsilon_target, alpha, n_shots_per_round, T_max_resolved, ci_method)
end

#==============================================================================#
# AmplitudeEstimate
#==============================================================================#

"""
    AmplitudeEstimate

Result of `run_iqae!`. Contains point estimate, confidence interval, and cost.

# Fields
- `a_hat::Float64`, `a_lo::Float64`, `a_hi::Float64`: amplitude estimate + CI
- `M_hat::Int`, `M_lo::Int`, `M_hi::Int`: integer-count estimate N·a with CI
- `theta_lo::Float64`, `theta_hi::Float64`: final θ interval in [0, π/2]
- `cumulative_queries::Int`: total oracle queries (weighted by Grover iteration depth)
- `cumulative_shots::Int`: total measurements
- `rounds::Int`: number of IQAE iterations
- `converged::Bool`
- `reason::Symbol`: `:precision_reached` | `:max_queries` | `:T_max`
"""
struct AmplitudeEstimate
    a_hat::Float64
    a_lo::Float64
    a_hi::Float64
    M_hat::Int
    M_lo::Int
    M_hi::Int
    theta_lo::Float64
    theta_hi::Float64
    cumulative_queries::Int
    cumulative_shots::Int
    rounds::Int
    converged::Bool
    reason::Symbol
end

#==============================================================================#
# IterativeQuantumAmplitudeEstimation
#==============================================================================#

const IQAEHistoryEntry = NamedTuple{
    (:round, :k, :scaling, :upper_half, :n_good, :n_shots,
     :pooled_good, :pooled_shots, :a_lo, :a_hi, :theta_lo, :theta_hi),
    Tuple{Int, Int, Int, Bool, Int, Int, Int, Int,
          Float64, Float64, Float64, Float64}
}

"""
    IterativeQuantumAmplitudeEstimation(n_qubits, Ez, threshold;
                                         schedule, mode=:analytic, rng, backend=:cpu)

IQAE estimator for a = |{x : Ez[x+1] <= threshold}| / 2^n_qubits.

# Arguments
- `n_qubits::Int`
- `Ez::Vector{Float64}`: energy landscape (length 2^n)
- `threshold::Float64`: oracle fires when `Ez[x+1] <= threshold`
- `schedule::IQAESchedule`
- `mode::Symbol`: `:analytic` (default) | `:state_vector`
- `rng::AbstractRNG`
- `backend::Symbol`: `:cpu` (default) | `:gpu` (only valid for `mode=:state_vector`)

# Oracle convention
Matches `GroverAnalytic`, `GroverEvolution`, `ThresholdTrotterEvolution`:
marked state iff `Ez[x+1] <= threshold`.
"""
mutable struct IterativeQuantumAmplitudeEstimation
    # immutable
    n_qubits::Int
    N::Int
    Ez::Vector{Float64}
    threshold::Float64
    schedule::IQAESchedule
    mode::Symbol
    backend::Symbol
    rng::AbstractRNG
    # precomputed
    r_true::Int                # exact count of marked states
    theta_true::Float64        # arcsin(√(r/N)) — used for analytic sampling
    # cached evolution handles
    ge::Any                    # GroverEvolution (CPU) or nothing
    ge_gpu_ctx::Any            # opaque GPU handle from ext; nothing on CPU
    # mutable state
    theta_lo::Float64
    theta_hi::Float64
    k_prev::Int
    upper_half::Bool
    cumulative_queries::Int
    cumulative_shots::Int
    round::Int
    history::Vector{IQAEHistoryEntry}
end

function IterativeQuantumAmplitudeEstimation(
    n_qubits::Int,
    Ez::Vector{Float64},
    threshold::Real;
    schedule::IQAESchedule = IQAESchedule(),
    mode::Symbol = :analytic,
    rng::AbstractRNG = default_rng(),
    backend::Symbol = :cpu,
    precision::Type{<:AbstractFloat} = Float64,  # GPU-only: ComplexF32 for n ≥ 28
)
    N = 1 << n_qubits
    length(Ez) == N || throw(DimensionMismatch(
        "Ez length $(length(Ez)) != 2^$n_qubits = $N"))
    mode in (:analytic, :state_vector) || throw(ArgumentError(
        "mode must be :analytic or :state_vector, got $mode"))
    backend in (:cpu, :gpu) || throw(ArgumentError(
        "backend must be :cpu or :gpu, got $backend"))

    thr = Float64(threshold)
    r = count(e -> e <= thr, Ez)
    # Edge handling: the estimator is still well-defined for r=0 and r=N because
    # sin²((2k+1)·0) = 0 and sin²((2k+1)·π/2) ≡ 1 (k even) / 0 (k odd).
    # But interval shrinkage is trivial — round-0 CI already contains the true value.
    # We allow these so pilot runs on pathological landscapes don't crash; the caller
    # should handle degenerate M via decide_detection or their own logic.
    theta_true = asin(sqrt(r / N))
    # We deliberately do NOT allocate a `marked_indices` vector here: at n=30
    # with r ~ N/2 that would be 4 GB of host RAM. "Good" membership is checked
    # against `Ez[s+1] <= thr` at sample-count time (O(n_shots) compares).

    ge = nothing
    ge_gpu_ctx = nothing
    if mode == :state_vector
        if backend == :cpu
            # Build CPU Grover handle: reuses libgrover.so oracle. Only used to apply Q^k.
            # r=0 and r=N are degenerate (no/all marked): skip handle creation,
            # but still allow analytic-equivalent sampling via :analytic fallback.
            if 0 < r < N
                ge = GroverEvolution(n_qubits, Ez; E0=thr)
            end
        else  # :gpu
            # Extension (qADVCUDAExt) defines the sole method of
            # _iqae_init_gpu_context. Without `using CUDA`, calling it throws
            # MethodError — rethrow as a friendly message.
            try
                ge_gpu_ctx = _iqae_init_gpu_context(n_qubits, Ez, thr, precision)
            catch e
                e isa MethodError && error(
                    "GPU backend requested but CUDA extension not loaded. " *
                    "Run `using CUDA` before constructing IQAE with backend=:gpu.")
                rethrow(e)
            end
        end
    end

    IterativeQuantumAmplitudeEstimation(
        n_qubits, N, copy(Ez), thr, schedule, mode, backend, rng,
        r, theta_true,
        ge, ge_gpu_ctx,
        0.0, pi / 2,          # initial [θ_lo, θ_hi] = [0, π/2]
        0, true,              # k_prev=0, upper_half=true
        0, 0, 0,
        IQAEHistoryEntry[],
    )
end

# GPU hook — declared here, implemented by qADVCUDAExt.
# Using `function _iqae_init_gpu_context end` keeps the method table empty so
# the CUDA extension is the unique method — avoiding precompile "method
# overwriting is not permitted" errors.
function _iqae_init_gpu_context end

#==============================================================================#
# FINDNEXTK (Grinko Algorithm 2)
#==============================================================================#

"""
    find_next_k(k_prev, theta_lo, theta_hi, upper_half_prev; min_ratio=2.0) -> (k, upper_half)

Algorithm 2 of Grinko et al. (2021). Find the largest k such that the scaled
interval `[(4k+2)·θ_lo, (4k+2)·θ_hi]` (mod 2π) lies entirely in one half-plane
([0,π] or [π,2π]). Falls back to `k_prev` if no k ≥ min_ratio·k_prev works.

Internal normalization follows qiskit-algorithms exactly:
  `t = θ / (2π)`,   so θ ∈ [0, π/2] ↔ t ∈ [0, 1/4].
The "upper half-circle" then means fractional part of K·t ∈ [0, 0.5]; "lower
half-circle" means ∈ [0.5, 1].

`min_ratio` enforces geometric growth for convergence (Grinko Thm 1: ≥ 2).
"""
function find_next_k(
    k_prev::Integer,
    theta_lo::Real,
    theta_hi::Real,
    upper_half_prev::Bool;
    min_ratio::Real = 2.0,
)
    theta_lo = Float64(theta_lo)
    theta_hi = Float64(theta_hi)
    min_ratio = Float64(min_ratio)
    k_prev = Int(k_prev)

    min_ratio > 1.0 || throw(ArgumentError("min_ratio must be > 1, got $min_ratio"))
    theta_lo >= 0 || throw(ArgumentError("theta_lo must be >= 0"))
    theta_hi <= pi / 2 + 1e-12 || throw(ArgumentError(
        "theta_hi must be ≤ π/2, got $(theta_hi)"))
    theta_lo <= theta_hi || throw(ArgumentError(
        "theta_lo $(theta_lo) > theta_hi $(theta_hi)"))

    # qiskit convention: t = θ / (2π)
    t_lo = theta_lo / (2 * pi)
    t_hi = theta_hi / (2 * pi)
    delta_t = t_hi - t_lo

    old_scaling = 4 * k_prev + 2

    if delta_t <= 0
        return (k_prev, upper_half_prev)
    end

    # Largest K such that K·(t_hi - t_lo) ≤ 0.5 (half of a full rotation in t-units).
    # In angle units that's K·(θ_hi - θ_lo) ≤ π — the half-plane constraint.
    max_scaling = floor(Int, 1 / (2 * delta_t))
    # Bring to form 4k+2 (valid K values): scaling = max - ((max-2) mod 4)
    scaling = max_scaling - mod(max_scaling - 2, 4)

    while scaling >= min_ratio * old_scaling
        theta_min_f = scaling * t_lo - floor(scaling * t_lo)
        theta_max_f = scaling * t_hi - floor(scaling * t_hi)

        if theta_min_f <= theta_max_f <= 0.5 && theta_min_f <= 0.5
            # Both fractional parts in upper half [0, 0.5]  (i.e. [0, π] in angle)
            k_new = div(scaling - 2, 4)
            return (k_new, true)
        elseif theta_max_f >= 0.5 && theta_max_f >= theta_min_f >= 0.5
            # Both in lower half [0.5, 1]  (i.e. [π, 2π] in angle)
            k_new = div(scaling - 2, 4)
            return (k_new, false)
        end
        scaling -= 4
    end

    # No feasible K found with geometric growth — stay at k_prev.
    (k_prev, upper_half_prev)
end

#==============================================================================#
# Confidence intervals
#==============================================================================#

"""
    chernoff_ci(n_good, n_shots, alpha, max_rounds) -> (p_lo, p_hi)

Chernoff-Hoeffding confidence interval on p̂ = n_good/n_shots at level 1-α.
Applies the Grinko Bonferroni correction: use α' = α/T_max so union-bound coverage
holds across all rounds.

Formula: ε = √(log(2·T/α) / (2·n_shots)) — standard Hoeffding 1-sided bound ×2 for 2-sided.
qiskit-algorithms uses ε = √(3·log(2·T/α) / n_shots) (a slightly looser form).
We follow qiskit for compatibility; both give valid (1-α) coverage.
"""
function chernoff_ci(n_good::Int, n_shots::Int, alpha::Float64, max_rounds::Int)
    p_hat = n_good / n_shots
    # qiskit-algorithms formula (conservative Chernoff bound for binomial)
    eps = sqrt(3 * log(2 * max_rounds / alpha) / n_shots)
    (max(0.0, p_hat - eps), min(1.0, p_hat + eps))
end

"""
    clopper_pearson_ci(n_good, n_shots, alpha, max_rounds) -> (p_lo, p_hi)

Clopper-Pearson (exact) confidence interval using Beta quantiles. Tighter than
Chernoff-Hoeffding but slower. Bonferroni-corrected level α/T.
"""
function clopper_pearson_ci(n_good::Int, n_shots::Int, alpha::Float64, max_rounds::Int)
    alpha_corr = alpha / max_rounds
    lo_q = alpha_corr / 2
    hi_q = 1 - alpha_corr / 2
    p_lo = n_good == 0 ? 0.0 : quantile(Beta(n_good, n_shots - n_good + 1), lo_q)
    p_hi = n_good == n_shots ? 1.0 : quantile(Beta(n_good + 1, n_shots - n_good), hi_q)
    (p_lo, p_hi)
end

function _confidence_interval(
    method::Symbol,
    n_good::Int,
    n_shots::Int,
    alpha::Float64,
    max_rounds::Int,
)
    if method == :chernoff
        chernoff_ci(n_good, n_shots, alpha, max_rounds)
    elseif method == :clopper_pearson
        clopper_pearson_ci(n_good, n_shots, alpha, max_rounds)
    else
        error("unknown ci_method: $method")
    end
end

#==============================================================================#
# θ-interval update from measurement CI
#==============================================================================#

"""
    update_theta_from_p(theta_lo_prev, theta_hi_prev, K, p_lo, p_hi, upper_half) -> (θ_lo, θ_hi)

Invert `p = sin²((K/2)·θ)` on the half-plane selected by `upper_half` and
rescale by K, reusing the integer part from the previous interval. Follows
qiskit-algorithms convention where t = θ/(2π):

    upper_half: t_min_i = arccos(1-2·p_lo)/(2π),  t_max_i = arccos(1-2·p_hi)/(2π)
    lower_half: t_min_i = 1 − arccos(1-2·p_hi)/(2π), t_max_i = 1 − arccos(1-2·p_lo)/(2π)
    t_u = (⌊K·t_u_prev⌋ + t_max_i) / K,   t_l analogously
"""
function update_theta_from_p(
    theta_lo_prev::Float64,
    theta_hi_prev::Float64,
    K::Int,
    p_lo::Float64,
    p_hi::Float64,
    upper_half::Bool,
)
    p_lo_c = clamp(p_lo, 0.0, 1.0)
    p_hi_c = clamp(p_hi, 0.0, 1.0)
    # arccos(1-2p)/(2π) ∈ [0, 0.5] — monotone increasing in p.
    a_lo = acos(1 - 2 * p_lo_c) / (2 * pi)
    a_hi = acos(1 - 2 * p_hi_c) / (2 * pi)

    if upper_half
        t_min_i, t_max_i = a_lo, a_hi
    else
        # Lower half: t_frac = 1 - arccos(...)/2π, and direction flips.
        t_min_i = 1 - a_hi
        t_max_i = 1 - a_lo
    end

    t_lo_prev = theta_lo_prev / (2 * pi)
    t_hi_prev = theta_hi_prev / (2 * pi)
    # qiskit: theta_u = (int(K·t_u_prev) + t_max_i) / K; analog for theta_l
    # `int` here is truncation toward zero; both args are non-negative so ≡ floor.
    t_lo_new = (floor(Int, K * t_lo_prev) + t_min_i) / K
    t_hi_new = (floor(Int, K * t_hi_prev) + t_max_i) / K

    theta_lo_new = 2 * pi * t_lo_new
    theta_hi_new = 2 * pi * t_hi_new

    # Monotone shrinkage: intersect with previous interval.
    theta_lo_final = max(theta_lo_prev, theta_lo_new)
    theta_hi_final = min(theta_hi_prev, theta_hi_new)
    if theta_lo_final > theta_hi_final
        # Numerical drift — keep previous interval (algorithm will re-measure next round).
        return (theta_lo_prev, theta_hi_prev)
    end
    (theta_lo_final, theta_hi_final)
end

#==============================================================================#
# Measurement primitives
#==============================================================================#

"""
    _sample_good_count(iqae, k, n_shots) -> Int

Run n_shots measurements of `Q^k |ψ₀⟩` and return the count of "good" outcomes
(i.e., outcomes in marked_indices).

Dispatch:
  - :analytic → Binomial(n_shots, sin²((2k+1)θ_true))
  - :state_vector + :cpu → apply GroverEvolution C backend, sample state
  - :state_vector + :gpu → delegate to CUDA kernel
"""
function _sample_good_count(
    iqae::IterativeQuantumAmplitudeEstimation,
    k::Int,
    n_shots::Int,
)::Int
    if iqae.mode == :analytic
        p = sin((2k + 1) * iqae.theta_true)^2
        # clamp for numerical safety at boundaries
        p = clamp(p, 0.0, 1.0)
        # draw Binomial(n_shots, p) via sum of Bernoullis → avoid adding Distributions.sampler overhead
        # For n_shots up to ~1e5 this is fine; for huge n_shots prefer a normal approximation.
        n_good = 0
        for _ in 1:n_shots
            n_good += rand(iqae.rng) < p ? 1 : 0
        end
        return n_good
    elseif iqae.mode == :state_vector
        if iqae.backend == :cpu
            return _sample_good_count_cpu(iqae, k, n_shots)
        else
            return _sample_good_count_gpu(iqae, k, n_shots)
        end
    else
        error("unknown mode: $(iqae.mode)")
    end
end

function _sample_good_count_cpu(
    iqae::IterativeQuantumAmplitudeEstimation,
    k::Int,
    n_shots::Int,
)::Int
    # Degenerate (r = 0 or r = N): no GroverEvolution built. Fall back to exact prob.
    if iqae.ge === nothing
        p = sin((2k + 1) * iqae.theta_true)^2
        n_good = 0
        for _ in 1:n_shots
            n_good += rand(iqae.rng) < clamp(p, 0.0, 1.0) ? 1 : 0
        end
        return n_good
    end

    state = grover_search(iqae.ge; iterations=k)
    samples = sample(state, n_shots; rng=iqae.rng)
    # Membership check by direct Ez compare — avoids materializing a marked_indices
    # vector (which at n=30 with r~N/2 would be 4 GB host RAM).
    count(s -> iqae.Ez[s + 1] <= iqae.threshold, samples)
end

# GPU sampling hook — declared empty; implementation lives in qADVCUDAExt.
function _sample_good_count_gpu end

#==============================================================================#
# L_max (Grinko Eq. 9-10) — "no overshooting" scaling factor
#==============================================================================#

"""
L_max governs the shot count adjustment at large K. From Grinko Eq. (9)-(10):

    L_max = π / (4 · ε_target) · (1 - 2 sin(π/14))^2 / 32

Used only when Kᵢ > ⌈L_max/ε⌉ to rescale N_shots so query count stays optimal.
In practice, Grinko's IQAE paper §4 indicates this is a minor refinement; we
follow the qiskit convention which uses fixed N_shots unless configured.
"""
function _no_overshoot_shots(schedule::IQAESchedule, K::Int, L_max::Float64)
    base = schedule.n_shots_per_round
    thresh = ceil(Int, L_max / schedule.epsilon_target)
    if K > thresh
        # Reduce shots to avoid wasting queries past precision plateau.
        adj = ceil(Int, base * L_max / schedule.epsilon_target / K / 10)
        return max(1, adj)
    end
    base
end

#==============================================================================#
# step_iqae!  &  run_iqae!
#==============================================================================#

"""
    step_iqae!(iqae) -> (; round, k, scaling, upper_half, n_good, n_shots, a_lo, a_hi,
                          theta_lo, theta_hi, converged)

One IQAE iteration: pick next k, measure n_shots good counts, update interval.
"""
function step_iqae!(iqae::IterativeQuantumAmplitudeEstimation)
    sched = iqae.schedule

    # 1. pick k_i from Algorithm 2
    k, upper = find_next_k(iqae.k_prev, iqae.theta_lo, iqae.theta_hi, iqae.upper_half)
    K = 4k + 2

    # 2. shot count (optionally with Grinko Eq. 9-10 no-overshoot adjustment)
    L_max = pi / (4 * sched.epsilon_target) * (1 - 2 * sin(pi / 14))^2 / 32
    n_shots = _no_overshoot_shots(sched, K, L_max)

    # 3. measure
    n_good = _sample_good_count(iqae, k, n_shots)

    # 4. POOL consecutive same-K rounds so CI tightens with accumulated shots
    #    (Grinko §4 / qiskit-algorithms iae.py estimate()).
    pooled_good = n_good
    pooled_shots = n_shots
    if !isempty(iqae.history)
        j = length(iqae.history)
        while j >= 1 && iqae.history[j].k == k
            pooled_good += iqae.history[j].n_good
            pooled_shots += iqae.history[j].n_shots
            j -= 1
        end
    end

    # 5. CI on p̂ (from pooled shots)
    (p_lo, p_hi) = _confidence_interval(sched.ci_method, pooled_good, pooled_shots,
                                        sched.alpha, sched.T_max)

    # 6. invert to θ-interval
    (theta_lo_new, theta_hi_new) =
        update_theta_from_p(iqae.theta_lo, iqae.theta_hi, K, p_lo, p_hi, upper)

    # 7. commit state
    iqae.theta_lo = theta_lo_new
    iqae.theta_hi = theta_hi_new
    iqae.k_prev = k
    iqae.upper_half = upper
    # Oracle call count: Grinko uses N_queries = shots · k for Q^k circuits
    # (Q has one oracle call; total k·shots — the "+1" for state prep is O(1) and
    # amortized in the big-O, and qiskit drops it here too).
    iqae.cumulative_queries += k * n_shots
    iqae.cumulative_shots += n_shots
    iqae.round += 1

    a_lo = sin(theta_lo_new)^2
    a_hi = sin(theta_hi_new)^2

    entry = (round=iqae.round, k=k, scaling=K, upper_half=upper,
             n_good=n_good, n_shots=n_shots,
             pooled_good=pooled_good, pooled_shots=pooled_shots,
             a_lo=a_lo, a_hi=a_hi,
             theta_lo=theta_lo_new, theta_hi=theta_hi_new)::IQAEHistoryEntry
    push!(iqae.history, entry)

    converged = (a_hi - a_lo) / 2 < sched.epsilon_target

    (; round=iqae.round, k, scaling=K, upper_half=upper, n_good, n_shots,
       pooled_good, pooled_shots, a_lo, a_hi,
       theta_lo=theta_lo_new, theta_hi=theta_hi_new, converged)
end

"""
    run_iqae!(iqae; max_queries=typemax(Int)) -> AmplitudeEstimate

Run IQAE until half-CI width < ε_target, `T_max` rounds elapse, or
cumulative oracle queries exceed `max_queries`.
"""
function run_iqae!(
    iqae::IterativeQuantumAmplitudeEstimation;
    max_queries::Int = typemax(Int),
)::AmplitudeEstimate
    reason = :max_queries
    while iqae.round < iqae.schedule.T_max && iqae.cumulative_queries < max_queries
        event = step_iqae!(iqae)
        if event.converged
            reason = :precision_reached
            break
        end
    end
    if iqae.round >= iqae.schedule.T_max && reason != :precision_reached
        reason = :T_max
    end
    _finalize_result(iqae, reason)
end

function _finalize_result(iqae::IterativeQuantumAmplitudeEstimation, reason::Symbol)
    a_lo = sin(iqae.theta_lo)^2
    a_hi = sin(iqae.theta_hi)^2
    a_hat = (a_lo + a_hi) / 2
    AmplitudeEstimate(
        a_hat, a_lo, a_hi,
        round(Int, iqae.N * a_hat),
        floor(Int, iqae.N * a_lo),
        ceil(Int, iqae.N * a_hi),
        iqae.theta_lo, iqae.theta_hi,
        iqae.cumulative_queries, iqae.cumulative_shots,
        iqae.round,
        reason != :max_queries,
        reason,
    )
end

#==============================================================================#
# Detection wrapper
#==============================================================================#

const DecisionResult = NamedTuple{
    (:verdict, :M_hat, :M_ci, :queries, :rounds, :reason),
    Tuple{Symbol, Int, Tuple{Int,Int}, Int, Int, Symbol}
}

"""
    decide_detection(iqae; M_null_max, M_signal_min, max_queries=typemax(Int)) -> NamedTuple

Run IQAE until the CI on M either excludes [0, M_null_max] (→ `:signal`) or
[M_signal_min, N] (→ `:null`), or budget exhausts (→ `:inconclusive`).

# Arguments
- `M_null_max::Int`: largest M consistent with null hypothesis
- `M_signal_min::Int`: smallest M expected under signal
- `max_queries::Int`

# Returns
NamedTuple `(verdict, M_hat, M_ci, queries, rounds, reason)` with
`verdict ∈ {:signal, :null, :inconclusive}`.
"""
function decide_detection(
    iqae::IterativeQuantumAmplitudeEstimation;
    M_null_max::Int,
    M_signal_min::Int,
    max_queries::Int = typemax(Int),
)::DecisionResult
    M_null_max >= 0 || throw(ArgumentError("M_null_max must be >= 0"))
    M_signal_min >= 1 || throw(ArgumentError("M_signal_min must be >= 1"))
    M_null_max < M_signal_min || throw(ArgumentError(
        "M_null_max ($M_null_max) must be < M_signal_min ($M_signal_min)"))

    reason = :max_queries
    verdict = :inconclusive
    while iqae.round < iqae.schedule.T_max && iqae.cumulative_queries < max_queries
        step_iqae!(iqae)
        M_lo = floor(Int, iqae.N * sin(iqae.theta_lo)^2)
        M_hi = ceil(Int, iqae.N * sin(iqae.theta_hi)^2)
        if M_lo > M_null_max
            verdict = :signal; reason = :precision_reached; break
        elseif M_hi < M_signal_min
            verdict = :null; reason = :precision_reached; break
        end
    end
    if iqae.round >= iqae.schedule.T_max && verdict == :inconclusive
        reason = :T_max
    end

    a_hat = (sin(iqae.theta_lo)^2 + sin(iqae.theta_hi)^2) / 2
    M_hat = round(Int, iqae.N * a_hat)
    M_lo = floor(Int, iqae.N * sin(iqae.theta_lo)^2)
    M_hi = ceil(Int, iqae.N * sin(iqae.theta_hi)^2)
    (verdict=verdict, M_hat=M_hat, M_ci=(M_lo, M_hi),
     queries=iqae.cumulative_queries, rounds=iqae.round, reason=reason)
end
