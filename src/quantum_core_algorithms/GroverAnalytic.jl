# GroverAnalytic.jl
# Exact analytic formulas for discrete Grover search and quantum counting.
#
# Grover's algorithm stays in a 2D subspace spanned by |w⟩ (marked) and |w⊥⟩ (unmarked).
# The Grover operator is a rotation by 2θ in this subspace, where θ = arcsin(√(r/N)).
# This means the entire dynamics can be computed analytically without state vector simulation.
#
# Reference: Gao et al., Phys. Rev. Research 4, 023006 (2022), Eqs. (14)-(21), Appendix B.
#
# API:
#   g = GroverAnalytic(n_qubits, Ez; E0=threshold)
#   p_match(g, k)              # P(marked) after k Grover iterations
#   p_match_optimal(g)         # P(marked) at optimal k
#   sample_grover(g, k, n_samples; marked_indices=...)
#   quantum_counting_pmf(g, p) # Counting register probability distribution
#   estimate_r_from_b(b, p, N) # Estimate r from counting register outcome

using Random: AbstractRNG, default_rng, rand

"""
    GroverAnalytic

Exact analytic model for discrete Grover search.

The Grover operator G = (2|s⟩⟨s| - I) · U_f is a rotation by 2θ in the 2D subspace
{|w⟩, |w⊥⟩}, where θ = arcsin(√(r/N)). After k iterations:

    P(match) = sin²((2k+1)θ)

No state vector simulation needed — this is an exact result, not an approximation.

# Fields
- `n_qubits::Int`, `N::Int`
- `r::Int`: TRUE number of marked states (`count(Ez ≤ E0)`); always exact, even
  in PE-counting mode. Drives `theta` (physical sampling distribution).
- `theta::Float64`: TRUE `arcsin(√(r/N))`. `p_match(g, k)` uses this to give the
  physically realised P_match in cheating simulations.
- `k_opt::Int`: optimal Grover iteration count chosen by the *algorithm*. In
  standard mode this is `round(π/(4θ) − 1/2)`. In PE-counting mode this is
  derived from `M_estimate` (the algorithm's belief) and may differ from the
  true optimal — that's the price of running the algorithm without ground truth.
- `M_estimate::Int`: what the algorithm believes `r` is. Equals `r` in
  standard-knowledge mode; equals the PE estimate `M̂` after
  `GroverAnalytic_with_counting`.
- `sorted_idx::Vector{Int}`: 0-indexed permutation of `0..N-1` such that
  `sorted_idx[1:r]` are TRUE marked, `sorted_idx[r+1:end]` are TRUE unmarked.
  Cached once at construction so `sample_grover` does not re-allocate the
  unmarked list per call (was 264 MB at n=25). Empty `Int[]` means lazy-mode
  (legacy: caller must pass `marked_indices` to `sample_grover`).
- `counting_oracle_charge::Int`: oracle calls consumed by the PE-counting
  bootstrap when `M_estimate ≠ r`. `0` in standard mode; sums of bootstrap +
  main-attempt costs in PE mode.
"""
struct GroverAnalytic
    n_qubits::Int
    N::Int
    r::Int
    theta::Float64
    k_opt::Int
    M_estimate::Int
    sorted_idx::Vector{Int}
    counting_oracle_charge::Int
end

"""
    GroverAnalytic(n_qubits, Ez; E0)

Construct analytic Grover model from energy vector and threshold.

Marked states are those with Ez[i] ≤ E0 (same convention as ThresholdTrotterEvolution).

# Arguments
- `n_qubits::Int`: Number of qubits
- `Ez::Vector{Float64}`: Energy vector of length 2^n
- `E0::Real`: Threshold energy

# Example
```julia
n = 10; N = 2^n
Ez = randn(N)
g = GroverAnalytic(n, Ez; E0=median(Ez))
p_match_optimal(g)  # ≈ 1.0 for large N
```
"""
function GroverAnalytic(n_qubits::Int, Ez::Vector{Float64}; E0::Real,
                         cache_sorted_idx::Bool = true)
    N = 1 << n_qubits
    length(Ez) == N || throw(DimensionMismatch("Ez length $(length(Ez)) != 2^$n_qubits = $N"))

    thr = Float64(E0)
    r = count(e -> e <= thr, Ez)
    r > 0 || error("No marked states (all Ez > E0). Grover requires at least 1 marked state.")
    r < N || error("All states marked (r = N). Grover requires at least 1 unmarked state.")

    theta = asin(sqrt(r / N))
    # PRR Eq. (21): k_opt = round(π/(4θ) - 1/2)
    k_opt = round(Int, π / (4 * theta) - 0.5)
    k_opt = max(k_opt, 0)

    sorted_idx = cache_sorted_idx ? _build_marked_first_perm(Ez, thr, N, r) : Int[]

    GroverAnalytic(n_qubits, N, r, theta, k_opt, r, sorted_idx, 0)
end

"""
    GroverAnalytic_with_counting(n_qubits, Ez; E0, rng)

Construct a `GroverAnalytic` whose `r` is *estimated* via PE counting (Gao 2022
PRR §II.D) instead of read out by classical enumeration. Charges `2^p − 1`
oracle calls per attempt (stored in `counting_oracle_charge`), enabling
oracle-honest accounting in downstream samplers (`FixedGroverSampler` etc.).

# Arguments
- `n_qubits::Int`, `Ez::Vector{Float64}`, `E0::Real`
- `rng::AbstractRNG`: seed for the PE outcome sample.

The counting register `p` is fully determined: bootstrap at Gao default
`p_init` to estimate M̂_boot, then adaptive `p* = adaptive_counting_p(N, M̂_boot)`
for the production attempt. Single attempt per stage (no median amplification),
success ≥ 81% per BHMT 2002.

The returned struct's `r` is the M̂ estimate, `theta` and `k_opt` derived from
M̂. `sorted_idx` is still keyed by the *true* threshold split (the cheating
simulator knows where solutions are; the sampler just charges the oracle as if
the algorithm only knew M̂).
"""
function GroverAnalytic_with_counting(
    n_qubits::Int,
    Ez::Vector{Float64};
    E0::Real,
    rng::AbstractRNG = default_rng(),
    cache_sorted_idx::Bool = true,
)
    N = 1 << n_qubits
    length(Ez) == N || throw(DimensionMismatch("Ez length $(length(Ez)) != 2^$n_qubits = $N"))

    thr = Float64(E0)
    r_true = count(e -> e <= thr, Ez)
    r_true > 0 || error("No marked states (all Ez > E0). Grover requires at least 1 marked state.")
    r_true < N || error("All states marked (r = N). Grover requires at least 1 unmarked state.")

    a_true = r_true / N

    # Bootstrap counting at Gao default p_init, then reback adaptive p* and
    # do the production attempt. Both attempts charge oracle.
    p_init = gao_default_p(N)
    qc_init = QuantumCountingPE(p_init, N)
    boot = quantum_counting_attempt(qc_init, a_true, rng)
    M_boot = boot.M_hat
    bootstrap_charge = boot.oracle_cost

    p_eff = adaptive_counting_p(N, M_boot)
    qc = QuantumCountingPE(p_eff, N)
    main = quantum_counting_attempt(qc, a_true, rng)
    M_hat = main.M_hat
    main_charge = main.oracle_cost

    # M̂ can be 0 in pathological cases — clamp to ≥1 so we still have a finite
    # k_opt (downstream code degenerates gracefully via k_opt = 0 if a_hat tiny).
    M_eff = max(M_hat, 1)
    a_hat = M_eff / N
    theta_hat = asin(sqrt(a_hat))
    k_opt = max(0, round(Int, π / (4 * theta_hat) - 0.5))

    # Physical reality: theta_true derived from r_true (sampling distribution).
    a_true_use = r_true / N
    theta_true = asin(sqrt(a_true_use))

    sorted_idx = cache_sorted_idx ? _build_marked_first_perm(Ez, thr, N, r_true) : Int[]

    GroverAnalytic(
        n_qubits, N,
        r_true,            # TRUE marked count (governs sampling)
        theta_true,        # TRUE θ
        k_opt,             # algorithm-chosen k from M̂
        M_eff,             # algorithm's belief
        sorted_idx,
        bootstrap_charge + main_charge,
    )
end

# Build a permutation `sorted_idx` of {0, …, N-1} such that
# `sorted_idx[1:r]` lists the marked indices and `sorted_idx[r+1:N]` the unmarked
# ones, both in their original Ez order. O(N) time, O(N) memory — but allocated
# *once* at construction, then reused across all `sample_grover` calls.
function _build_marked_first_perm(Ez::Vector{Float64}, thr::Float64,
                                    N::Int, r::Int)::Vector{Int}
    out = Vector{Int}(undef, N)
    head = 1
    tail = r + 1
    @inbounds for i in 0:(N - 1)
        if Ez[i + 1] <= thr
            out[head] = i
            head += 1
        else
            out[tail] = i
            tail += 1
        end
    end
    out
end

#==============================================================================#
# Grover Search (Algorithm 1)
#==============================================================================#

"""
    p_match(g::GroverAnalytic, k::Int) -> Float64

Probability of measuring a marked state after k Grover iterations.

    P(match) = sin²((2k+1)θ)

This is exact — PRR Eq. (20).
"""
function p_match(g::GroverAnalytic, k::Int)::Float64
    k >= 0 || throw(ArgumentError("k must be non-negative, got $k"))
    sin((2k + 1) * g.theta)^2
end

"""
    p_match_optimal(g::GroverAnalytic) -> Float64

Probability of measuring a marked state at the optimal number of iterations k_opt.
"""
p_match_optimal(g::GroverAnalytic)::Float64 = p_match(g, g.k_opt)

"""
    sample_grover(g::GroverAnalytic, k::Int, n_samples::Int;
                  marked_indices::Vector{Int}, rng=default_rng()) -> Vector{Int}

Analytic sampling from Grover search after k iterations.

All marked states have equal amplitude, all unmarked states have equal amplitude.
So sampling is: with probability P(match) pick uniformly from marked_indices,
otherwise pick uniformly from unmarked indices.

# Arguments
- `g::GroverAnalytic`: Analytic Grover model
- `k::Int`: Number of Grover iterations
- `n_samples::Int`: Number of samples to draw
- `marked_indices::Vector{Int}`: 0-indexed indices of marked states
- `rng`: Random number generator

# Returns
- `Vector{Int}`: Sampled state indices (0-indexed)
"""
function sample_grover(
    g::GroverAnalytic,
    k::Int,
    n_samples::Int;
    marked_indices::Union{Vector{Int}, Nothing} = nothing,
    rng = default_rng()
)::Vector{Int}
    n_samples > 0 || throw(ArgumentError("n_samples must be positive"))

    p = p_match(g, k)
    results = Vector{Int}(undef, n_samples)

    # Fast path: struct's cached `sorted_idx` splits TRUE marked / unmarked,
    # so block sampling is O(1) per draw with zero per-call alloc beyond the
    # output vector.
    if !isempty(g.sorted_idx)
        sorted = g.sorted_idx
        r = g.r  # TRUE marked count (struct invariant)
        @inbounds for s in 1:n_samples
            if rand(rng) < p
                results[s] = sorted[rand(rng, 1:r)]
            else
                results[s] = sorted[rand(rng, (r + 1):g.N)]
            end
        end
        return results
    end

    # Legacy path: caller passed marked_indices (no cached perm).
    marked_indices === nothing && throw(ArgumentError(
        "GroverAnalytic constructed without sorted_idx cache requires the " *
        "marked_indices keyword."))
    length(marked_indices) == g.r || error(
        "marked_indices length $(length(marked_indices)) != r=$(g.r)"
    )

    marked_set = Set(marked_indices)
    unmarked_indices = [i for i in 0:g.N-1 if !(i in marked_set)]

    for s in 1:n_samples
        if rand(rng) < p
            results[s] = marked_indices[rand(rng, 1:g.r)]
        else
            results[s] = unmarked_indices[rand(rng, 1:length(unmarked_indices))]
        end
    end

    results
end

#==============================================================================#
# Quantum Counting (Algorithm 2)
#==============================================================================#

"""
    quantum_counting_pmf(g::GroverAnalytic, p::Int) -> Vector{Float64}

Probability mass function for the counting register outcome in quantum counting.

Returns P(b) for b = 0, 1, ..., 2^p - 1, where p is the number of counting qubits.

Based on PRR Appendix B, Eq. (B2). The Grover operator has eigenvalues e^{±2iθ},
so the counting register measures an estimate of θ. The PMF is:

    P(b) = (1/2^{2p}) |sin(2^p·θ) / sin(θ - πb/2^p)|²    (for each eigenvalue)

summed over both eigenvalues ±θ.

# Arguments
- `g::GroverAnalytic`: Analytic Grover model
- `p::Int`: Number of counting qubits (counting register size)

# Returns
- `Vector{Float64}`: PMF of length 2^p (0-indexed outcomes)
"""
function quantum_counting_pmf(g::GroverAnalytic, p::Int)::Vector{Float64}
    p > 0 || throw(ArgumentError("p must be positive, got $p"))
    Np = 1 << p  # 2^p
    theta = g.theta

    pmf = Vector{Float64}(undef, Np)
    sin_num = sin(Np * theta)^2  # numerator is same for all b

    for b in 0:Np-1
        # Contribution from eigenvalue e^{+2iθ}: phase = θ/π
        denom_plus = sin(theta - π * b / Np)
        # Contribution from eigenvalue e^{-2iθ}: phase = (π-θ)/π
        denom_minus = sin((π - theta) - π * b / Np)

        # Handle near-zero denominators (constructive interference peaks)
        term_plus = abs(denom_plus) > 1e-12 ? sin_num / (Np * denom_plus)^2 : 1.0
        term_minus = abs(denom_minus) > 1e-12 ? sin_num / (Np * denom_minus)^2 : 1.0

        # Each eigenvalue contributes with weight 1/2 (from |s⟩ = (|s+⟩ + |s-⟩)/√2)
        pmf[b+1] = 0.5 * (term_plus + term_minus)
    end

    # Normalize to handle numerical edge cases
    total = sum(pmf)
    if abs(total - 1.0) > 1e-6
        pmf ./= total
    end

    pmf
end

"""
    estimate_r_from_b(b::Int, p::Int, N::Int) -> Int

Estimate the number of marked states r from a counting register measurement outcome b.

Based on PRR Eq. (29):
    θ* = bπ/2^p  (if b ≤ 2^{p-1})
    θ* = π - bπ/2^p  (if b > 2^{p-1})

Then r* = round(N · sin²(θ*)).

# Arguments
- `b::Int`: Measured counting register value (0-indexed)
- `p::Int`: Number of counting qubits
- `N::Int`: Total number of states (2^n)

# Returns
- `Int`: Estimated number of marked states
"""
function estimate_r_from_b(b::Int, p::Int, N::Int)::Int
    Np = 1 << p
    0 <= b < Np || throw(ArgumentError("b must be in [0, 2^p), got $b"))

    # PRR Eq. (29)
    if b <= Np >> 1
        theta_est = b * π / Np
    else
        theta_est = π - b * π / Np
    end

    r_est = round(Int, N * sin(theta_est)^2)
    clamp(r_est, 0, N)
end
