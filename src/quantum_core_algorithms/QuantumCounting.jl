# QuantumCounting.jl
# Phase-Estimation-on-Grover-operator quantum counting (Brassard, Høyer, Mosca,
# Tapp 2002; Gao, Hayes, Croke, Messenger, Veitch *Phys. Rev. Research* 4, 023006
# (2022), §II.D).
#
# Goal: estimate the marked fraction `a = M / N_states` (or `a_d = M_d / |B_d|`
# inside a Hamming-ball Dicke state) from a phase-estimation circuit on the
# Grover operator Q. Output `M̂ = round(N_states · sin²(θ̂))`, with oracle cost
# `2^p − 1` per call.
#
# Two backends, statistically equivalent (Born-rule):
#   :analytic     — sample b from the closed-form sinc² PMF P(b|θ); O(2^p).
#                   Production path (wall ~µs at p=10).
#   :state_vector — explicitly build the joint counting+search register,
#                   apply Hadamards, controlled-Q^{2^j} chain, inverse QFT,
#                   then sample the counting marginal. n_search + p ≤ 18 in
#                   practice (joint state up to 2^18 = 256K complex). Test-only
#                   path used to KS-validate the closed form.
#
# Cost convention (oracle-honest, paper-facing):
#   1 PE counting attempt = sum_{j=0}^{p-1} 2^j = 2^p − 1 oracle calls.
#   Single attempt (Gao 2022 default), success ≥ 8/π² ≈ 81%.
#
# References
#   Gao, Hayes, Croke, Messenger, Veitch, Phys. Rev. Research 4, 023006 (2022)
#   Brassard, Høyer, Mosca, Tapp, AMS Contemp. Math. 305, 53-74 (2002)
#   Cleve, Ekert, Macchiavello, Mosca, Proc. R. Soc. A 454, 339 (1998)

using Random: AbstractRNG, default_rng, rand
using Statistics: median

#==============================================================================#
# QuantumCountingPE struct
#==============================================================================#

"""
    QuantumCountingPE

Configuration for one quantum counting subroutine call.

# Fields
- `p::Int`: counting register size; cost = `2^p − 1` oracle calls per attempt.
- `n_states::Int`: size of the search subspace (N = 2^n for full Hilbert space,
  `|B_d|` for a Hamming-ball Dicke prep). Drives M̂ reconstruction.
"""
struct QuantumCountingPE
    p::Int
    n_states::Int
    function QuantumCountingPE(p::Int, n_states::Int)
        p >= 1 || throw(ArgumentError("p must be ≥ 1, got $p"))
        n_states >= 1 || throw(ArgumentError("n_states must be ≥ 1, got $n_states"))
        new(p, n_states)
    end
end

"""
    counting_oracle_cost(qc::QuantumCountingPE) -> Int

Total oracle calls per `quantum_counting_attempt!` call: `2^p − 1`.
"""
counting_oracle_cost(qc::QuantumCountingPE)::Int = (1 << qc.p) - 1

"""
    gao_default_p(n_states::Int) -> Int

Bootstrap counting-register size from Gao 2022:
`p_init = ⌈(1/2) log₂ n_states⌉`. Used once per cell to estimate `M̂` cheaply
before reback-deriving an adaptive `p*` (see `adaptive_counting_p`).
"""
function gao_default_p(n_states::Int)::Int
    n_states >= 2 || return 2
    max(2, ceil(Int, 0.5 * log2(n_states)))
end

"""
    adaptive_counting_p(n_states::Int, M_estimate::Int; safety_factor=π^2/2) -> Int

Per-cell adaptive p* given a bootstrap M̂. Targets cost
`5·√(n_states/M̂)` per attempt — same scaling as a single Grover shot
`(π/4)·√(n_states/M̂)`, i.e. counting and Grover shot are both ~√(N/M).

Formula (FR §10): `p* = ⌈log₂((π²/2)·√(n_states / max(M̂, 1)))⌉`,
clamped to `[2, ⌈log₂ n_states⌉ + 2]`.
"""
function adaptive_counting_p(n_states::Int, M_estimate::Int;
                              safety_factor::Float64 = π^2 / 2)::Int
    M_eff = max(M_estimate, 1)
    arg = safety_factor * sqrt(n_states / M_eff)
    p_star = ceil(Int, log2(max(arg, 2.0)))
    # Cap to avoid p > log2(n_states) + 2 (no precision gain past that)
    p_max = max(2, ceil(Int, log2(max(n_states, 2))) + 2)
    clamp(p_star, 2, p_max)
end

#==============================================================================#
# Closed-form PE outcome distribution P(b | θ)
#==============================================================================#

"""
    pe_pmf(theta::Float64, p::Int) -> Vector{Float64}

Closed-form PMF for the counting-register outcome b ∈ {0, …, 2^p − 1} after
phase estimation on Grover operator Q with eigenvalues `e^{±2iθ}` from initial
state `|s⟩ = (|s₊⟩ + |s₋⟩)/√2`. Each branch contributes a Dirichlet kernel
(sinc²-like) peaking near `b ≈ 2^p · θ/π` and `b ≈ 2^p · (π − θ)/π`:

    P(b | θ) = (1/2) · [D(b; θ, p) + D(b; π − θ, p)]
    D(b; φ, p) = (sin(2^p · (φ − π b / 2^p)) / sin(φ − π b / 2^p) / 2^p)²

This is identical to the marginal of an honest controlled-Q chain + inverse QFT
+ measurement (Born-rule).

Numerical care: when φ − πb/2^p ≈ 0 (constructive interference at the peak),
we Taylor-expand to `lim D = (sin(2^p ε)/(2^p ε))² · ?` — actually the limit of
the Dirichlet kernel at zero is `lim sin(Nx)/sin(x) → N`, so D → 1. We branch
on the small-denominator case to avoid 0/0.
"""
function pe_pmf(theta::Float64, p::Int)::Vector{Float64}
    p >= 1 || throw(ArgumentError("p must be ≥ 1, got $p"))
    isfinite(theta) || throw(ArgumentError("theta must be finite, got $theta"))

    Np = 1 << p
    Np_f = Float64(Np)
    pmf = Vector{Float64}(undef, Np)

    @inbounds for b in 0:(Np - 1)
        # branch +: phase φ_+ = θ
        # branch −: phase φ_− = π − θ
        # D(b; φ, p) = |sin(Np·(φ - πb/Np)) / (Np · sin(φ - πb/Np))|²
        x_plus  = theta            - π * b / Np_f
        x_minus = (π - theta)      - π * b / Np_f
        d_plus  = _dirichlet_sq(Np_f, x_plus)
        d_minus = _dirichlet_sq(Np_f, x_minus)
        pmf[b + 1] = 0.5 * (d_plus + d_minus)
    end

    # Normalise away tiny floating-point drift (PE is unitary so total probability
    # is exactly 1 mathematically; renormalisation only catches O(eps) drift).
    s = sum(pmf)
    if s > 0 && abs(s - 1.0) > 1e-12
        @inbounds for b in 1:Np
            pmf[b] /= s
        end
    end
    pmf
end

# Squared Dirichlet kernel: |sin(N x) / (N sin(x))|², with safe limit at x → 0
@inline function _dirichlet_sq(N::Float64, x::Float64)::Float64
    # Reduce x to the principal branch (-π, π] to avoid catastrophic cancellation
    # for large b. Period of |sin(N x)/(N sin x)|² is π in x, so reduce mod π.
    y = x - π * round(x / π)
    if abs(y) < 1e-9
        # Limit value: lim_{y→0} sin(N y)/(N sin(y)) = 1
        return 1.0
    end
    s_top = sin(N * y)
    s_bot = sin(y)
    return (s_top / (N * s_bot))^2
end

"""
    reconstruct_theta(b::Int, p::Int) -> Float64

PRR Eq. (29): map counting outcome `b` to a θ estimate in `[0, π/2]`:

    θ̂ = (b π) / 2^p          if b ≤ 2^{p-1}
    θ̂ = π − (b π) / 2^p      otherwise

Combined with `â = sin²(θ̂)` and `M̂ = round(n_states · â)` to recover the
marked count.
"""
function reconstruct_theta(b::Int, p::Int)::Float64
    Np = 1 << p
    0 <= b < Np || throw(ArgumentError("b must be in [0, 2^p), got $b"))
    if b <= (Np >> 1)
        return b * π / Np
    else
        return π - b * π / Np
    end
end

"""
    sample_pe_outcome(theta::Float64, p::Int, rng::AbstractRNG) -> Int

Inverse-CDF sample of `b ~ P(b | θ)` from the closed-form PMF (Eq.
`pe_pmf`). O(2^p) to build the CDF + O(log 2^p) binary search per draw —
production wall ~µs for p ≤ 12.
"""
function sample_pe_outcome(theta::Float64, p::Int, rng::AbstractRNG)::Int
    pmf = pe_pmf(theta, p)
    Np = 1 << p
    # Inline cumsum + clamp to avoid an extra alloc for the CDF; reuse pmf as cdf.
    @inbounds for i in 2:Np
        pmf[i] += pmf[i - 1]
    end
    pmf[Np] = 1.0  # numerical lock
    u = rand(rng)
    idx = searchsortedfirst(pmf, u)
    idx = clamp(idx, 1, Np)
    return idx - 1  # 0-indexed b
end

#==============================================================================#
# High-level attempt — (â, M̂, b, oracle_cost) — production analytic path
#==============================================================================#

"""
    QuantumCountingResult

Outcome of one PE counting call.

# Fields
- `a_hat::Float64`: amplitude estimate ∈ [0, 1]
- `M_hat::Int`: marked-count estimate `round(n_states · a_hat)`
- `b_drawn::Int`: counting register outcome
- `oracle_cost::Int`: total oracle calls used = `2^p - 1`
- `theta_hat::Float64`: arcsin(√a_hat); cached for downstream `k̂*` derivation
"""
struct QuantumCountingResult
    a_hat::Float64
    M_hat::Int
    b_drawn::Int
    oracle_cost::Int
    theta_hat::Float64
end

"""
    quantum_counting_attempt(qc, a_true, rng) -> QuantumCountingResult

Run one PE counting subroutine attempt in `:analytic` mode (closed-form sinc²
sample). Single-attempt success rate ≥ 8/π² ≈ 0.81 (BHMT 2002 Theorem 12).

# Arguments
- `qc::QuantumCountingPE`: configuration (p, n_states)
- `a_true::Float64`: cheating-mode true amplitude. Simulator computes
  `a_true = M_d / |B_d|` by enumerating the ball; PE outcome distribution
  depends only on θ_true, so the simulator passes θ_true directly without ever
  building a state vector.
- `rng::AbstractRNG`

# Returns
- `QuantumCountingResult`. `oracle_cost` is the paper-facing charge —
  simulator wall is microseconds.
"""
function quantum_counting_attempt(
    qc::QuantumCountingPE,
    a_true::Float64,
    rng::AbstractRNG = default_rng(),
)::QuantumCountingResult
    isfinite(a_true) && 0.0 <= a_true <= 1.0 ||
        throw(ArgumentError("a_true must be in [0, 1], got $a_true"))

    theta_true = asin(sqrt(a_true))
    b = sample_pe_outcome(theta_true, qc.p, rng)
    theta_hat = reconstruct_theta(b, qc.p)
    a_hat = sin(theta_hat)^2
    M_hat = clamp(round(Int, qc.n_states * a_hat), 0, qc.n_states)
    QuantumCountingResult(a_hat, M_hat, b, counting_oracle_cost(qc), theta_hat)
end

"""
    bhmt_precision_bound(a, p) -> Float64

BHMT 2002 Theorem 12 single-attempt precision bound (probability ≥ 8/π² ≈ 0.81):

    |â − a| ≤ 2π√(a(1 − a)) / 2^p + π² / 2^{2p}

Used by tests (A1) to verify our PE outcome distribution respects the
published bound.
"""
function bhmt_precision_bound(a::Float64, p::Int)::Float64
    Np = 1 << p
    return 2 * π * sqrt(max(a * (1 - a), 0.0)) / Np + π^2 / Np^2
end

#==============================================================================#
# Honest QPE on dense joint state (test-only, n_qubits + p ≤ 18 in practice)
#==============================================================================#

"""
    pe_pmf_state_vector(prepare!, oracle_marked, n_qubits, p) -> Vector{Float64}

Build the marginal distribution P(b) over the counting register by explicitly
constructing the joint state, applying H^⊗p ⊗ A, the controlled-Q^{2^j} chain,
inverse QFT on the counting register, and tracing out the search register.

This is the "honest" PE path used to KS-validate the closed-form `pe_pmf`. Cost
is exponential in `n_qubits + p`; intended for small-scale tests only.

# Arguments
- `prepare!::Function`: callback `prepare!(state)` writing the search-register
  initial state into a length-`2^n_qubits` `Vector{ComplexF64}`. Must produce
  a normalised state.
- `oracle_marked::AbstractVector{Int}`: 0-indexed marked states in the *full*
  search Hilbert space. Q applies a phase flip on these.
- `n_qubits::Int`: number of search-register qubits.
- `p::Int`: number of counting-register qubits. Total joint-state size is
  `2^(n_qubits + p)` complex doubles.

# Returns
- `pmf::Vector{Float64}` of length `2^p` (counting marginal).
"""
function pe_pmf_state_vector(
    prepare!::Function,
    oracle_marked::AbstractVector{<:Integer},
    n_qubits::Int,
    p::Int,
)::Vector{Float64}
    p >= 1 || throw(ArgumentError("p must be ≥ 1"))
    n_qubits >= 0 || throw(ArgumentError("n_qubits must be ≥ 0"))
    total_q = n_qubits + p
    total_q <= 22 || throw(ArgumentError(
        "n_qubits + p = $total_q exceeds practical limit (22). " *
        "honest PE simulation is exponential — use :analytic for production."))

    Nsearch = 1 << n_qubits
    Np      = 1 << p
    Njoint  = Nsearch * Np

    # Build search-register initial state |ψ⟩
    psi = zeros(ComplexF64, Nsearch)
    prepare!(psi)
    nrm = sum(abs2, psi)
    isapprox(nrm, 1.0; atol = 1e-10) ||
        error("prepare! produced non-normalised state, ⟨ψ|ψ⟩ = $nrm")

    # Joint state layout: index = b * Nsearch + s   (b = counting, s = search)
    # After H^⊗p on counting and identity on search:
    #     |ψ_joint⟩ = (1/√Np) Σ_b |b⟩ ⊗ |ψ⟩
    inv_sqrt_Np = 1 / sqrt(Float64(Np))
    state = Vector{ComplexF64}(undef, Njoint)
    @inbounds for b in 0:(Np - 1)
        base = b * Nsearch
        @simd for s in 1:Nsearch
            state[base + s] = inv_sqrt_Np * psi[s]
        end
    end

    # Marked-states bitmap for fast oracle (avoids Set lookup in the inner loop)
    marked_mask = falses(Nsearch)
    @inbounds for m in oracle_marked
        0 <= m < Nsearch || throw(ArgumentError(
            "marked index $m out of range [0, $Nsearch)"))
        marked_mask[m + 1] = true
    end

    # Apply controlled-Q^{2^j} for j = 0, 1, …, p-1 with control on counting bit j.
    # For each fixed counting eigenstate |b⟩, the chain composes to Q^b on the
    # search slice (controlled-Q^{2^j} acts trivially on bit j=0 → identity, on
    # bit j=1 → Q^{2^j}; sum 2^j over set bits = b). So slice b after the chain
    # is (1/√Np) Q^b |ψ⟩.
    #
    # Build incrementally: slice 0 is already (1/√Np)|ψ⟩; slice b = Q · slice (b-1)
    # for b = 1, …, Np-1. Each Q application is O(Nsearch) — total O(Np · Nsearch).
    @inbounds for b in 1:(Np - 1)
        base_prev = (b - 1) * Nsearch
        base      = b * Nsearch
        # First copy slice (b-1) into slice b, then apply Q in place to slice b.
        @simd for s in 1:Nsearch
            state[base + s] = state[base_prev + s]
        end
        # Oracle phase flip on marked
        for s in 1:Nsearch
            if marked_mask[s]
                state[base + s] = -state[base + s]
            end
        end
        # Reflection about |ψ⟩: slice ← 2⟨ψ|slice⟩ ψ - slice
        inner = zero(ComplexF64)
        @simd for s in 1:Nsearch
            inner += conj(psi[s]) * state[base + s]
        end
        two_inner = 2 * inner
        @simd for s in 1:Nsearch
            state[base + s] = two_inner * psi[s] - state[base + s]
        end
    end

    # Inverse QFT on the counting register.
    # In standard convention, QFT|j⟩ = (1/√N) Σ_k e^{2πi jk/N} |k⟩, so
    #   QFT⁻¹|j⟩ = (1/√N) Σ_k e^{-2πi jk/N} |k⟩.
    # We apply the inverse QFT on the b-index (counting register) only, so we
    # transform amplitudes a_b → â_k = (1/√Np) Σ_b e^{-2πi bk/Np} a_b. Each
    # search-register slot s is transformed independently.
    #
    # Direct DFT (Np² · Nsearch ops) — for p ≤ 10 this is < 1M ops per s; fine.
    out = zeros(ComplexF64, Njoint)
    twopi_over_Np = 2π / Float64(Np)
    @inbounds for s in 1:Nsearch
        for k in 0:(Np - 1)
            acc = zero(ComplexF64)
            for b in 0:(Np - 1)
                phase = -twopi_over_Np * b * k
                acc += cis(phase) * state[b * Nsearch + s]
            end
            out[k * Nsearch + s] = acc * inv_sqrt_Np
        end
    end

    # Marginal P(b) = Σ_s |out[b * Nsearch + s]|²
    pmf = zeros(Float64, Np)
    @inbounds for b in 0:(Np - 1)
        base = b * Nsearch
        acc = 0.0
        @simd for s in 1:Nsearch
            acc += abs2(out[base + s])
        end
        pmf[b + 1] = acc
    end
    pmf
end

"""
    sample_pmf(pmf::Vector{Float64}, rng) -> Int

Inverse-CDF sample from any precomputed PMF over `0:length(pmf)-1`. Used by
both the `:state_vector` honest path (after `pe_pmf_state_vector`) and
generic test infrastructure.
"""
function sample_pmf(pmf::Vector{Float64}, rng::AbstractRNG)::Int
    Np = length(pmf)
    Np >= 1 || throw(ArgumentError("pmf must be non-empty"))
    cdf = cumsum(pmf)
    cdf[end] = 1.0  # numerical lock
    u = rand(rng)
    idx = searchsortedfirst(cdf, u)
    idx = clamp(idx, 1, Np)
    return idx - 1
end
