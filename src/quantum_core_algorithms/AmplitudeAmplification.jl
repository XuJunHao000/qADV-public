# AmplitudeAmplification.jl
# Generalized Grover search from a non-uniform initial state (Brassard et al. 2002).
#
#   Q = -A S₀ A⁻¹ S_χ   =   (2|ψ⟩⟨ψ| - I) S_χ      where |ψ⟩ = A|0⟩
#
# After k applications of Q to |ψ⟩ = A|0⟩, success probability is
#
#   P(k) = sin²((2k+1) θ_a),       θ_a = arcsin(√a),    a = |⟨χ|A|0⟩|².
#
# Here |χ⟩ denotes the projector onto the marked (good) subspace, where marked
# means `Ez[i] <= threshold` (same convention as GroverAnalytic / GroverEvolution).
#
# Two modes:
#   :analytic     — use the 2D subspace closed form; costs O(1) per k; any n.
#   :state_vector — explicit state vector; oracle flip + reflection about |ψ⟩; n ≤ 20.
#                    Supports CPU (Julia loops) and GPU (via CUDA extension).
#
# Typical prepare callbacks:
#   `prepare_uniform!` — reproduces standard Grover (|ψ⟩ = H^⊗n|0⟩).
#   `prepare_hamming_ball!(state, z0, d)` — uniform superposition over
#     {z : d_H(z, z0) ≤ d}. Useful in qADV-style "structured Grover" baselines.
#
# References
#   Brassard, Høyer, Mosca, Tapp, AMS Contemp. Math. 305 (2002); quant-ph/0005055
#   Grover, STOC 1996

using Random: AbstractRNG, default_rng, rand
using LinearAlgebra: dot

#==============================================================================#
# prepare callbacks — build the initial state |ψ⟩ = A|0⟩
#==============================================================================#

"""
    prepare_uniform!(state::AbstractVector{<:Complex}) -> state

Prepare uniform superposition `|s⟩ = (1/√N) Σ|i⟩`. Equivalent to applying
`H^⊗n` to `|0⟩`. In-place: overwrites `state`.
"""
function prepare_uniform!(state::AbstractVector{T}) where {T<:Complex}
    N = length(state)
    amp = T(1 / sqrt(N))
    @inbounds for i in 1:N
        state[i] = amp
    end
    state
end

"""
    prepare_hamming_ball!(state, z0::Int, d::Int, n_qubits::Int) -> state

Prepare uniform superposition over the Hamming ball of radius `d` centered at
`z0` (0-indexed):

    |ψ⟩ = (1/√|B_d|) Σ_{z : d_H(z, z0) ≤ d} |z⟩,     |B_d| = Σ_{k=0}^d C(n, k).

All states within Hamming distance `d` of `z0` get equal amplitude, every other
state is zero. In-place: overwrites `state`.

For n ≤ 20 the enumeration is O(N) brute-force; this is already the scale at
which state-vector methods are useful.
"""
function prepare_hamming_ball!(
    state::AbstractVector{T},
    z0::Int,
    d::Int,
    n_qubits::Int,
) where {T<:Complex}
    N = length(state)
    N == 1 << n_qubits || throw(DimensionMismatch(
        "state length $N != 2^$n_qubits = $(1 << n_qubits)"))
    0 <= z0 < N || throw(ArgumentError("z0=$z0 out of range [0, $N)"))
    0 <= d <= n_qubits || throw(ArgumentError(
        "Hamming radius d=$d must be in [0, $n_qubits]"))

    # First pass: zero everything and count states within distance d
    @inbounds for i in 1:N
        state[i] = zero(T)
    end
    count_ball = 0
    @inbounds for i in 0:N-1
        dist = count_ones(xor(i, z0))
        if dist <= d
            count_ball += 1
        end
    end

    amp = T(1 / sqrt(count_ball))
    @inbounds for i in 0:N-1
        dist = count_ones(xor(i, z0))
        if dist <= d
            state[i + 1] = amp
        end
    end
    state
end

#==============================================================================#
# AmplitudeAmplification struct
#==============================================================================#

"""
    AmplitudeAmplification

Generalized Grover (Brassard et al. 2002) with a user-supplied state-prep operator.

# Fields
- `n_qubits::Int`, `N::Int`
- `Ez::Vector{Float64}`: energy landscape (length N)
- `threshold::Float64`: oracle fires iff `Ez[i+1] <= threshold`
- `marked_indices::Vector{Int}`: 0-indexed marked states (precomputed)
- `r::Int`: `length(marked_indices)`
- `psi::Vector{ComplexF64}`: the prepared state `A|0⟩`, stored for the diffusion step
- `overlap_a::Float64`: `a = |⟨χ|ψ⟩|² = Σ_{i marked} |ψ[i+1]|²`, the initial
  success probability. Drives the analytic formula.
- `theta_a::Float64`: `arcsin(√a)`
- `k_opt::Int`: optimal Grover iteration count ≈ round(π/(4θ_a) - 1/2)
- `mode::Symbol`: `:analytic` | `:state_vector`
- `backend::Symbol`: `:cpu` | `:gpu` (only for `:state_vector`)
- `rng::AbstractRNG`
- `gpu_ctx::Any`: opaque GPU handle (nothing on CPU)
"""
mutable struct AmplitudeAmplification
    n_qubits::Int
    N::Int
    Ez::Vector{Float64}
    threshold::Float64
    marked_indices::Vector{Int}
    r::Int
    psi::Vector{ComplexF64}
    overlap_a::Float64
    theta_a::Float64
    k_opt::Int
    mode::Symbol
    backend::Symbol
    rng::AbstractRNG
    gpu_ctx::Any
    # Sparse-on-ball cache (populated when prepare_hamming_ball! detected). Avoids
    # the O(N) `unmarked_indices` allocation in `_aa_sample_analytic` per call —
    # at n=25, |B_d|=68K vs N=33M ⇒ 500× memory reduction. Empty when |ψ⟩ has
    # full N support.
    support_indices::Vector{Int}              # `i` such that |ψ_i| > 0; empty ⇒ full support
    support_marked::Vector{Int}               # support_indices ∩ marked_indices
    support_unmarked::Vector{Int}             # support_indices ∖ marked_indices
    M_estimate::Int                           # algorithm-believed marked count (= r in standard mode)
    counting_oracle_charge::Int               # oracle calls used by PE counting bootstrap
end

"""
    AmplitudeAmplification(n_qubits, Ez, threshold; prepare!, prepare_args=(),
                            mode=:state_vector, backend=:cpu, rng=default_rng())

Construct AA from an oracle (Ez, threshold) and a state-prep callback.

# Arguments
- `n_qubits::Int`
- `Ez::Vector{Float64}`
- `threshold::Real`
- `prepare!::Function`: callback `prepare!(state, args...)` that writes the
  prepared state `A|0⟩` into `state` (length-N Vector{ComplexF64}).
  Default: `prepare_uniform!` (recovers standard Grover).
- `prepare_args::Tuple`: extra positional args forwarded to `prepare!`.
- `mode::Symbol`: `:analytic` (2D formula, any n) or `:state_vector` (explicit; n ≤ 20).
- `backend::Symbol`: `:cpu` | `:gpu`; only relevant for `mode=:state_vector`.
- `rng::AbstractRNG`
"""
function AmplitudeAmplification(
    n_qubits::Int,
    Ez::Vector{Float64},
    threshold::Real;
    prepare!::Function = prepare_uniform!,
    prepare_args::Tuple = (),
    mode::Symbol = :state_vector,
    backend::Symbol = :cpu,
    rng::AbstractRNG = default_rng(),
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
    marked = Int[i for i in 0:N-1 if Ez[i+1] <= thr]
    r = length(marked)

    # Build |ψ⟩ = A|0⟩ by running the callback on a fresh buffer.
    psi = zeros(ComplexF64, N)
    prepare!(psi, prepare_args...)

    # Normalize sanity check: ⟨ψ|ψ⟩ ≈ 1 (user bugs in prepare! should surface, not be masked)
    nrm2 = sum(abs2, psi)
    isapprox(nrm2, 1.0; atol=1e-10) || error(
        "prepare! produced a non-normalized state: ⟨ψ|ψ⟩ = $nrm2. " *
        "Callback must write a normalized complex vector of length $N.")

    # a = |⟨χ|ψ⟩|² = Σ_{marked} |ψ[i+1]|²
    a = 0.0
    @inbounds for idx in marked
        a += abs2(psi[idx + 1])
    end
    a = clamp(a, 0.0, 1.0)

    theta_a = asin(sqrt(a))
    k_opt = if theta_a > 0
        max(0, round(Int, pi / (4 * theta_a) - 0.5))
    else
        0
    end

    gpu_ctx = nothing
    if mode == :state_vector && backend == :gpu
        try
            gpu_ctx = _aa_init_gpu_context(psi, marked, precision)
        catch e
            e isa MethodError && error(
                "GPU backend requested but CUDA extension not loaded. " *
                "Run `using CUDA` before constructing AmplitudeAmplification with backend=:gpu.")
            rethrow(e)
        end
    end

    # Build sparse-on-ball cache: collect indices with non-zero amplitude.
    # For full-support |ψ⟩ (e.g. uniform prep) this is the entire 0..N-1 list,
    # which is itself O(N) — so we only populate when support is actually sparse
    # (|support| < N). Detection: count non-zero amplitudes in |ψ⟩.
    support_indices, support_marked, support_unmarked = _build_support_cache(psi, marked, N)

    AmplitudeAmplification(
        n_qubits, N, copy(Ez), thr, marked, r,
        psi, a, theta_a, k_opt,
        mode, backend, rng, gpu_ctx,
        support_indices, support_marked, support_unmarked,
        r,                                              # M_estimate = r (standard mode)
        0,                                              # counting_oracle_charge = 0
    )
end

# Walks the prepared state once to build the sparse-support cache. If the state
# has full support (typical for uniform prep), returns empty vectors, signalling
# downstream code to use the dense-N path.
function _build_support_cache(psi::Vector{ComplexF64},
                                marked::Vector{Int},
                                N::Int)
    support = Int[]
    sizehint!(support, min(N, 1024))   # rough lower bound
    @inbounds for i in 0:(N - 1)
        if abs2(psi[i + 1]) > 0
            push!(support, i)
        end
    end
    if length(support) == N
        # Full-support state: don't pay the cache memory.
        return Int[], Int[], Int[]
    end
    marked_set = Set(marked)
    sup_marked   = Int[i for i in support if i in marked_set]
    sup_unmarked = Int[i for i in support if !(i in marked_set)]
    support, sup_marked, sup_unmarked
end

"""
    AmplitudeAmplification_with_counting(n_qubits, Ez, threshold;
                                          prepare!, prepare_args,
                                          mode=:analytic,
                                          backend=:cpu, rng=default_rng()) -> AmplitudeAmplification

Like `AmplitudeAmplification`, but `M_estimate` (= `M̂_d` in HBAA contexts)
comes from a Gao 2022 PE-counting subroutine instead of classical enumeration.
The `k_opt` field is derived from `M̂` (algorithm's belief). The `theta_a`
field is the TRUE θ (drives sampling physics), so `aa_success_probability(aa,
k_opt)` returns the physically realised success rate when applying the
algorithm-chosen `k_opt` Q-iterations.

Charges `bootstrap_p (Gao default) + main_p (adaptive)` PE oracle calls into
`counting_oracle_charge`. Used as a sanity-test target for the
`SequentialHammingBallAA.jl` chain runner.

# Arguments
- All `AmplitudeAmplification` args except: drop `precision` GPU kwarg
  (counting only ever runs in `:analytic` mode here — backend/precision affect
  AA simulation, not the counting bootstrap, which is closed-form).
The counting register `p` is fully determined: bootstrap at Gao default `p_init`
to estimate M̂_boot, then adaptive `p* = adaptive_counting_p(n_states, M̂_boot)`
for the production attempt. Single attempt per stage, success ≥ 81% per BHMT 2002.

# Notes
- The TRUE overlap a is computed exactly the same way as in the standard
  constructor (Σ |ψ_i|² over marked indices). Counting cost is paid in the
  oracle ledger only.
- For Hamming-ball Dicke prep the search subspace is the ball; PE counting
  is parameterised by `n_states = ball_size` (= length(support_indices)),
  not the full 2^n. We compute that internally.
"""
function AmplitudeAmplification_with_counting(
    n_qubits::Int,
    Ez::Vector{Float64},
    threshold::Real;
    prepare!::Function = prepare_uniform!,
    prepare_args::Tuple = (),
    mode::Symbol = :analytic,
    backend::Symbol = :cpu,
    rng::AbstractRNG = default_rng(),
    precision::Type{<:AbstractFloat} = Float64,
)
    aa = AmplitudeAmplification(
        n_qubits, Ez, threshold;
        prepare! = prepare!, prepare_args = prepare_args,
        mode = mode, backend = backend, rng = rng, precision = precision,
    )

    # Decide n_states for PE counting: full N for uniform prep,
    # |support| (= |B_d| for ball prep) when sparse.
    n_states = isempty(aa.support_indices) ? aa.N : length(aa.support_indices)
    M_true_in_support = isempty(aa.support_indices) ? aa.r : length(aa.support_marked)
    a_true_in_support = M_true_in_support / n_states

    # Bootstrap counting at Gao default p_init
    p_init = gao_default_p(n_states)
    qc_init = QuantumCountingPE(p_init, n_states)
    boot = quantum_counting_attempt(qc_init, a_true_in_support, rng)
    M_boot = boot.M_hat
    bootstrap_charge = boot.oracle_cost

    # Adaptive p*
    p_eff = adaptive_counting_p(n_states, M_boot)
    qc = QuantumCountingPE(p_eff, n_states)
    main = quantum_counting_attempt(qc, a_true_in_support, rng)
    M_hat = main.M_hat
    main_charge = main.oracle_cost

    # Algorithm's k_opt from M̂
    M_eff = max(M_hat, 1)
    a_hat = M_eff / n_states
    theta_hat = asin(sqrt(clamp(a_hat, 0.0, 1.0)))
    k_hat = max(0, round(Int, π / (4 * theta_hat) - 0.5))

    aa.M_estimate = M_eff
    aa.k_opt = k_hat
    aa.counting_oracle_charge = bootstrap_charge + main_charge
    aa
end

# GPU init hook — empty; extension defines the unique method.
function _aa_init_gpu_context end

#==============================================================================#
# Analytic formulas
#==============================================================================#

"""
    aa_success_probability(a::Float64, k::Int) -> Float64

`P(k) = sin²((2k+1) · arcsin(√a))`. Exact Brassard 2002 Eq. (8).
"""
function aa_success_probability(a::Float64, k::Int)::Float64
    k >= 0 || throw(ArgumentError("k must be non-negative, got $k"))
    0 <= a <= 1 || throw(ArgumentError("a must be in [0, 1], got $a"))
    theta_a = asin(sqrt(a))
    sin((2k + 1) * theta_a)^2
end

"""
    aa_success_probability(aa::AmplitudeAmplification, k::Int) -> Float64

Convenience: reads `a = aa.overlap_a`.
"""
aa_success_probability(aa::AmplitudeAmplification, k::Int)::Float64 =
    aa_success_probability(aa.overlap_a, k)

"""
    aa_optimal_iterations(a::Float64) -> Int

`k* = round(π/(4·arcsin√a) - 1/2)`.
"""
function aa_optimal_iterations(a::Float64)::Int
    0 < a <= 1 || throw(ArgumentError("a must be in (0, 1], got $a"))
    theta_a = asin(sqrt(a))
    max(0, round(Int, pi / (4 * theta_a) - 0.5))
end

aa_optimal_iterations(aa::AmplitudeAmplification)::Int = aa.k_opt

#==============================================================================#
# State-vector path: single Q step
#==============================================================================#

"""
    aa_iterate!(state, aa; iterations) -> state

Apply `k=iterations` applications of `Q = (2|ψ⟩⟨ψ| - I) · S_χ` to `state`
in place.

`state` must be a length-N `Vector{ComplexF64}` (CPU) or a `CuArray{ComplexF32}`/
`CuArray{ComplexF64}` (GPU; handled by ext).
"""
function aa_iterate!(
    state::Vector{ComplexF64},
    aa::AmplitudeAmplification;
    iterations::Int,
)::Vector{ComplexF64}
    aa.mode == :state_vector || error(
        "aa_iterate! requires mode=:state_vector, got $(aa.mode)")
    aa.backend == :cpu || error(
        "CPU aa_iterate! called on backend=:gpu instance. " *
        "Use a CuArray state and `using CUDA`.")
    length(state) == aa.N || throw(DimensionMismatch(
        "state length $(length(state)) != $(aa.N)"))
    iterations >= 0 || throw(ArgumentError("iterations must be >= 0, got $iterations"))

    # Q = (2|ψ⟩⟨ψ| - I) · S_χ
    # Step 1: S_χ — phase-flip marked states
    # Step 2: diffusion about |ψ⟩: state ← 2·⟨ψ|state⟩·ψ - state
    @inbounds for _ in 1:iterations
        # oracle: state[i+1] *= -1 for marked i
        for idx in aa.marked_indices
            state[idx + 1] = -state[idx + 1]
        end
        # reflection about |ψ⟩
        a = zero(ComplexF64)
        @simd for i in 1:aa.N
            a += conj(aa.psi[i]) * state[i]
        end
        two_a = 2 * a
        @simd for i in 1:aa.N
            state[i] = two_a * aa.psi[i] - state[i]
        end
    end
    state
end

"""
    aa_search(aa; iterations) -> Vector{ComplexF64}

Initialize state to `A|0⟩` and apply `iterations` applications of Q.
Returns the final state vector.
"""
function aa_search(aa::AmplitudeAmplification; iterations::Int)::Vector{ComplexF64}
    aa.mode == :state_vector || error(
        "aa_search requires mode=:state_vector, got $(aa.mode)")
    state = copy(aa.psi)
    iterations > 0 && aa_iterate!(state, aa; iterations=iterations)
    state
end

#==============================================================================#
# Sampling
#==============================================================================#

"""
    aa_sample(aa, k, n_samples; rng=...) -> Vector{Int}

Sample `n_samples` states after k AA iterations. Mode dispatches:
  - :analytic    → direct distribution (equal amplitude on each marked / unmarked set)
  - :state_vector → evolve state, call `sample`

All marked states share one amplitude (c_w); all unmarked states another (c_u).
This is only true when the initial `|ψ⟩` has equal amplitude on each set —
which holds exactly for Grover uniform prep, and approximately for e.g. uniform
Hamming-ball prep when the oracle is symmetric over the ball. For a generic
(|ψ⟩, oracle) pair, `:state_vector` is the honest mode.
"""
function aa_sample(
    aa::AmplitudeAmplification,
    k::Int,
    n_samples::Int;
    rng::AbstractRNG = aa.rng,
)::Vector{Int}
    n_samples > 0 || throw(ArgumentError("n_samples must be > 0"))
    if aa.mode == :analytic
        _aa_sample_analytic(aa, k, n_samples, rng)
    else
        state = aa_search(aa; iterations=k)
        sample(state, n_samples; rng=rng)
    end
end

function _aa_sample_analytic(
    aa::AmplitudeAmplification,
    k::Int,
    n_samples::Int,
    rng::AbstractRNG,
)::Vector{Int}
    # After k applications of Q = (2|ψ⟩⟨ψ|-I)S_χ to |ψ⟩, the state is
    #   |ψ_k⟩ = (cos((2k+1)θ_a)/√(1-a)) |ψ_⊥⟩ + (sin((2k+1)θ_a)/√a) |ψ_good⟩
    # where |ψ_good⟩ = Σ_{i marked} ψ_i |i⟩,  |ψ_⊥⟩ = Σ_{i unmarked} ψ_i |i⟩.
    # Within each block: P(i | marked) = |ψ_i|² / a, P(i | unmarked) = |ψ_i|² / (1-a).
    p_marked = aa_success_probability(aa, k)
    results = Vector{Int}(undef, n_samples)

    # Decide which index/probability lists to use. With sparse |ψ⟩ (e.g.
    # Hamming-ball Dicke), cached `support_*` slices avoid the O(N) per-call
    # scan that the legacy path needed at n=25.
    use_sparse = !isempty(aa.support_indices)

    marked_idx_view::Vector{Int}   = use_sparse ? aa.support_marked   : aa.marked_indices
    if use_sparse
        unmarked_idx_view::Vector{Int} = aa.support_unmarked
    else
        # Materialise unmarked once per call when no sparse cache is available.
        marked_set = Set(aa.marked_indices)
        unmarked_idx_view = Int[i for i in 0:(aa.N - 1) if !(i in marked_set)]
    end

    n_marked   = length(marked_idx_view)
    n_unmarked = length(unmarked_idx_view)

    if n_marked > 0
        marked_probs = Float64[abs2(aa.psi[idx + 1]) for idx in marked_idx_view]
        total_m      = sum(marked_probs)
        marked_cdf   = cumsum(marked_probs) ./ total_m
    else
        marked_cdf = Float64[]
    end
    if n_unmarked > 0
        unmarked_probs = Float64[abs2(aa.psi[idx + 1]) for idx in unmarked_idx_view]
        total_u        = sum(unmarked_probs)
        unmarked_cdf   = cumsum(unmarked_probs) ./ total_u
    else
        unmarked_cdf = Float64[]
    end

    @inbounds for s in 1:n_samples
        # Branch: drawing from "marked" requires both marked support AND p_marked > 0.
        if n_marked == 0 || (n_unmarked > 0 && rand(rng) >= p_marked)
            u = rand(rng)
            idx = searchsortedfirst(unmarked_cdf, u)
            idx = min(idx, n_unmarked)
            results[s] = unmarked_idx_view[idx]
        else
            u = rand(rng)
            idx = searchsortedfirst(marked_cdf, u)
            idx = min(idx, n_marked)
            results[s] = marked_idx_view[idx]
        end
    end
    results
end
