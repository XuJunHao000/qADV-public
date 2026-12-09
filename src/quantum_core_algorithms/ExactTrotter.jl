# ExactTrotter.jl
# Exact Trotter-Suzuki evolution for quantum simulation.
#
# This is a Julia wrapper for the high-performance C implementation.
# The C library provides:
# - OpenMP parallelization for all O(N) operations
# - FWHT+phase fusion (saves one O(N) pass per step)
# - exp_table compression (n+1 elements instead of N)
#
# API:
#   te = ExactTrotterEvolution(n_qubits, Ez; gamma=0.5, dt=0.01)
#   evolve!(state, te; steps=100)  # Total time = steps * dt

using Random: Random, default_rng, MersenneTwister
using StatsBase: sample as statsbase_sample, Weights
using Base.Threads: nthreads

#==============================================================================#
# C Library Loading
#==============================================================================#

const LIBEXACT_TROTTER = joinpath(@__DIR__, "c_exact_trotter", "libexact_trotter.so")

# Verify library exists at module load time
function __init__()
    if !isfile(LIBEXACT_TROTTER)
        @warn "C library not found at $LIBEXACT_TROTTER. Run 'make' in c_exact_trotter/ first."
    end
end

#==============================================================================#
# ExactTrotterEvolution
#==============================================================================#

"""
    ExactTrotterEvolution

Exact Trotter evolution backed by high-performance C implementation.

The Hamiltonian is: H = a_z · diag(Ez) + a_x · H_mix

where a_z and a_x are the diagonal and transverse field coefficients.
How (a_z, a_x) are computed depends on the mode:
- **Direct-field mode** (B_perp/c): a_z = 1, a_x = B_perp
- **Frobenius mode** (gamma): a_z = (1-γ)·α, a_x = γ, where α = ||H_mix||_F / ||H_prob||_F

# Fields
- `ptr::Ptr{Cvoid}`: Handle to C TrotterEvolution struct
- `n_qubits::Int`: Number of qubits
- `N::Int`: Hilbert space dimension (2^n_qubits)

# Example
```julia
n_qubits = 10
Ez = randn(2^n_qubits)

# Direct-field mode (threshold oracle convention)
te = ExactTrotterEvolution(n_qubits, Ez; B_perp=0.45, dt=0.01)

# Frobenius mode (Frobenius normalization)
te = ExactTrotterEvolution(n_qubits, Ez; gamma=0.5, dt=0.01)

state = zeros(ComplexF64, 2^n_qubits)
state[1] = 1.0
evolve!(state, te; steps=100)  # Evolve for 100 * 0.01 = 1.0 time
```
"""
mutable struct ExactTrotterEvolution
    ptr::Ptr{Cvoid}
    n_qubits::Int
    N::Int

    # Constructor with finalizer
    function ExactTrotterEvolution(ptr::Ptr{Cvoid}, n_qubits::Int, N::Int)
        te = new(ptr, n_qubits, N)
        finalizer(te) do x
            if x.ptr != C_NULL
                ccall((:trotter_free, LIBEXACT_TROTTER), Cvoid, (Ptr{Cvoid},), x.ptr)
            end
        end
        te
    end
end

"""
    ExactTrotterEvolution(n_qubits, Ez; B_perp=0.45, dt=0.01, ...)     # Direct-field mode
    ExactTrotterEvolution(n_qubits, Ez; c=2.0, dt=0.01, ...)           # Direct-field mode (c parameter)
    ExactTrotterEvolution(n_qubits, Ez; gamma=0.5, dt=0.01, ...)       # Frobenius mode

Construct ExactTrotterEvolution with pre-computed phase vectors.

# Two Hamiltonian modes (mutually exclusive)

**Direct-field mode** (threshold oracle convention, specify `B_perp` or `c`):
  H = diag(Ez) + B_perp·H_mix
  a_z = 1, a_x = B_perp. No normalization.

**Frobenius mode** (Frobenius normalization, specify `gamma`):
  H = (1-γ)·α·diag(Ez) + γ·H_mix
  α = ||H_mix||_F / ||H_prob||_F (auto-computed from Ez).
  a_z = (1-γ)·α, a_x = γ.

# Arguments
- `n_qubits::Int`: Number of qubits
- `Ez::Vector{Float64}`: Energy vector of length 2^n_qubits
- `B_perp::Float64=NaN`: Transverse field strength (direct-field mode)
- `c::Float64=NaN`: Dimensionless field parameter, B_perp = c/√n (direct-field mode)
- `gamma::Float64=NaN`: Mixing parameter (Frobenius mode). Defaults to 0.5 if no mode specified.
- `dt::Float64=0.01`: Trotter single-step time
- `num_threads::Int=1`: Maximum OpenMP threads (default=1 for cluster safety)
- `alpha::Float64=-1.0`: Explicit α (Frobenius mode only). If < 0, auto-compute.

# Examples
```julia
# Direct-field mode with B_perp
te = ExactTrotterEvolution(n, Ez; B_perp=0.45, dt=0.01)

# Direct-field mode with dimensionless c (B_perp = c/√n)
te = ExactTrotterEvolution(n, Ez; c=2.0, dt=0.01)

# Frobenius mode
te = ExactTrotterEvolution(n, Ez; gamma=0.5, dt=0.01)
```
"""
function ExactTrotterEvolution(
    n_qubits::Int,
    Ez::Vector{Float64};
    gamma::Float64 = NaN,
    dt::Float64 = 0.01,
    num_threads::Int = 1,
    alpha::Float64 = -1.0,
    B_perp::Float64 = NaN,
    c::Float64 = NaN
)
    N = 1 << n_qubits
    length(Ez) == N || throw(DimensionMismatch("Ez length $(length(Ez)) != 2^$n_qubits = $N"))

    mode = _resolve_field_mode(; gamma, B_perp, c, n_qubits)

    # Compute (a_z, a_x) from mode
    if !isnan(mode._B_perp)
        # Direct-field mode: a_z = 1, a_x = B_perp
        a_z = 1.0
        a_x = mode._B_perp
    else
        # Frobenius mode: a_z = (1-gamma)*alpha, a_x = gamma
        if alpha < 0
            norm_prob = sqrt(sum(abs2, Ez))
            norm_mix = sqrt(Float64(n_qubits * N))
            alpha = norm_prob > 1e-9 ? norm_mix / norm_prob : 1.0
        end
        a_z = (1.0 - mode.gamma) * alpha
        a_x = mode.gamma
    end

    ptr = ccall(
        (:trotter_create, LIBEXACT_TROTTER),
        Ptr{Cvoid},
        (Cint, Ptr{Cdouble}, Cdouble, Cdouble, Cdouble, Cint),
        n_qubits, Ez, a_z, a_x, dt, num_threads
    )

    ptr != C_NULL || error("Failed to create TrotterEvolution (out of memory?)")

    ExactTrotterEvolution(ptr, n_qubits, N)
end

"""
    _create_exact_trotter(n_qubits, Ez, a_z, a_x, dt, num_threads) -> ExactTrotterEvolution

Internal: create ExactTrotterEvolution directly from physical coefficients (a_z, a_x).
Used by ThresholdTrotterEvolution to bypass mode selection logic.
"""
function _create_exact_trotter(
    n_qubits::Int, Ez::Vector{Float64}, a_z::Float64, a_x::Float64, dt::Float64, num_threads::Int
)
    N = 1 << n_qubits
    length(Ez) == N || throw(DimensionMismatch("Ez length $(length(Ez)) != 2^$n_qubits = $N"))

    ptr = ccall(
        (:trotter_create, LIBEXACT_TROTTER),
        Ptr{Cvoid},
        (Cint, Ptr{Cdouble}, Cdouble, Cdouble, Cdouble, Cint),
        n_qubits, Ez, a_z, a_x, dt, num_threads
    )
    ptr != C_NULL || error("Failed to create TrotterEvolution (out of memory?)")
    ExactTrotterEvolution(ptr, n_qubits, N)
end

#==============================================================================#
# Accessors
#==============================================================================#

"""Get diagonal coefficient a_z from C backend."""
get_a_z(te::ExactTrotterEvolution)::Float64 = ccall((:trotter_get_a_z, LIBEXACT_TROTTER), Cdouble, (Ptr{Cvoid},), te.ptr)

"""Get transverse field coefficient a_x from C backend."""
get_a_x(te::ExactTrotterEvolution)::Float64 = ccall((:trotter_get_a_x, LIBEXACT_TROTTER), Cdouble, (Ptr{Cvoid},), te.ptr)

"""Get dt time step."""
get_dt(te::ExactTrotterEvolution)::Float64 = ccall((:trotter_get_dt, LIBEXACT_TROTTER), Cdouble, (Ptr{Cvoid},), te.ptr)

"""
    compute_alpha(te::ExactTrotterEvolution) -> Float64

Compute alpha = a_z / (1 - a_x) from the stored coefficients.
This is meaningful in Frobenius mode where a_z = (1-gamma)*alpha and a_x = gamma.
In direct-field mode this returns 1/(1-B_perp), which is just a mathematical identity.
"""
function compute_alpha(te::ExactTrotterEvolution)::Float64
    a_x = get_a_x(te)
    a_z = get_a_z(te)
    abs(1.0 - a_x) > 1e-9 ? a_z / (1.0 - a_x) : a_z
end

# Property-style access
Base.getproperty(te::ExactTrotterEvolution, s::Symbol) =
    s === :a_z ? get_a_z(te) :
    s === :a_x ? get_a_x(te) :
    s === :alpha ? compute_alpha(te) :
    s === :dt ? get_dt(te) :
    s === :phase_z_half ? nothing :  # Internal to C, return nothing
    s === :exp_table ? nothing :     # Internal to C, return nothing
    getfield(te, s)

#==============================================================================#
# Evolution
#==============================================================================#

"""
    evolve!(state::Vector{ComplexF64}, te::ExactTrotterEvolution; steps::Int) -> Vector{ComplexF64}

In-place Trotter evolution for `steps` steps. Total evolution time = `steps * te.dt`.

Uses second-order symmetric Trotter-Suzuki decomposition in ZXZ order:
    U(dt) = exp(-iH_z*dt/2) * exp(-iH_x*dt) * exp(-iH_z*dt/2)

# Arguments
- `state::Vector{ComplexF64}`: State vector to evolve (modified in-place)
- `te::ExactTrotterEvolution`: Evolution parameters with pre-computed phases
- `steps::Int`: Number of Trotter steps

# Returns
- `Vector{ComplexF64}`: The same state vector (for chaining)

# Example
```julia
te = ExactTrotterEvolution(10, randn(1024); gamma=0.5, dt=0.01)

state = zeros(ComplexF64, 1024)
state[1] = 1.0
evolve!(state, te; steps=100)  # Evolve for 1.0 time units

probs = abs2.(state)
```
"""
function evolve!(
    state::Vector{ComplexF64},
    te::ExactTrotterEvolution;
    steps::Int
)::Vector{ComplexF64}
    length(state) == te.N || throw(DimensionMismatch("state length $(length(state)) != $(te.N)"))
    steps > 0 || throw(ArgumentError("steps must be positive, got $steps"))

    ccall(
        (:trotter_evolve, LIBEXACT_TROTTER),
        Cvoid,
        (Ptr{Cvoid}, Ptr{ComplexF64}, Cint),
        te.ptr, state, steps
    )

    state
end

#==============================================================================#
# Sampling
#==============================================================================#

"""
    sample(state::AbstractVector{<:Complex}, n::Int; rng=default_rng()) -> Vector{Int}

Sample n states from quantum state vector (measurement).

# Arguments
- `state`: Complex state vector from evolve!()
- `n`: Number of samples
- `rng`: Random number generator for reproducibility

# Returns
- `Vector{Int}`: Sampled state indices (0-indexed)

# Example
```julia
te = ExactTrotterEvolution(10, Ez; gamma=0.5, dt=0.01)
state = zeros(ComplexF64, 1024)
state[1] = 1.0
evolve!(state, te; steps=100)

samples = sample(state, 1000)  # 1000 measurements

# Reproducible sampling
rng = MersenneTwister(42)
samples = sample(state, 1000; rng=rng)
```
"""
function sample(state::AbstractVector{<:Complex}, n::Int; rng=default_rng())
    probs = abs2.(state)
    statsbase_sample(rng, 0:length(probs)-1, Weights(probs), n)
end


#==============================================================================#
# Direct-field Hamiltonian parameter mapping
#==============================================================================#

"""
    direct_field_coeffs(B_perp::Float64) -> NamedTuple{(:a_z, :a_x)}

Compute Hamiltonian coefficients for direct-field mode.

Direct-field Hamiltonian: H = a_z · diag(Ez) + a_x · H_mix
where a_z = 1, a_x = B_perp.

# Sign convention note
The threshold oracle Hamiltonian is often written H = -P_M - B_perp·H_mix (both terms negative).
The C backend uses H = a_z·diag(Ez) + a_x·H_mix (positive coefficients).
These are physically equivalent: H_mix = Σσ_x^k has a symmetric spectrum (n-2k for
k=0..n), so flipping its sign only permutes eigenvalues. The probability distribution
|⟨z|e^{-iHt}|z₀⟩|² is identical for +B_perp and -B_perp.
"""
function direct_field_coeffs(B_perp::Float64)
    B_perp >= 0.0 || error("B_perp must be non-negative, got $B_perp")
    (; a_z=1.0, a_x=B_perp)
end

"""
    B_perp_from_c(c::Float64, n_qubits::Int) -> Float64

Compute transverse field strength from dimensionless parameter c.

    B_perp = c / √n

The optimal regime for threshold oracle is c = O(1) (e.g., c = 2),
giving B_perp = c/√n which satisfies B_perp < 1 for n ≥ 4.
"""
function B_perp_from_c(c::Float64, n_qubits::Int)::Float64
    c >= 0.0 || error("c must be non-negative, got $c")
    n_qubits >= 1 || error("n_qubits must be >= 1, got $n_qubits")
    c / sqrt(Float64(n_qubits))
end

"""
    _resolve_field_mode(; gamma, B_perp, c, n_qubits) -> NamedTuple{(:gamma, :_B_perp)}

Internal: resolve Hamiltonian mode from mutually exclusive keyword arguments.

Returns (gamma, _B_perp) where:
- Frobenius mode: gamma from user (or default 0.5), _B_perp=NaN
- Direct-field mode: gamma=NaN (unused), _B_perp=B_perp value
"""
function _resolve_field_mode(;
    gamma::Float64 = NaN,
    B_perp::Float64 = NaN,
    c::Float64 = NaN,
    n_qubits::Int = 0
)
    has_gamma = !isnan(gamma)
    has_bperp = !isnan(B_perp)
    has_c = !isnan(c)

    if has_c
        has_bperp && error("Cannot specify both c and B_perp")
        has_gamma && error("Cannot specify both c and gamma")
        B_perp = B_perp_from_c(c, n_qubits)
        has_bperp = true
    end
    if has_bperp
        has_gamma && error("Cannot specify both B_perp and gamma")
        B_perp >= 0.0 || error("B_perp must be non-negative, got $B_perp")
        return (; gamma=NaN, _B_perp=B_perp)
    end
    if !has_gamma
        gamma = 0.5  # backward compatible default
    end
    (; gamma, _B_perp=NaN)
end

#==============================================================================#
# WKB resonance warning for direct-field threshold mode
#==============================================================================#

"""
    _warn_wkb_resonance(n_qubits, B_perp)

Check WKB prefactor resonance condition sin⁴(φ(n/2)) and warn if suppressed.
Called automatically when constructing ThresholdTrotterEvolution with c= or B_perp= mode.

The WKB phase at the chain center is φ(n/2) = (π/4)(n - √n/c - c√n) where c = B_perp·√n.
When sin⁴(φ(n/2)) ≈ 0, the coupling prefactor A is suppressed, making population transfer
anomalously slow for this (n, c) combination. See KNOWLEDGE §6.3 Remark for details.
"""
function _warn_wkb_resonance(n_qubits::Int, B_perp::Float64)
    n_qubits >= 2 || return  # too small for WKB to be relevant
    B_perp > 0 || return

    c = B_perp * sqrt(Float64(n_qubits))
    sn = sqrt(Float64(n_qubits))
    phi_center = (π / 4) * (n_qubits - sn / c - c * sn)
    sin4 = sin(phi_center)^4

    if sin4 < 0.01
        @warn "WKB prefactor resonance: sin⁴φ(n/2) = $(round(sin4, sigdigits=2)) for (n=$n_qubits, c=$(round(c, sigdigits=3))). " *
              "Coupling prefactor severely suppressed — population transfer will be anomalously slow. " *
              "Consider adjusting c to avoid resonance. Use resonance_table() to find safe values."
    elseif sin4 < 0.1
        @warn "WKB prefactor near resonance: sin⁴φ(n/2) = $(round(sin4, sigdigits=2)) for (n=$n_qubits, c=$(round(c, sigdigits=3))). " *
              "Coupling prefactor partially suppressed. Use resonance_diagnostic() to check."
    end
end

#==============================================================================#
# ThresholdTrotterEvolution (CPU binary energy mode)
#==============================================================================#

"""
    compute_threshold_alpha(gap, count_good, n_qubits) -> Float64

Compute alpha for threshold (binary) energy mode.

    α = ||H_mix||_F / ||H_prob_threshold||_F
      = sqrt(n * N) / (|gap| * sqrt(count_good))

Shared formula between CPU and GPU threshold modes.
"""
function compute_threshold_alpha(gap::Float64, count_good::Int, n_qubits::Int)::Float64
    N = 1 << n_qubits
    norm_mix = sqrt(Float64(n_qubits * N))
    norm_prob = abs(gap) * sqrt(Float64(count_good))
    norm_prob > 1e-9 ? norm_mix / norm_prob : 1.0
end

"""
    ThresholdTrotterEvolution

CPU binary energy mode for Trotter evolution. States with E ≤ E0 get
energy `gap` ("good"), others get 0 ("bad"). Wraps `ExactTrotterEvolution`
with thresholded energy vector.

Mirror of `GPUThresholdTrotterEvolution` for CPU-only environments.

# Fields
- `inner::ExactTrotterEvolution`: C-backed evolution with thresholded Ez
- `Ez::Vector{Float64}`: Original (unthresholded) energy vector (shared reference)
- `E0::Float64`: Current threshold energy
- `count_good::Int`: Number of states with E ≤ E0
- `a_z::Float64`: Diagonal Hamiltonian coefficient
- `n_qubits::Int`: Number of qubits
- `a_x::Float64`: Transverse field Hamiltonian coefficient
- `dt::Float64`: Trotter time step
- `gap::Float64`: Energy assigned to good states (default: -1, threshold oracle convention)
- `num_threads::Int`: OpenMP threads for C backend
- `_B_perp::Float64`: NaN = Frobenius mode, otherwise direct-field mode B_perp value
"""
mutable struct ThresholdTrotterEvolution
    inner::ExactTrotterEvolution
    Ez::Vector{Float64}
    E0::Float64
    count_good::Int
    a_z::Float64
    n_qubits::Int
    a_x::Float64
    dt::Float64
    gap::Float64
    num_threads::Int
    _B_perp::Float64  # NaN = Frobenius mode
end

"""
    ThresholdTrotterEvolution(n, Ez; E0, gamma=0.5, dt=0.01, ...)        # Frobenius mode
    ThresholdTrotterEvolution(n, Ez; E0, B_perp=0.45, dt=0.01, ...)     # Direct-field mode
    ThresholdTrotterEvolution(n, Ez; E0, c=2.0, dt=0.01, ...)           # Direct-field mode (c)

Construct CPU threshold Trotter evolution.

# Two modes

**Frobenius mode** (gamma): alpha = ||H_mix||_F / ||H_prob_thresh||_F, gap configurable.

**Direct-field mode** (B_perp or c): a_z = 1, a_x = B_perp, gap = -1 (no normalization).

# Arguments
- `n::Int`: Number of qubits
- `Ez::Vector{Float64}`: Energy vector of length 2^n (shared reference, not copied)
- `E0::Real`: Threshold energy. States with Ez[j] ≤ E0 are "good"
- `gamma::Float64=NaN`: Mixing parameter (Frobenius mode)
- `B_perp::Float64=NaN`: Transverse field strength (direct-field mode)
- `c::Float64=NaN`: Dimensionless field parameter, B_perp = c/√n (direct-field mode)
- `dt::Float64=0.01`: Trotter time step
- `gap::Float64=-1.0`: Energy for good states. Default -1 (threshold oracle convention).
  In Frobenius mode, alpha absorbs the gap scale so the value does not affect physics.
  In direct-field mode, gap=-1 is mandatory (matches H = -P_M - B_perp·H_mix).
- `num_threads::Int=1`: OpenMP threads

# Example
```julia
# Frobenius mode
te = ThresholdTrotterEvolution(10, Ez; E0=median(Ez), gamma=0.5, dt=0.01)

# Direct-field mode
te = ThresholdTrotterEvolution(10, Ez; E0=median(Ez), c=2.0, dt=0.01)

# Update threshold (preserves mode)
te = update_threshold(te, new_E0)
```
"""
function ThresholdTrotterEvolution(
    n_qubits::Int,
    Ez::Vector{Float64};
    E0::Real,
    gamma::Float64 = NaN,
    dt::Float64 = 0.01,
    gap::Float64 = -1.0,
    num_threads::Int = 1,
    B_perp::Float64 = NaN,
    c::Float64 = NaN
)
    N = 1 << n_qubits
    length(Ez) == N || throw(DimensionMismatch("Ez length $(length(Ez)) != 2^$n_qubits = $N"))

    mode = _resolve_field_mode(; gamma, B_perp, c, n_qubits)
    is_direct = !isnan(mode._B_perp)

    if is_direct
        gap = -1.0  # mandatory for direct-field mode
        _warn_wkb_resonance(n_qubits, mode._B_perp)
    end

    E0_f64 = Float64(E0)
    count_good = count(e -> e <= E0_f64, Ez)

    # Compute (a_z, a_x) from mode
    if is_direct
        a_z = 1.0
        a_x = mode._B_perp
    else
        alpha = compute_threshold_alpha(gap, count_good, n_qubits)
        a_z = (1.0 - mode.gamma) * alpha
        a_x = mode.gamma
    end

    # Build thresholded energy vector, let C backend compute phases
    Ez_thresh = [e <= E0_f64 ? gap : 0.0 for e in Ez]
    inner = _create_exact_trotter(n_qubits, Ez_thresh, a_z, a_x, dt, num_threads)

    # Construct with (a_z, a_x) stored directly
    ThresholdTrotterEvolution(inner, Ez, E0_f64, count_good, a_z, n_qubits, a_x, dt, gap, num_threads, mode._B_perp)
end

"""
    update_threshold(te::ThresholdTrotterEvolution, E0_new::Real) -> ThresholdTrotterEvolution

Create new ThresholdTrotterEvolution with updated threshold, sharing the same Ez vector.
Preserves the Hamiltonian mode (Frobenius or direct-field) from the original.
"""
function update_threshold(te::ThresholdTrotterEvolution, E0_new::Real)
    if isnan(te._B_perp)
        # Frobenius mode: a_x was gamma
        ThresholdTrotterEvolution(
            te.n_qubits, te.Ez;
            E0=E0_new, gamma=te.a_x, dt=te.dt, gap=te.gap, num_threads=te.num_threads
        )
    else
        # Direct-field mode
        ThresholdTrotterEvolution(
            te.n_qubits, te.Ez;
            E0=E0_new, B_perp=te._B_perp, dt=te.dt, num_threads=te.num_threads
        )
    end
end

"""
    evolve!(state, te::ThresholdTrotterEvolution; steps) -> Vector{ComplexF64}

Delegate to inner ExactTrotterEvolution.
"""
function evolve!(
    state::Vector{ComplexF64},
    te::ThresholdTrotterEvolution;
    steps::Int
)::Vector{ComplexF64}
    evolve!(state, te.inner; steps=steps)
end

"""Get diagonal coefficient a_z for ThresholdTrotterEvolution."""
get_a_z(te::ThresholdTrotterEvolution)::Float64 = te.a_z

"""Get transverse field coefficient a_x for ThresholdTrotterEvolution."""
get_a_x(te::ThresholdTrotterEvolution)::Float64 = te.a_x

"""Compute alpha = a_z / (1 - a_x) for ThresholdTrotterEvolution."""
compute_alpha(te::ThresholdTrotterEvolution)::Float64 =
    abs(1.0 - te.a_x) > 1e-9 ? te.a_z / (1.0 - te.a_x) : te.a_z

"""Get dt for ThresholdTrotterEvolution."""
get_dt(te::ThresholdTrotterEvolution)::Float64 = te.dt
