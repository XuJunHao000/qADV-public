# double_well.jl
# Double-well test functions for optimization benchmarks
#
# Supports both Float32 and Float64 precision via parametric types.

#==============================================================================#
# Double-well Gaussian Potential
#==============================================================================#

"""
    DoubleWellParams{T<:AbstractFloat}

Parameters for Gaussian double-well potential.

# Type Parameter
- `T`: Float type (Float32 or Float64)

# Fields
- `A1::T`: Amplitude (depth) of first well
- `A2::T`: Amplitude (depth) of second well
- `center1::Vector{T}`: Center of first well
- `center2::Vector{T}`: Center of second well
- `c1::T`: Decay rate of first well
- `c2::T`: Decay rate of second well

# Energy Function
f(x) = -A₁ * exp(-c₁ * ||x - center₁||²) - A₂ * exp(-c₂ * ||x - center₂||²)

# Global Minimum
Located at center of deeper well: min(center1, center2) based on max(A1, A2)

# Example
```julia
# Float64 (default)
params = DoubleWellParams(n_dims=3, A1=1.0, A2=0.8)

# Float32 (GPU-friendly)
params = DoubleWellParams(n_dims=3, A1=1.0f0, A2=0.8f0)
```
"""
struct DoubleWellParams{T<:AbstractFloat}
    A1::T
    A2::T
    center1::Vector{T}
    center2::Vector{T}
    c1::T
    c2::T
end

"""
    DoubleWellParams(;
        n_dims::Int,
        A1 = 1.0,
        A2 = 0.8,
        x1 = -2.0,
        x2 = 2.0,
        y1 = 0.0,
        y2 = 0.0,
        R_char = 1.0,
        E_char = 0.1
    )

Create double-well parameters with convenient interface.
Type is inferred from A1: use 1.0f0 for Float32, 1.0 for Float64.

# Arguments
- `n_dims::Int`: Number of dimensions
- `A1, A2`: Well depths (positive values)
- `x1, x2`: x-coordinates of well centers
- `y1, y2`: y-coordinates of well centers (for n_dims >= 2)
- `R_char`: Characteristic radius (decay distance)
- `E_char`: Characteristic energy at R_char

# Notes
The decay rates c1, c2 are computed from R_char and E_char:
  c = log(A / E_char) / R_char²

This ensures that at distance R_char from center, the well depth
has decayed to E_char (as a fraction of the peak depth A).
"""
function DoubleWellParams(;
    n_dims::Int,
    A1::T = 1.0,
    A2 = 0.8,
    x1 = -2.0,
    x2 = 2.0,
    y1 = 0.0,
    y2 = 0.0,
    R_char = 1.0,
    E_char = 0.1
) where {T<:AbstractFloat}
    # Convert all to same type as A1
    A2_t = T(A2)
    x1_t = T(x1)
    x2_t = T(x2)
    y1_t = T(y1)
    y2_t = T(y2)
    R_char_t = T(R_char)
    E_char_t = T(E_char)

    # Compute decay rates
    c1 = log(abs(A1) / abs(E_char_t)) / (R_char_t^2)
    c2 = log(abs(A2_t) / abs(E_char_t)) / (R_char_t^2)

    # Build centers (first two coordinates from x, y; rest are zeros)
    center1 = zeros(T, n_dims)
    center2 = zeros(T, n_dims)
    center1[1] = x1_t
    center2[1] = x2_t
    if n_dims >= 2
        center1[2] = y1_t
        center2[2] = y2_t
    end

    DoubleWellParams{T}(A1, A2_t, center1, center2, c1, c2)
end

"""
    double_well(x::Vector, params::DoubleWellParams{T}) -> T

Evaluate Gaussian double-well potential at point x.

# Energy Function
f(x) = -A₁ * exp(-c₁ * ||x - center₁||²) - A₂ * exp(-c₂ * ||x - center₂||²)

# Returns
- Energy value (negative, with deeper wells more negative)
"""
function double_well(x::Vector, params::DoubleWellParams{T}) where {T}
    # Squared distance to each center
    dist_sq_1 = zero(T)
    dist_sq_2 = zero(T)
    @inbounds for i in eachindex(x)
        d1 = T(x[i]) - params.center1[i]
        d2 = T(x[i]) - params.center2[i]
        dist_sq_1 += d1 * d1
        dist_sq_2 += d2 * d2
    end

    # Two Gaussian wells
    term1 = -params.A1 * exp(-params.c1 * dist_sq_1)
    term2 = -params.A2 * exp(-params.c2 * dist_sq_2)

    return term1 + term2
end

"""
    double_well_minimum(params::DoubleWellParams{T}) -> (point, energy)

Find the global minimum of double-well potential.

# Returns
- `point::Vector{T}`: Center of deeper well
- `energy::T`: Energy at minimum (= -max(A1, A2))
"""
function double_well_minimum(params::DoubleWellParams{T}) where {T}
    if params.A1 >= params.A2
        return copy(params.center1), -params.A1
    else
        return copy(params.center2), -params.A2
    end
end

"""
    make_double_well(params::DoubleWellParams) -> Function

Create a closure for double-well evaluation (for use with optimizers).

# Example
```julia
params = DoubleWellParams(n_dims=3, A1=1.0, A2=0.8, x1=-2.0, x2=2.0)
f = make_double_well(params)

energy = f([0.0, 0.0, 0.0])  # Energy at origin
```
"""
function make_double_well(params::DoubleWellParams)
    return x -> double_well(x, params)
end

#==============================================================================#
# Double-well with Barrier
#==============================================================================#

"""
    DoubleWellBarrierParams{T<:AbstractFloat}

Parameters for quartic double-well with Gaussian barrier.

# Fields
- `A::T`: Amplitude of quartic term
- `c::T`: Half-distance between well minima
- `H::T`: Height of central barrier
- `sigma::T`: Width of Gaussian barrier

# Energy Function (1D, other dimensions ignored)
f(x) = A * (x² - c²)² + H * exp(-x² / (2σ²))

# Minima
Located at x = ±c with value A * (c² - c²)² = 0 (if H is small)
"""
struct DoubleWellBarrierParams{T<:AbstractFloat}
    A::T
    c::T
    H::T
    sigma::T
end

"""
    DoubleWellBarrierParams(;
        A = 0.1,
        c = 2.0,
        H = 1.0,
        R_effective = 1.0,
        E_char_barrier = 0.01
    )

Create double-well barrier parameters.
Type is inferred from A: use 0.1f0 for Float32, 0.1 for Float64.

# Arguments
- `A`: Amplitude of quartic term
- `c`: Half-distance between wells (wells at ±c)
- `H`: Height of central Gaussian barrier
- `R_effective`: Effective radius for barrier decay
- `E_char_barrier`: Characteristic energy at R_effective

# Notes
σ is computed from R_effective and E_char_barrier:
  σ = R_effective / √(2 * log(H / E_char_barrier))
"""
function DoubleWellBarrierParams(;
    A::T = 0.1,
    c = 2.0,
    H = 1.0,
    R_effective = 1.0,
    E_char_barrier = 0.01
) where {T<:AbstractFloat}
    c_t = T(c)
    H_t = T(H)
    R_effective_t = T(R_effective)
    E_char_barrier_t = T(E_char_barrier)

    # Compute sigma from characteristic parameters
    if H_t > E_char_barrier_t
        sigma = R_effective_t / sqrt(T(2) * log(H_t / E_char_barrier_t))
    else
        sigma = R_effective_t
    end

    DoubleWellBarrierParams{T}(A, c_t, H_t, sigma)
end

"""
    double_well_barrier(x::Vector, params::DoubleWellBarrierParams{T}) -> T

Evaluate quartic double-well with barrier.

Only the first coordinate is used; others are ignored.

# Energy Function
f(x) = A * (x[1]² - c²)² + H * exp(-x[1]² / (2σ²))
"""
function double_well_barrier(x::Vector, params::DoubleWellBarrierParams{T}) where {T}
    x1 = T(x[1])

    # Quartic double-well term
    quartic = params.A * (x1^2 - params.c^2)^2

    # Gaussian barrier
    barrier = params.H * exp(-x1^2 / (T(2) * params.sigma^2))

    return quartic + barrier
end

"""
    double_well_barrier_minima(params::DoubleWellBarrierParams{T}) -> Vector{Vector{T}}

Find the two minima of double-well barrier (at x ≈ ±c).

# Returns
- Vector of two minima points (only first coordinate varies)
"""
function double_well_barrier_minima(params::DoubleWellBarrierParams{T}) where {T}
    return [T[params.c], T[-params.c]]
end

"""
    make_double_well_barrier(params::DoubleWellBarrierParams) -> Function

Create a closure for double-well barrier evaluation.
"""
function make_double_well_barrier(params::DoubleWellBarrierParams)
    return x -> double_well_barrier(x, params)
end
