# WKBResonanceDiagnostic.jl
# WKB phase and resonance diagnostic for threshold oracle population transfer.
#
# The coupling V(d_H) between initial state z0 and a target at Hamming distance d_H
# contains two WKB phase factors:
#
#   1. sin(φ(d_H)) — oscillatory factor in the coupling coefficient (KNOWLEDGE §4.8 Eq. 3h)
#   2. sin⁴(φ(n/2)) — appears in the WKB prefactor A (KNOWLEDGE §5.1 Eq. A-def)
#
# Both are O(1) for generic n, but can approach zero for specific n values ("resonances").
# When either factor is small, V(d_H) is suppressed and t_PT is anomalously large.
#
# This module computes these phases for given (n, c, d_H) to:
#   - Predict which n values have strong/weak coupling before running experiments
#   - Explain scatter in t_PT vs n data after experiments
#   - Identify resonant n values to avoid or replace
#
# Formulas (KNOWLEDGE §5.1, §6.3):
#   φ(n/2) = (π/4)(n - √n/c - c√n)                                 (Eq. D-phi0)
#   φ(d_H) ≈ π·d_H/2 - π√n/(4c)        for d_H = O(1), c√n ≫ 1   (§6.3 leading order)
#
# API:
#   wkb_phase_center(n, c)           → φ(n/2)
#   wkb_phase_target(n, c, d_H)      → φ(d_H)
#   resonance_diagnostic(n, c, d_H)  → NamedTuple with all diagnostic quantities
#   resonance_table(n_values, c_values, d_H_values) → print formatted table

"""
    wkb_phase_center(n::Integer, c::Real) -> Float64

WKB phase at the center of the large-spin chain (m=0, d=n/2).
Appears as sin⁴(φ(n/2)) in the prefactor A of V(d).

φ(n/2) = (π/4)(n(1 - 1/(c√n)) - c√n) = (π/4)(n - √n/c - c√n)

# Arguments
- `n`: Number of qubits
- `c`: Dimensionless transverse field parameter (B⊥ = c/√n)
"""
function wkb_phase_center(n::Integer, c::Real)::Float64
    sn = sqrt(n)
    return (π / 4) * (n - sn / c - c * sn)
end

"""
    wkb_phase_target(n::Integer, c::Real, d_H::Integer) -> Float64

WKB phase at Hamming distance d_H from the initial state.
Appears as sin(φ(d_H)) in the coupling coefficient V(d_H).

φ(d_H) ≈ π·d_H/2 - π√n/(4c)    (leading order for d_H = O(1), c√n ≫ 1)

For odd d_H:  sin(φ) ≈ ±cos(π√n/(4c))
For even d_H: sin(φ) ≈ ∓sin(π√n/(4c))

# Arguments
- `n`: Number of qubits
- `c`: Dimensionless transverse field parameter
- `d_H`: Hamming distance to target (positive integer)
"""
function wkb_phase_target(n::Integer, c::Real, d_H::Integer)::Float64
    return π * d_H / 2 - π * sqrt(n) / (4c)
end

"""
    nearest_resonance_n(c::Real, n_approx::Integer) -> (n_res::Int, distance::Int)

Find the nearest resonant n value to n_approx.
Resonance at φ(n/2) = kπ, i.e., (n - √n/c - c√n)/4 = k for integer k.
Exact resonance occurs at n = (2ck)² for positive integer k.

Returns the nearest resonant n and the distance |n - n_res|.
"""
function nearest_resonance_n(c::Real, n_approx::Integer)
    # n_res = (2c·k)² for integer k
    # k ≈ √n_approx / (2c)
    k_approx = sqrt(n_approx) / (2c)
    k_lo = max(1, floor(Int, k_approx))
    k_hi = k_lo + 1

    n_lo = round(Int, (2c * k_lo)^2)
    n_hi = round(Int, (2c * k_hi)^2)

    if abs(n_approx - n_lo) <= abs(n_approx - n_hi)
        return (n_res=n_lo, distance=abs(n_approx - n_lo))
    else
        return (n_res=n_hi, distance=abs(n_approx - n_hi))
    end
end

"""
    resonance_diagnostic(n::Integer, c::Real, d_H::Integer) -> NamedTuple

Complete resonance diagnostic for a single (n, c, d_H) configuration.

# Returns
NamedTuple with:
- `n`, `c`, `d_H`: Input parameters
- `B_perp`: Transverse field B⊥ = c/√n
- `phi_center`: WKB phase φ(n/2)
- `phi_target`: WKB phase φ(d_H)
- `sin_phi_center`: sin(φ(n/2)) — appears as sin⁴ in prefactor
- `sin_phi_target`: sin(φ(d_H)) — appears directly in V(d_H)
- `sin4_center`: sin⁴(φ(n/2)) — the actual prefactor factor
- `abs_sin_target`: |sin(φ(d_H))| — coupling strength indicator
- `coupling_quality`: min(|sin⁴(φ(n/2))|^{1/4}, |sin(φ(d_H))|) — overall quality 0-1
- `nearest_res`: nearest resonant n value
- `res_distance`: distance to nearest resonance
- `warning`: String, empty if OK, describes issue if problematic
"""
function resonance_diagnostic(n::Integer, c::Real, d_H::Integer)
    phi_c = wkb_phase_center(n, c)
    phi_t = wkb_phase_target(n, c, d_H)

    sin_c = sin(phi_c)
    sin_t = sin(phi_t)
    sin4_c = sin_c^4
    abs_sin_t = abs(sin_t)

    # Overall coupling quality: both factors must be O(1)
    quality = min(abs(sin4_c)^(1/4), abs_sin_t)

    nr = nearest_resonance_n(c, n)

    # Warning logic
    warning = ""
    if abs(sin4_c) < 0.01
        warning *= "sin⁴(φ(n/2)) = $(round(sin4_c, digits=4)) ≈ 0: prefactor suppressed. "
    end
    if abs_sin_t < 0.1
        warning *= "|sin(φ(d_H))| = $(round(abs_sin_t, digits=4)) ≈ 0: coupling suppressed. "
    end
    if nr.distance == 0
        warning *= "EXACT RESONANCE: n = $(n) = (2c·k)². "
    elseif nr.distance <= 2
        warning *= "Near resonance: closest resonant n = $(nr.n_res) (distance $(nr.distance)). "
    end

    return (
        n=n, c=c, d_H=d_H,
        B_perp=c / sqrt(n),
        phi_center=phi_c,
        phi_target=phi_t,
        sin_phi_center=sin_c,
        sin_phi_target=sin_t,
        sin4_center=sin4_c,
        abs_sin_target=abs_sin_t,
        coupling_quality=quality,
        nearest_res=nr.n_res,
        res_distance=nr.distance,
        warning=warning,
    )
end

"""
    resonance_table(n_values, c_values, d_H_values; io=stdout)

Print a formatted diagnostic table for all (n, c, d_H) combinations.
Highlights problematic configurations with warnings.

# Example
```julia
resonance_table([14, 18, 22, 26, 30], [0.5, 1.0, 2.0, 3.0], [1, 2, 3])
```
"""
function resonance_table(
    n_values::AbstractVector{<:Integer},
    c_values::AbstractVector{<:Real},
    d_H_values::AbstractVector{<:Integer};
    io::IO=stdout
)
    println(io, "=" ^ 95)
    println(io, " WKB Resonance Diagnostic Table")
    println(io, " Formula: φ(d_H) ≈ πd_H/2 - π√n/(4c),  φ(n/2) = (π/4)(n - √n/c - c√n)")
    println(io, "=" ^ 95)

    for c in c_values
        println(io, "\n--- c = $c  (B⊥ = $c/√n) ---")
        println(io, "")

        header = rpad("n", 5) * rpad("d_H", 5) *
                 rpad("|sin φ(d)|", 12) * rpad("sin⁴φ(n/2)", 12) *
                 rpad("quality", 9) * rpad("near_res", 10) * "warning"
        println(io, header)
        println(io, "-" ^ 95)

        for n in n_values
            for d_H in d_H_values
                diag = resonance_diagnostic(n, c, d_H)
                line = rpad(string(n), 5) * rpad(string(d_H), 5) *
                       rpad(@sprintf("%.4f", diag.abs_sin_target), 12) *
                       rpad(@sprintf("%.4f", diag.sin4_center), 12) *
                       rpad(@sprintf("%.3f", diag.coupling_quality), 9) *
                       rpad(string(diag.nearest_res) * "(Δ" * string(diag.res_distance) * ")", 10) *
                       diag.warning
                println(io, line)
            end
        end
    end
    println(io, "\n" * "=" ^ 95)
end

using Printf
