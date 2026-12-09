# GroverEvolution.jl
# Full state-vector Grover search backed by high-performance C implementation.
#
# This is the "honest" Grover simulation — it evolves the full 2^n state vector.
# Use GroverAnalytic for the O(1) analytic shortcut.
#
# API:
#   ge = GroverEvolution(n_qubits, Ez; E0=threshold)
#   state = grover_search(ge; iterations=ge_k_opt)
#   grover_iterate!(state, ge; iterations=1)
#   samples = sample(state, 1000)  # reuse ExactTrotter's sample()

#==============================================================================#
# C Library Loading
#==============================================================================#

const LIBGROVER = joinpath(@__DIR__, "c_grover", "libgrover.so")

function _check_libgrover()
    if !isfile(LIBGROVER)
        @warn "Grover C library not found at $LIBGROVER. Run 'make' in c_grover/ first."
    end
end

#==============================================================================#
# GroverEvolution
#==============================================================================#

"""
    GroverEvolution

Full state-vector Grover search backed by C/OpenMP implementation.

Each Grover iteration applies:
1. Oracle: flip phase of marked states (Ez[i] ≤ E0)
2. Diffusion: reflect about mean amplitude (2|s⟩⟨s| - I)

Cost: O(N) per iteration, where N = 2^n.

# Fields
- `ptr::Ptr{Cvoid}`: Handle to C GroverEvolution struct
- `n_qubits::Int`: Number of qubits
- `N::Int`: Hilbert space dimension (2^n)
- `count_marked::Int`: Number of marked states

# Example
```julia
n = 10; N = 2^n
Ez = randn(N)
ge = GroverEvolution(n, Ez; E0=median(Ez))
state = grover_search(ge; iterations=ge.count_marked > 0 ? round(Int, π/4*sqrt(N/ge.count_marked)) : 0)
probs = abs2.(state)
```
"""
mutable struct GroverEvolution
    ptr::Ptr{Cvoid}
    n_qubits::Int
    N::Int
    count_marked::Int

    function GroverEvolution(ptr::Ptr{Cvoid}, n_qubits::Int, N::Int, count_marked::Int)
        ge = new(ptr, n_qubits, N, count_marked)
        finalizer(ge) do x
            if x.ptr != C_NULL
                ccall((:grover_free, LIBGROVER), Cvoid, (Ptr{Cvoid},), x.ptr)
            end
        end
        ge
    end
end

"""
    GroverEvolution(n_qubits, Ez; E0, num_threads=1)

Construct GroverEvolution from energy vector and threshold.

Marked states are those with Ez[i] ≤ E0 (same convention as ThresholdTrotterEvolution).

# Arguments
- `n_qubits::Int`: Number of qubits
- `Ez::Vector{Float64}`: Energy vector of length 2^n
- `E0::Real`: Threshold energy
- `num_threads::Int=1`: OpenMP threads (default=1 for cluster safety)
"""
function GroverEvolution(
    n_qubits::Int,
    Ez::Vector{Float64};
    E0::Real,
    num_threads::Int = 1
)
    _check_libgrover()
    N = 1 << n_qubits
    length(Ez) == N || throw(DimensionMismatch("Ez length $(length(Ez)) != 2^$n_qubits = $N"))

    ptr = ccall(
        (:grover_create, LIBGROVER),
        Ptr{Cvoid},
        (Cint, Ptr{Cdouble}, Cdouble, Cint),
        n_qubits, Ez, Float64(E0), num_threads
    )

    ptr != C_NULL || error("Failed to create GroverEvolution (out of memory?)")

    count_marked = ccall(
        (:grover_get_count_marked, LIBGROVER),
        Csize_t,
        (Ptr{Cvoid},),
        ptr
    )

    GroverEvolution(ptr, n_qubits, N, Int(count_marked))
end

#==============================================================================#
# Core Operations
#==============================================================================#

"""
    grover_iterate!(state::Vector{ComplexF64}, ge::GroverEvolution; iterations::Int)

Apply Grover iterations in-place.

# Arguments
- `state::Vector{ComplexF64}`: State vector (modified in-place)
- `ge::GroverEvolution`: Grover evolution handle
- `iterations::Int`: Number of Grover iterations

# Returns
- `Vector{ComplexF64}`: The same state vector (for chaining)
"""
function grover_iterate!(
    state::Vector{ComplexF64},
    ge::GroverEvolution;
    iterations::Int
)::Vector{ComplexF64}
    length(state) == ge.N || throw(DimensionMismatch("state length $(length(state)) != $(ge.N)"))
    iterations >= 0 || throw(ArgumentError("iterations must be non-negative, got $iterations"))
    iterations == 0 && return state

    ccall(
        (:grover_iterate, LIBGROVER),
        Cvoid,
        (Ptr{Cvoid}, Ptr{ComplexF64}, Cint),
        ge.ptr, state, iterations
    )

    state
end

"""
    grover_search(ge::GroverEvolution; iterations::Int) -> Vector{ComplexF64}

Run complete Grover search: initialize |s⟩ then apply iterations.

Returns the final state vector. Use `sample(state, n)` to measure.

# Arguments
- `ge::GroverEvolution`: Grover evolution handle
- `iterations::Int`: Number of Grover iterations

# Returns
- `Vector{ComplexF64}`: Final state vector after Grover iterations
"""
function grover_search(ge::GroverEvolution; iterations::Int)::Vector{ComplexF64}
    state = Vector{ComplexF64}(undef, ge.N)

    # Initialize to uniform superposition via C backend
    ccall(
        (:grover_init_uniform, LIBGROVER),
        Cvoid,
        (Ptr{Cvoid}, Ptr{ComplexF64}),
        ge.ptr, state
    )

    iterations > 0 && grover_iterate!(state, ge; iterations=iterations)

    state
end
