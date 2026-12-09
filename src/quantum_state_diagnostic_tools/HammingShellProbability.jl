# HammingShellProbability.jl
# Hamming distance shell probability analysis for quantum states.
#
# Measures probability distribution of a quantum state across Hamming distance
# shells from a reference state z0. Core diagnostic for population transfer
# experiments with threshold oracle Hamiltonians.
#
# API:
#   P_d = hamming_shell_probability(state, z0, d)
#   P   = hamming_shell_probabilities(state, z0)
#   P_t = marked_transfer_probability(state, marked_indices)

using Base.Threads: @threads, nthreads

#==============================================================================#
# Single Shell Probability
#==============================================================================#

"""
    hamming_shell_probability(state::AbstractVector{<:Complex}, z0::Integer, d::Integer) -> Float64

Probability on the Hamming distance d shell from z0:

    P_d = Σ_{z: popcount(z ⊕ z0) = d} |⟨z|ψ⟩|²

Single-pass O(2^n) scan. For multiple d values, use `hamming_shell_probabilities` instead.

# Arguments
- `state`: Quantum state vector, length 2^n (1-indexed Julia array)
- `z0::Integer`: Reference state (0-indexed bitstring integer)
- `d::Integer`: Target Hamming distance (0 ≤ d ≤ n)

# Returns
- `Float64`: Total probability on the shell

# Example
```julia
n = 10; state = zeros(ComplexF64, 2^n); state[1] = 1.0  # |00...0⟩
hamming_shell_probability(state, 0, 0)  # → 1.0
hamming_shell_probability(state, 0, 1)  # → 0.0
```
"""
function hamming_shell_probability(
    state::AbstractVector{<:Complex},
    z0::Integer,
    d::Integer
)::Float64
    N = length(state)
    n = trailing_zeros(N)  # n = log2(N), assumes N is power of 2
    (N == 1 << n) || throw(ArgumentError("state length $N is not a power of 2"))
    (0 <= d <= n) || throw(ArgumentError("d=$d out of range [0, $n]"))
    (0 <= z0 < N) || throw(ArgumentError("z0=$z0 out of range [0, $(N-1)]"))

    prob = 0.0
    @inbounds for z in 0:N-1
        if count_ones(z ⊻ z0) == d
            prob += abs2(state[z + 1])
        end
    end
    return prob
end

#==============================================================================#
# All Shells (Single Pass)
#==============================================================================#

"""
    hamming_shell_probabilities(state::AbstractVector{<:Complex}, z0::Integer) -> Vector{Float64}

Probability distribution across all Hamming distance shells from z0:

    P[d+1] = Σ_{z: popcount(z ⊕ z0) = d} |⟨z|ψ⟩|²    for d = 0, 1, ..., n

Single-pass O(2^n) scan, bins all states by Hamming distance simultaneously.

# Arguments
- `state`: Quantum state vector, length 2^n
- `z0::Integer`: Reference state (0-indexed)

# Returns
- `Vector{Float64}`: Length n+1 vector where P[d+1] = probability at distance d

# Example
```julia
n = 4; state = zeros(ComplexF64, 16); state[1] = 1.0  # |0000⟩
P = hamming_shell_probabilities(state, 0)
# P = [1.0, 0.0, 0.0, 0.0, 0.0]  (all probability at d=0)
```
"""
function hamming_shell_probabilities(
    state::AbstractVector{<:Complex},
    z0::Integer
)::Vector{Float64}
    N = length(state)
    n = trailing_zeros(N)
    (N == 1 << n) || throw(ArgumentError("state length $N is not a power of 2"))
    (0 <= z0 < N) || throw(ArgumentError("z0=$z0 out of range [0, $(N-1)]"))

    probs = zeros(Float64, n + 1)

    if nthreads() > 1 && N >= 1 << 16
        # Threaded: each thread accumulates into local array, then reduce
        nt = nthreads()
        local_probs = [zeros(Float64, n + 1) for _ in 1:nt]

        @threads for z in 0:N-1
            tid = Threads.threadid()
            d = count_ones(z ⊻ z0)
            @inbounds local_probs[tid][d + 1] += abs2(state[z + 1])
        end

        for t in 1:nt
            probs .+= local_probs[t]
        end
    else
        # Single-threaded
        @inbounds for z in 0:N-1
            d = count_ones(z ⊻ z0)
            probs[d + 1] += abs2(state[z + 1])
        end
    end

    return probs
end

#==============================================================================#
# Marked State Transfer Probability
#==============================================================================#

"""
    marked_transfer_probability(state::AbstractVector{<:Complex}, marked_indices::Vector{<:Integer}) -> Float64

Total probability on specified marked states:

    P_transfer = Σ_{j ∈ marked_indices} |⟨z_j|ψ⟩|²

O(M) where M = length(marked_indices). Does NOT include the initial state —
caller is responsible for excluding z0 from marked_indices if desired.

# Arguments
- `state`: Quantum state vector, length 2^n
- `marked_indices`: 0-indexed bitstring integers of target states

# Returns
- `Float64`: Total probability on marked states

# Example
```julia
n = 4; state = zeros(ComplexF64, 16)
state[1] = 1/√2; state[4] = 1/√2  # equal superposition of |0000⟩ and |0011⟩
marked_transfer_probability(state, [3])  # → 0.5  (|0011⟩ = index 3)
```
"""
function marked_transfer_probability(
    state::AbstractVector{<:Complex},
    marked_indices::Vector{<:Integer}
)::Float64
    N = length(state)
    prob = 0.0
    @inbounds for z in marked_indices
        (0 <= z < N) || throw(ArgumentError("marked index $z out of range [0, $(N-1)]"))
        prob += abs2(state[z + 1])
    end
    return prob
end

#==============================================================================#
# Survival Probability (convenience)
#==============================================================================#

"""
    survival_probability(state::AbstractVector{<:Complex}, z0::Integer) -> Float64

Probability of remaining in the initial state:

    P_survive = |⟨z0|ψ⟩|²

O(1) — just reads one element.

# Arguments
- `state`: Quantum state vector, length 2^n
- `z0::Integer`: Initial state (0-indexed)

# Returns
- `Float64`: Survival probability
"""
function survival_probability(
    state::AbstractVector{<:Complex},
    z0::Integer
)::Float64
    N = length(state)
    (0 <= z0 < N) || throw(ArgumentError("z0=$z0 out of range [0, $(N-1)]"))
    return @inbounds abs2(state[z0 + 1])
end
