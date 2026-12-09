# FWHT.jl
# Fast Walsh-Hadamard Transform and k-local Hamiltonian decomposition.
#
# Core algorithms for quantum simulation:
#   - FWHT: Transforms between Z-basis and X-basis representations
#   - k-local decomposition: Sparse representation of diagonal Hamiltonians
#
# Design follows Linus Torvalds' philosophy:
#   - No defensive programming - fail fast on invalid input
#   - CPU and GPU implementations via multiple dispatch
#   - Eliminate special cases through unified logic
#
# GPU support via Package Extension (Julia 1.9+):
#   When user loads CUDA, the extension ext/qADVCUDAExt.jl is auto-loaded,
#   which adds fwht!(::CuArray) method using two-layer kernel design.

#==============================================================================#
# Fast Walsh-Hadamard Transform
#==============================================================================#

"""
    fwht!(data::AbstractVector{T}) where T -> AbstractVector{T}

In-place Fast Walsh-Hadamard Transform (unnormalized).

# Normalization Warning
This function returns the RAW transform without normalization:
- `FWHT(FWHT(x)) = N * x` (not x!)
- To get Pauli-Z coefficients: `h = fwht(Ez) ./ N`
- To invert normalized coefficients: `Ez = fwht(h)` (no division needed)

See `k_local_decomposition` for correctly normalized coefficient extraction.

# Algorithm
Butterfly operations with O(N log N) complexity, O(1) extra space.
Input length must be a power of 2 - no validation (fail fast on invalid input).

# Example
```julia
data = [1.0, 2.0, 3.0, 4.0]
fwht!(data)  # data is now [10.0, -2.0, -4.0, 0.0]

# Roundtrip requires normalization:
fwht!(data)  # data is now [4*1, 4*2, 4*3, 4*4] = [4, 8, 12, 16]
data ./= 4   # back to [1, 2, 3, 4]
```
"""
function fwht!(data::AbstractVector{T}) where T
    n = length(data)
    n > 0 && ispow2(n) || error("FWHT requires power-of-2 length, got $n")
    h = 1
    while h < n
        @inbounds for i in 1:2h:n
            for j in i:i+h-1
                x, y = data[j], data[j+h]
                data[j], data[j+h] = x + y, x - y
            end
        end
        h *= 2
    end
    data
end

"""
    fwht(data::AbstractVector) -> AbstractVector

Non-mutating Fast Walsh-Hadamard Transform (unnormalized).
Returns a transformed copy, leaving the original unchanged.

See `fwht!` for normalization details.

# Example
```julia
data = [1.0, 2.0, 3.0, 4.0]
result = fwht(data)  # result = [10.0, -2.0, -4.0, 0.0], data unchanged

# To get Pauli-Z coefficients from energy vector:
h = fwht(Ez) ./ length(Ez)
```
"""
fwht(data::AbstractVector) = fwht!(copy(data))

#==============================================================================#
# k-local Decomposition
#==============================================================================#

"""
    k_local_decomposition(Ez::Vector{Float64}, k::Int; threshold=1e-10) -> Dict{Int,Float64}

Decompose energy vector into k-local Pauli-Z coefficients.

# Mathematical Background
Any diagonal Hamiltonian H can be written as: H = Σ_S h_S · Z_S

where Z_S = ⊗_{i∈S} Z_i is the tensor product of Pauli-Z on qubits in set S.

The coefficients are extracted via: **h_S = FWHT(Ez)[S] / N**

This function computes the normalized coefficients and filters to k-local terms
(where |S| ≤ k, i.e., at most k qubits interact).

# Arguments
- `Ez::Vector{Float64}`: Energy vector of length N = 2^n (n qubits)
- `k::Int`: Maximum interaction order (bit count of retained indices)
- `threshold::Float64=1e-10`: Minimum |h_S| to retain

# Returns
- `Dict{Int,Float64}`: Sparse {bitmask S => coefficient h_S}
  - Key: Bitmask where bit i=1 means Z_i participates
  - Value: Normalized coefficient h_S (already divided by N)

# Example
```julia
Ez = randn(16)  # 4 qubits, N = 16
h_dict = k_local_decomposition(Ez, 2)  # Keep 1-body and 2-body terms
# h_dict[0b0101] = -0.5 means: coefficient of Z_0 ⊗ Z_2 is -0.5

# Reconstruction (no division needed, coefficients already normalized):
Ez_reconstructed = reconstruct_from_klocal(h_dict, 16)
```

# Notes
- k=1: Only single-qubit terms (maximum scalability)
- k=2: Pairwise interactions (typical for physical systems)
- k=n: Full representation (no approximation, but 2^n terms)
"""
function k_local_decomposition(
    Ez::Vector{Float64},
    k::Int;
    threshold::Float64 = 1e-10
)::Dict{Int,Float64}
    n = length(Ez)

    # h_S = FWHT(Ez)[S] / N — divide by N to get normalized Pauli-Z coefficients
    coeffs = fwht(Ez) ./ n

    # Filter to k-local terms: keep only S where popcount(S) ≤ k
    result = Dict{Int,Float64}()
    for idx in 0:n-1
        if count_ones(idx) <= k && abs(coeffs[idx+1]) > threshold
            result[idx] = coeffs[idx+1]
        end
    end
    result
end

"""
    reconstruct_from_klocal(h_dict::Dict{Int,Float64}, N::Int) -> Vector{Float64}

Reconstruct energy vector from k-local coefficients (inverse of k_local_decomposition).

# Why no division by N?
The coefficients from `k_local_decomposition` are already normalized (divided by N).
The inverse relationship is:
- Forward:  h = FWHT(Ez) / N
- Inverse:  Ez = FWHT(h)      ← no division needed!

Proof: FWHT(h) = FWHT(FWHT(Ez)/N) = FWHT(FWHT(Ez))/N = N·Ez/N = Ez

# Arguments
- `h_dict::Dict{Int,Float64}`: Normalized coefficients from k_local_decomposition
- `N::Int`: Total number of states (2^n_qubits)

# Returns
- `Vector{Float64}`: Reconstructed energy vector of length N

# Example
```julia
Ez_original = randn(16)
h_dict = k_local_decomposition(Ez_original, 4)  # Full decomposition (k=n)
Ez_reconstructed = reconstruct_from_klocal(h_dict, 16)
@assert Ez_original ≈ Ez_reconstructed  # Exact match when k=n
```
"""
function reconstruct_from_klocal(h_dict::Dict{Int,Float64}, N::Int)::Vector{Float64}
    # Build coefficient vector from sparse dict
    coeffs = zeros(Float64, N)
    for (idx, val) in h_dict
        coeffs[idx+1] = val  # Julia 1-indexed
    end
    # FWHT(h) gives Ez directly (no division needed, see docstring for proof)
    fwht!(coeffs)
end

