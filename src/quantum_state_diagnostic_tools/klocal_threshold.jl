# klocal_threshold.jl
# Threshold selection tools for k-local Hamiltonian decomposition.
#
# This module provides utilities to help users choose appropriate threshold
# values for k_local_decomposition. It is NOT part of qcore (core algorithms),
# but an analysis tool that depends on qcore.
#
# Design principle: qcore stays pure and minimal; analysis tools live here.

"""
    find_adaptive_threshold(Ez::Vector{Float64}, k::Int; target_terms=200) -> Float64

Find threshold to retain approximately `target_terms` coefficients in k-local decomposition.

# Motivation

k-local decomposition keeps all terms where popcount(S) ≤ k, but the count grows quickly:

| n_qubits | k=2 max terms | k=3 max terms |
|----------|---------------|---------------|
| 10       | 56            | 176           |
| 20       | 211           | 1,351         |
| 32       | 529           | 5,489         |

For large systems, you may want fewer terms. This function finds a threshold that
keeps approximately the largest `target_terms` coefficients.

# When to use

| Scenario | Recommended |
|----------|-------------|
| Exact simulation, keep all significant terms | Fixed: `threshold=1e-10` |
| Approximate simulation, limit term count | Adaptive: `find_adaptive_threshold(...)` |
| Physical intuition about coefficient scale | Fixed: set manually |

# Arguments
- `Ez::Vector{Float64}`: Energy vector of length 2^n
- `k::Int`: Maximum interaction order (must match the k you'll use in k_local_decomposition)
- `target_terms::Int=200`: Target number of terms to retain

# Returns
- `Float64`: Threshold value for use with `k_local_decomposition(Ez, k; threshold=...)`

# Example
```julia
Ez = randn(2^12)  # 4096 states
threshold = find_adaptive_threshold(Ez, 3; target_terms=100)
h_dict = k_local_decomposition(Ez, 3; threshold=threshold)
# h_dict will have approximately 100 terms
```

# Note
The `k` parameter must match between `find_adaptive_threshold` and `k_local_decomposition`.
The threshold is computed based on the distribution of k-local coefficients only.
"""
function find_adaptive_threshold(
    Ez::Vector{Float64},
    k::Int;
    target_terms::Int = 200
)::Float64
    n = length(Ez)
    coeffs = fwht(Ez) ./ n

    # Collect magnitudes of k-local coefficients
    magnitudes = Float64[]
    for idx in 0:n-1
        if count_ones(idx) <= k
            push!(magnitudes, abs(coeffs[idx+1]))
        end
    end

    if length(magnitudes) <= target_terms
        return 1e-12  # Keep all terms
    end

    # Sort descending, pick threshold at target_terms position
    sort!(magnitudes, rev=true)
    magnitudes[target_terms] * 0.99
end
