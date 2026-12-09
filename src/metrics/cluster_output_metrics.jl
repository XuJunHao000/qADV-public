"""
Cluster output metrics for H3 validation.

Metrics defined in Part III §III.3.5:
- PDR@L: Post-hit Discovery Rate = |unique_solutions| / L
- PHD@L: Post-hit Diversity = mean pairwise Hamming distance
- BI@L: Burstiness Index = max_local_rate / avg_rate

These metrics measure the "burst production" phenomenon after first hit.
H3 claims qADV produces clusters of solutions after first hit.
"""

using Combinatorics: combinations

# hamming_distance is defined in perturbation module


"""
    compute_post_hit_discovery_rate(samples, solution_set, first_hit_index; window_L=100) -> Float64

Compute Post-hit Discovery Rate (PDR@L).

PDR@L = |U_L| / L

Definition (Part III §III.3.5):
In window [τ_hit, τ_hit + L], count unique successful samples,
divide by window length.

Interpretation:
- PDR = 0.1 means average 1 new solution every 10 steps
- Higher PDR = faster discovery after first hit

# Arguments
- `samples`: Vector of sampled states
- `solution_set`: Set of successful attack states
- `first_hit_index`: Index of first hit (τ_hit), 1-based
- `window_L`: Window length L (default 100)

# Returns
- PDR@L ∈ [0, 1]
"""
function compute_post_hit_discovery_rate(
    samples::AbstractVector{<:Integer},
    solution_set::Set{<:Integer},
    first_hit_index::Union{Int, Nothing};
    window_L::Integer = 100
)::Float64
    if first_hit_index === nothing || first_hit_index < 1
        return 0.0
    end

    window_end = min(first_hit_index + window_L - 1, length(samples))
    window_samples = samples[first_hit_index:window_end]

    # Unique solutions in window
    unique_solutions = Set(window_samples) ∩ solution_set
    actual_window_length = length(window_samples)

    if actual_window_length == 0
        return 0.0
    end

    return length(unique_solutions) / actual_window_length
end


"""
    compute_post_hit_diversity(samples, solution_set, first_hit_index; window_L=100) -> Float64

Compute Post-hit Diversity (PHD@L).

PHD@L = mean pairwise Hamming distance of U_L

Definition (Part III §III.3.5):
Average Hamming distance between all pairs of unique solutions
found in window [τ_hit, τ_hit + L].

Interpretation:
- Higher PHD = solutions are more spread out in Hamming space
- Low PHD = solutions cluster around single point

# Arguments
- `samples`: Vector of sampled states
- `solution_set`: Set of successful attack states
- `first_hit_index`: Index of first hit (1-based)
- `window_L`: Window length L (default 100)

# Returns
- PHD@L (mean Hamming distance, 0 if < 2 solutions)
"""
function compute_post_hit_diversity(
    samples::AbstractVector{<:Integer},
    solution_set::Set{<:Integer},
    first_hit_index::Union{Int, Nothing};
    window_L::Integer = 100
)::Float64
    if first_hit_index === nothing || first_hit_index < 1
        return 0.0
    end

    window_end = min(first_hit_index + window_L - 1, length(samples))
    window_samples = samples[first_hit_index:window_end]

    # Unique solutions in window
    unique_solutions = collect(Set(window_samples) ∩ solution_set)

    if length(unique_solutions) < 2
        return 0.0
    end

    # Compute mean pairwise Hamming distance
    total_distance = sum(hamming_distance(z1, z2) for (z1, z2) in combinations(unique_solutions, 2))
    n_pairs = binomial(length(unique_solutions), 2)

    return total_distance / n_pairs
end


"""
    compute_burstiness_index(samples, solution_set, first_hit_index; window_L=100, short_window=10) -> Float64

Compute Burstiness Index (BI@L).

BI@L = max(local_rate) / avg_rate

Definition (Part III §III.3.5):
Ratio of peak local discovery rate to average rate.
Measures if discoveries are "bursty" or uniform.

Interpretation:
- BI = 1: discoveries uniformly distributed
- BI > 1: some windows have much higher discovery rate
- Higher BI = stronger burst pattern

# Arguments
- `samples`: Vector of sampled states
- `solution_set`: Set of successful attack states
- `first_hit_index`: Index of first hit (1-based)
- `window_L`: Total window length L (default 100)
- `short_window`: Short window length w for local rate (default 10)

# Returns
- BI@L (1.0 if no valid computation)
"""
function compute_burstiness_index(
    samples::AbstractVector{<:Integer},
    solution_set::Set{<:Integer},
    first_hit_index::Union{Int, Nothing};
    window_L::Integer = 100,
    short_window::Integer = 10
)::Float64
    if first_hit_index === nothing || first_hit_index < 1
        return 1.0
    end

    window_end = min(first_hit_index + window_L - 1, length(samples))
    window_samples = samples[first_hit_index:window_end]
    actual_window_length = length(window_samples)

    if actual_window_length < short_window
        return 1.0
    end

    # Compute u[t]: 1 if step t produces a NEW solution
    seen_solutions = Set{Int}()
    u = Int[]
    sizehint!(u, actual_window_length)

    for s in window_samples
        if s in solution_set && !(s in seen_solutions)
            push!(u, 1)
            push!(seen_solutions, s)
        else
            push!(u, 0)
        end
    end

    # Average rate
    avg_rate = sum(u) / length(u)

    if avg_rate == 0
        return 1.0
    end

    # Sliding window max local rate
    max_local_rate = 0.0
    for i in 1:(length(u) - short_window + 1)
        local_sum = sum(u[i:(i + short_window - 1)])
        local_rate = local_sum / short_window
        max_local_rate = max(max_local_rate, local_rate)
    end

    return max_local_rate / avg_rate
end
