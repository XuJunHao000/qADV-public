"""
Core attack metrics for H2/H4 validation.

Metrics defined in Part III §III.3.1:
- ASR (Attack Success Rate): unique solutions found / total solutions
- AF (Advantage Factor): ASR_qADV / ASR_classical
- ER (Efficiency Ratio): N_qADV(Q) / N_classical(Q)

IMPORTANT: ASR counts UNIQUE solutions only. Repeated visits to the same
solution state are not counted. This prevents MH chains from inflating ASR
by staying at a found solution (which MH naturally does because leaving a
low-energy solution is rejected with high probability).

These are the PRIMARY metrics that must be reported in all experiments.
"""

using Statistics: mean


"""
    compute_attack_success_rate(samples, solution_set) -> Float64

Compute Attack Success Rate (ASR) based on unique solution discovery.

ASR = |unique(samples) ∩ solution_set| / |solution_set|

This is the fraction of the solution set that was discovered by the sampler.
Repeated visits to the same solution are NOT counted — only distinct solutions
matter. This prevents MH chains from inflating ASR by staying at a found
solution (MH acceptance rule rejects moves away from low-energy solutions).

# Arguments
- `samples`: Vector of sampled states (may contain duplicates)
- `solution_set`: Set of all valid solution states

# Returns
- ASR ∈ [0, 1], where 1.0 means all solutions in the set were found
"""
function compute_attack_success_rate(
    samples::AbstractVector{<:Integer},
    solution_set::Set{<:Integer}
)::Float64
    if isempty(samples) || isempty(solution_set)
        return 0.0
    end
    n_unique_found = length(Set(samples) ∩ solution_set)
    return n_unique_found / length(solution_set)
end


"""
    compute_advantage_factor(asr_quantum, asr_classical) -> Float64

Compute Advantage Factor (AF).

AF = ASR_qADV / ASR_cl

The ratio of quantum to classical solution discovery rate.
AF > 1 means quantum finds a larger fraction of the solution set.
Since ASR is now based on unique solutions, AF directly compares
how many distinct solutions each method discovers.

# Arguments
- `asr_quantum`: Attack success rate (unique) of quantum method
- `asr_classical`: Attack success rate (unique) of classical method

# Returns
- AF (returns Inf if classical ASR is 0 and quantum ASR > 0)
"""
function compute_advantage_factor(asr_quantum::Real, asr_classical::Real)::Float64
    if asr_classical == 0
        return asr_quantum > 0 ? Inf : 1.0
    end
    return asr_quantum / asr_classical
end


"""
    compute_efficiency_ratio(n_unique_quantum, n_unique_classical) -> Float64

Compute Efficiency Ratio (ER).

ER = N_qADV(Q) / N_cl(Q)

Definition (Part III §III.3.1):
The ratio of unique successful solutions found by quantum vs classical.
ER > 1 means quantum method finds more unique solutions.

# Arguments
- `n_unique_quantum`: Number of unique solutions found by quantum
- `n_unique_classical`: Number of unique solutions found by classical

# Returns
- ER (returns Inf if classical found 0 and quantum found > 0)
"""
function compute_efficiency_ratio(
    n_unique_quantum::Integer,
    n_unique_classical::Integer
)::Float64
    if n_unique_classical == 0
        return n_unique_quantum > 0 ? Inf : 1.0
    end
    return n_unique_quantum / n_unique_classical
end


"""
    compute_unique_solution_count(samples, solution_set) -> Int

Count unique successful solutions found in samples.

N(Q) = |{z ∈ samples : z ∈ solution_set}|

# Arguments
- `samples`: Vector of sampled states
- `solution_set`: Set of successful attack states

# Returns
- Number of unique solutions found
"""
function compute_unique_solution_count(
    samples::AbstractVector{<:Integer},
    solution_set::Set{<:Integer}
)::Int
    return length(Set(samples) ∩ solution_set)
end


"""
    compute_first_hit_time(samples, solution_set) -> Union{Int, Nothing}

Compute Queries-to-First-Hit (Q_hit).

Definition (Part III §III.3.4):
The index of the first sample that is a successful attack.
Returns nothing if no success within samples.

# Arguments
- `samples`: Vector of sampled states
- `solution_set`: Set of successful attack states

# Returns
- Index of first hit (1-based), or nothing if no hit
"""
function compute_first_hit_time(
    samples::AbstractVector{<:Integer},
    solution_set::Set{<:Integer}
)::Union{Int, Nothing}
    for (i, s) in enumerate(samples)
        if s in solution_set
            return i
        end
    end
    return nothing
end


"""
    compute_success_vs_budget_curve(first_hit_times, budget_range) -> Dict{Int, Float64}

Compute Success-vs-Budget curve.

ASR(Q) = fraction of runs with Q_hit ≤ Q

Definition (Part III §III.3.4):
For each budget Q, compute the fraction of runs that succeeded
within that budget.

# Arguments
- `first_hit_times`: Vector of Q_hit values from multiple runs (nothing = failed)
- `budget_range`: Range of budget values to compute ASR for

# Returns
- Dict mapping budget Q -> ASR(Q)
"""
function compute_success_vs_budget_curve(
    first_hit_times::AbstractVector{Union{Int, Nothing}},
    budget_range::AbstractRange{<:Integer}
)::Dict{Int, Float64}
    if isempty(first_hit_times)
        return Dict(q => 0.0 for q in budget_range)
    end

    n_runs = length(first_hit_times)
    result = Dict{Int, Float64}()

    for q in budget_range
        # Count runs where Q_hit ≤ Q (success within budget Q)
        success_count = count(
            hit_time -> hit_time !== nothing && hit_time <= q,
            first_hit_times
        )
        result[q] = success_count / n_runs
    end

    return result
end


"""
    compute_conditional_hit_statistics(first_hit_times) -> Dict{String, Any}

Compute conditional statistics of Q_hit.

Statistics are conditioned on success (Q_hit != nothing).

Definition (Part III §III.3.4):
- mean: average Q_hit among successful runs
- median: median Q_hit among successful runs
- p90: 90th percentile of Q_hit among successful runs

# Arguments
- `first_hit_times`: Vector of Q_hit values from multiple runs (nothing = failed)

# Returns
- Dict with keys: mean, median, p90, n_success, n_total
"""
function compute_conditional_hit_statistics(
    first_hit_times::AbstractVector{Union{Int, Nothing}}
)::Dict{String, Any}
    # Filter to successful runs
    successful_times = filter(t -> t !== nothing, first_hit_times)

    n_success = length(successful_times)
    n_total = length(first_hit_times)

    if n_success == 0
        return Dict{String, Any}(
            "mean" => NaN,
            "median" => NaN,
            "p90" => NaN,
            "n_success" => 0,
            "n_total" => n_total
        )
    end

    arr = Float64.(successful_times)
    sorted_arr = sort(arr)
    p90_idx = ceil(Int, 0.9 * length(sorted_arr))

    return Dict{String, Any}(
        "mean" => mean(arr),
        "median" => length(arr) % 2 == 0 ?
            (sorted_arr[length(arr)÷2] + sorted_arr[length(arr)÷2 + 1]) / 2 :
            sorted_arr[(length(arr) + 1) ÷ 2],
        "p90" => sorted_arr[p90_idx],
        "n_success" => n_success,
        "n_total" => n_total
    )
end
