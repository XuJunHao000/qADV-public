# ClassicalBaselineMH.jl
#
# Classical baseline MH (Metropolis-Hastings) metrics for comparison with quantum proposals.
# Computes self_proposal and move_rate for two classical proposal strategies:
#   1. Uniform Random: propose any state with equal probability
#   2. Single-bit Flip (Hamming-1): flip exactly one bit
#
# Usage:
#   baselines = classical_baseline_mh_metrics(Ez, n_valid, start_indices)

using Random
using Statistics
using Printf

#==============================================================================#
# Helper Functions
#==============================================================================#

"""
    mh_accept_prob(E_x, E_y, beta) -> Float64

MH acceptance probability for symmetric proposal.
A(x→y) = min(1, exp(-β(E_y - E_x)))

# Arguments
- `E_x::Float64`: Energy of current state
- `E_y::Float64`: Energy of proposed state
- `beta::Float64`: Inverse temperature

# Returns
Acceptance probability in [0, 1]
"""
function mh_accept_prob(E_x::Float64, E_y::Float64, beta::Float64)
    delta_E = E_y - E_x
    return delta_E <= 0 ? 1.0 : exp(-beta * delta_E)
end

"""
    get_hamming1_neighbors(x, n_qubits) -> Vector{Int}

Get all single-bit-flip neighbors of state x.

# Arguments
- `x::Int`: State index (0-indexed)
- `n_qubits::Int`: Number of qubits

# Returns
Vector of n_qubits neighbor indices (0-indexed)
"""
function get_hamming1_neighbors(x::Int, n_qubits::Int)
    neighbors = Vector{Int}(undef, n_qubits)
    for i in 0:n_qubits-1
        neighbors[i+1] = x ⊻ (1 << i)
    end
    return neighbors
end

#==============================================================================#
# Single-State Metrics
#==============================================================================#

"""
    compute_uniform_random_metrics(x, Ez, n_valid, beta, rng; n_samples=100000) -> NamedTuple

Compute MH metrics for uniform random proposal from one start state.

# Arguments
- `x::Int`: Start state index (0-indexed, must be < n_valid)
- `Ez::AbstractVector{Float64}`: Energy landscape (length >= n_valid)
- `n_valid::Int`: Number of valid states
- `beta::Float64`: Inverse temperature
- `rng::AbstractRNG`: Random number generator
- `n_samples::Int=100000`: Number of samples for move_rate estimation

# Returns
NamedTuple with:
- `self_proposal::Float64`: 1/n_valid (probability of proposing self)
- `move_rate::Float64`: Estimated expected transition probability

# Note
move_rate is estimated by sampling because exact computation requires O(n_valid) summation.
"""
function compute_uniform_random_metrics(
    x::Int,
    Ez::AbstractVector{Float64},
    n_valid::Int,
    beta::Float64,
    rng::AbstractRNG;
    n_samples::Int = 100000
)
    E_x = Ez[x + 1]

    self_proposal = 1.0 / n_valid

    # Sample to estimate move_rate = (1/n_valid) * Σ_{y≠x} A(x→y)
    # = ((n_valid-1)/n_valid) * E_{y≠x}[A(x→y)]
    accept_sum = 0.0
    for _ in 1:n_samples
        y = rand(rng, 0:n_valid-2)
        if y >= x
            y += 1
        end
        E_y = Ez[y + 1]
        accept_sum += mh_accept_prob(E_x, E_y, beta)
    end
    avg_accept = accept_sum / n_samples
    move_rate = avg_accept * (n_valid - 1) / n_valid

    return (self_proposal=self_proposal, move_rate=move_rate)
end

"""
    compute_hamming1_metrics(x, Ez, n_valid, n_qubits, beta) -> NamedTuple

Compute MH metrics for single-bit-flip (Hamming-1) proposal from one start state.

# Arguments
- `x::Int`: Start state index (0-indexed, must be < n_valid)
- `Ez::AbstractVector{Float64}`: Energy landscape (length = 2^n_qubits, may include padding)
- `n_valid::Int`: Number of valid states (invalid states = rejected proposals)
- `n_qubits::Int`: Number of qubits
- `beta::Float64`: Inverse temperature

# Returns
NamedTuple with:
- `self_proposal::Float64`: Always 0 (never proposes self)
- `move_rate::Float64`: (1/n_qubits) * Σ_{valid neighbors} A(x→y)

# Note
Neighbors outside valid range (y >= n_valid) are treated as rejected proposals.
"""
function compute_hamming1_metrics(
    x::Int,
    Ez::AbstractVector{Float64},
    n_valid::Int,
    n_qubits::Int,
    beta::Float64
)
    E_x = Ez[x + 1]

    self_proposal = 0.0

    neighbors = get_hamming1_neighbors(x, n_qubits)
    accept_sum = 0.0

    for y in neighbors
        if y < n_valid
            E_y = Ez[y + 1]
            accept_sum += mh_accept_prob(E_x, E_y, beta)
        end
        # Invalid neighbors (y >= n_valid): treated as rejected proposal
    end

    move_rate = accept_sum / n_qubits

    return (self_proposal=self_proposal, move_rate=move_rate)
end

#==============================================================================#
# High-Level API
#==============================================================================#

"""
    classical_baseline_mh_metrics(Ez, n_valid, start_indices; kwargs...) -> NamedTuple

Compute classical baseline MH metrics averaged over multiple start states.

Two proposal strategies are evaluated:
1. **Uniform Random**: Propose any valid state with probability 1/n_valid
2. **Hamming-1**: Flip exactly one bit (single-bit-flip neighborhood)

# Arguments
- `Ez::AbstractVector{Float64}`: Energy landscape (length = 2^n_qubits, may include padding)
- `n_valid::Int`: Number of valid states (first n_valid entries are valid)
- `start_indices::Vector{Int}`: Initial state indices to average over (0-indexed)
- `beta::Float64=1.0`: Inverse temperature
- `n_samples::Int=100000`: Samples per start for uniform random move_rate estimation
- `seed::Int=12345`: Random seed for reproducibility
- `verbose::Bool=true`: Print progress

# Returns
NamedTuple with:
- `uniform_self_proposal::Float64`: Mean self-proposal probability (= 1/n_valid)
- `uniform_move_rate_mean::Float64`: Mean move rate for uniform random
- `uniform_move_rate_std::Float64`: Std of move rate for uniform random
- `hamming1_self_proposal::Float64`: Mean self-proposal (= 0)
- `hamming1_move_rate_mean::Float64`: Mean move rate for Hamming-1
- `hamming1_move_rate_std::Float64`: Std of move rate for Hamming-1
- `per_start_uniform::Vector{Float64}`: Per-start uniform move rates
- `per_start_hamming1::Vector{Float64}`: Per-start Hamming-1 move rates

# Example
```julia
Ez = randn(Float64, 2^14)
n_valid = 2^14 - 100  # some states are invalid
start_indices = rand(0:n_valid-1, 32)

baselines = classical_baseline_mh_metrics(Ez, n_valid, start_indices)
println("Uniform move rate: ", baselines.uniform_move_rate_mean)
println("Hamming-1 move rate: ", baselines.hamming1_move_rate_mean)
```
"""
function classical_baseline_mh_metrics(
    Ez::AbstractVector{Float64},
    n_valid::Int,
    start_indices::Vector{Int};
    beta::Float64 = 1.0,
    n_samples::Int = 100000,
    seed::Int = 12345,
    verbose::Bool = true
)
    N = length(Ez)
    n_qubits = round(Int, log2(N))
    n_starts = length(start_indices)

    # Validate inputs
    if N != 1 << n_qubits
        error("Ez length must be a power of 2, got $N")
    end
    if n_valid > N
        error("n_valid ($n_valid) > N ($N)")
    end
    if any(x -> x < 0 || x >= n_valid, start_indices)
        error("All start_indices must be in [0, n_valid-1)")
    end

    # Initialize RNG
    rng = MersenneTwister(seed)

    # Storage for per-start metrics
    uniform_move_rates = Vector{Float64}(undef, n_starts)
    hamming1_move_rates = Vector{Float64}(undef, n_starts)

    verbose && println("Computing classical baseline metrics (n_starts=$n_starts)...")

    for (i, x) in enumerate(start_indices)
        verbose && print("\r  Processing start $i/$n_starts...")

        # Uniform random
        u_metrics = compute_uniform_random_metrics(x, Ez, n_valid, beta, rng; n_samples=n_samples)
        uniform_move_rates[i] = u_metrics.move_rate

        # Hamming-1
        h_metrics = compute_hamming1_metrics(x, Ez, n_valid, n_qubits, beta)
        hamming1_move_rates[i] = h_metrics.move_rate
    end

    verbose && println("\r  Done.                              ")

    return (
        uniform_self_proposal = 1.0 / n_valid,
        uniform_move_rate_mean = mean(uniform_move_rates),
        uniform_move_rate_std = std(uniform_move_rates),
        hamming1_self_proposal = 0.0,
        hamming1_move_rate_mean = mean(hamming1_move_rates),
        hamming1_move_rate_std = std(hamming1_move_rates),
        per_start_uniform = uniform_move_rates,
        per_start_hamming1 = hamming1_move_rates,
    )
end

#==============================================================================#
# File I/O
#==============================================================================#

"""
    save_classical_baseline(baselines, output_path; metadata...)

Save classical baseline results to text file.

# Arguments
- `baselines`: NamedTuple from classical_baseline_mh_metrics()
- `output_path::String`: Output file path
- `metadata...`: Additional metadata to include in header (e.g., beta=1.0, n_samples=100000)
"""
function save_classical_baseline(
    baselines::NamedTuple,
    output_path::String;
    metadata...
)
    open(output_path, "w") do io
        println(io, "# Classical baseline MH metrics")
        for (k, v) in pairs(metadata)
            println(io, "# $k = $v")
        end
        println(io, "#")
        println(io, "# Uniform Random Proposal:")
        @printf(io, "uniform_self_proposal = %.6e\n", baselines.uniform_self_proposal)
        @printf(io, "uniform_move_rate_mean = %.6f\n", baselines.uniform_move_rate_mean)
        @printf(io, "uniform_move_rate_std = %.6f\n", baselines.uniform_move_rate_std)
        println(io, "#")
        println(io, "# Single-bit Flip (Hamming-1) Proposal:")
        @printf(io, "hamming1_self_proposal = %.6f\n", baselines.hamming1_self_proposal)
        @printf(io, "hamming1_move_rate_mean = %.6f\n", baselines.hamming1_move_rate_mean)
        @printf(io, "hamming1_move_rate_std = %.6f\n", baselines.hamming1_move_rate_std)
    end
end

"""
    load_classical_baseline(path) -> Dict{String, Float64}

Load classical baseline values from file.

# Returns
Dict with keys: "uniform", "hamming1" (move_rate values)
"""
function load_classical_baseline(path::String)
    baselines = Dict{String, Float64}()
    for line in eachline(path)
        line = strip(line)
        startswith(line, "#") && continue
        isempty(line) && continue

        if startswith(line, "uniform_move_rate_mean")
            val = parse(Float64, split(line, "=")[2])
            baselines["uniform"] = val
        elseif startswith(line, "hamming1_move_rate_mean")
            val = parse(Float64, split(line, "=")[2])
            baselines["hamming1"] = val
        end
    end
    return baselines
end
