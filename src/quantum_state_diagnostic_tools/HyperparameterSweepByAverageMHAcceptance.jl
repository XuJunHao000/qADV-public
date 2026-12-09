# HyperparameterSweepByAverageMHAcceptance.jl
# Sweep (field_strength, t_total) parameter grid to find optimal MH acceptance rate.
#
# Supports two modes:
#   - Frobenius: sweep gamma_range (for continuous landscapes)
#   - Direct-field: sweep B_perp_range or c_range (for threshold oracle)
#
# For each (field, t) combination:
# 1. From K start points, evolve quantum state
# 2. Compute expected MH acceptance rate analytically from probability distribution
# 3. Average over start points
#
# Supports GPU acceleration with batched evolution.

using Printf

#==============================================================================#
# Types
#==============================================================================#

"""
Results from sweeping (field_strength, t) parameter grid.

# Fields
- `gamma_range`: Field strength values used in sweep.
  In Frobenius mode: gamma values. In direct-field mode: B_perp or c values.
  Name kept as `gamma_range` for backward compatibility with CSV output.
- `t_range`: t_total values used in sweep
- `effective_accept`: (n_field, n_t) matrix of effective acceptance rates (optimization target)
- `self_proposal`: (n_field, n_t) matrix of self-proposal probabilities
- `jump_prob`: (n_field, n_t) matrix of jump probabilities (1 - self_proposal)
- `accept_rate_excluding_self`: (n_field, n_t) matrix of conditional acceptance rates
"""
struct SweepResults
    gamma_range::Vector{Float64}
    t_range::Vector{Float64}
    effective_accept::Matrix{Float64}
    self_proposal::Matrix{Float64}
    jump_prob::Matrix{Float64}
    accept_rate_excluding_self::Matrix{Float64}
end

#==============================================================================#
# Helper Functions
#==============================================================================#

"""
    compute_alpha_from_valid(Ez, n_valid, n_qubits) -> Float64

Compute alpha = ||H_mix||_F / ||H_prob||_F using only valid states.
"""
function compute_alpha_from_valid(Ez::AbstractVector{<:Real}, n_valid::Int, n_qubits::Int)
    N = length(Ez)
    valid_norm = sqrt(sum(i -> Float64(Ez[i])^2, 1:n_valid))
    mix_norm = sqrt(Float64(N * n_qubits))
    return valid_norm > 0 ? mix_norm / valid_norm : 1.0
end

#==============================================================================#
# CPU Implementation
#==============================================================================#

"""
    hyperparameter_sweep_mh_acceptance(Ez, n_valid, field_range, t_range, start_indices; ...) -> SweepResults

Sweep (field_strength, t) grid and compute average MH acceptance metrics.

# Arguments
- `Ez::Vector{Float64}`: Energy landscape
- `n_valid::Int`: Number of valid states (first n_valid entries are valid, rest may be padding)
- `field_range::AbstractVector{Float64}`: Field strength values to sweep.
  Interpretation depends on `mode`:
  - `:gamma` (default): Frobenius mixing parameter γ
  - `:B_perp`: Direct transverse field strength B_perp
  - `:c`: Dimensionless parameter c (B_perp = c/√n)
- `t_range::AbstractVector{Float64}`: t_total values to sweep
- `start_indices::Vector{Int}`: Initial state indices to average over (0-indexed)
- `mode::Symbol=:gamma`: Field parameter mode (`:gamma`, `:B_perp`, or `:c`)
- `dt::Float64=0.1`: Trotter step size
- `beta::Float64=1.0`: Inverse temperature for MH acceptance
- `verbose::Bool=true`: Print progress

# Returns
- `SweepResults`: Contains matrices of metrics for each (field, t) combination

# Example
```julia
# Frobenius mode (gamma sweep)
results = hyperparameter_sweep_mh_acceptance(Ez, n_valid, 0.1:0.1:0.9, t_range, starts)

# Direct-field mode (c sweep, for threshold oracle)
results = hyperparameter_sweep_mh_acceptance(Ez, n_valid, 0.5:0.5:4.0, t_range, starts; mode=:c)
```
"""
function hyperparameter_sweep_mh_acceptance(
    Ez::Vector{Float64},
    n_valid::Int,
    field_range::AbstractVector{Float64},
    t_range::AbstractVector{Float64},
    start_indices::Vector{Int};
    mode::Symbol = :gamma,
    dt::Float64 = 0.1,
    beta::Float64 = 1.0,
    verbose::Bool = true
)::SweepResults
    mode in (:gamma, :B_perp, :c) || error("mode must be :gamma, :B_perp, or :c, got :$mode")

    N = length(Ez)
    n_qubits = round(Int, log2(N))
    n_field = length(field_range)
    n_t = length(t_range)
    n_starts = length(start_indices)

    effective_accept = zeros(Float64, n_field, n_t)
    self_proposal = zeros(Float64, n_field, n_t)
    jump_prob_mat = zeros(Float64, n_field, n_t)
    accept_rate_excluding_self = zeros(Float64, n_field, n_t)

    total = n_field * n_t

    # Compute alpha once for Frobenius mode
    alpha = mode == :gamma ? compute_alpha_from_valid(Ez, n_valid, n_qubits) : -1.0

    # Pre-allocate state buffer
    state = zeros(ComplexF64, N)

    for (fi, field_val) in enumerate(field_range)
        for (ti, t_total) in enumerate(t_range)
            trotter_steps = round(Int, t_total / dt)

            # Create evolution engine based on mode
            te = if mode == :gamma
                ExactTrotterEvolution(n_qubits, Ez; gamma=field_val, dt=dt, alpha=alpha)
            elseif mode == :B_perp
                ExactTrotterEvolution(n_qubits, Ez; B_perp=field_val, dt=dt)
            else  # :c
                ExactTrotterEvolution(n_qubits, Ez; c=field_val, dt=dt)
            end

            # Average over start points
            total_effective = 0.0
            total_self = 0.0
            total_jump = 0.0
            total_accept_excl = 0.0

            for init_idx in start_indices
                fill!(state, 0)
                state[init_idx + 1] = 1.0
                evolve!(state, te; steps=trotter_steps)

                metrics = compute_metrics_from_state(state, Ez, init_idx, n_valid, beta)

                total_effective += metrics.move_rate
                total_self += metrics.self_proposal
                jump = 1.0 - metrics.self_proposal
                total_jump += jump
                accept_excl = jump > 1e-10 ? metrics.move_rate / jump : 0.0
                total_accept_excl += accept_excl
            end

            effective_accept[fi, ti] = total_effective / n_starts
            self_proposal[fi, ti] = total_self / n_starts
            jump_prob_mat[fi, ti] = total_jump / n_starts
            accept_rate_excluding_self[fi, ti] = total_accept_excl / n_starts

            if verbose
                idx = (fi - 1) * n_t + ti
                label = mode == :gamma ? "γ" : mode == :B_perp ? "B⊥" : "c"
                @printf("\r  Progress: %d/%d (%s=%.3f, t=%.1f, eff=%.3f, self=%.3f)",
                        idx, total, label, field_val, t_total, effective_accept[fi, ti], self_proposal[fi, ti])
            end
        end
    end
    verbose && println()

    return SweepResults(
        collect(Float64, field_range),
        collect(Float64, t_range),
        effective_accept,
        self_proposal,
        jump_prob_mat,
        accept_rate_excluding_self
    )
end

#==============================================================================#
# CSV Output
#==============================================================================#

"""
    save_sweep_results_csv(results::SweepResults, output_path::String)

Save sweep results to CSV file for analysis with Python/pandas.

# CSV Format
```
gamma,t_total,effective_accept,self_proposal,jump_prob,accept_rate_excluding_self
0.1,1.0,0.234,0.456,0.544,0.431
...
```
"""
function save_sweep_results_csv(results::SweepResults, output_path::String)
    open(output_path, "w") do io
        # Header
        println(io, "gamma,t_total,effective_accept,self_proposal,jump_prob,accept_rate_excluding_self")

        # Data rows
        for (gi, gamma) in enumerate(results.gamma_range)
            for (ti, t_total) in enumerate(results.t_range)
                @printf(io, "%.4f,%.4f,%.6f,%.6f,%.6f,%.6f\n",
                        gamma, t_total,
                        results.effective_accept[gi, ti],
                        results.self_proposal[gi, ti],
                        results.jump_prob[gi, ti],
                        results.accept_rate_excluding_self[gi, ti])
            end
        end
    end
end

"""
    find_optimal_params(results::SweepResults) -> NamedTuple

Find optimal (gamma, t) that maximizes effective_accept.

# Returns
NamedTuple with: gamma, t_total, effective_accept, self_proposal, jump_prob, accept_rate_excluding_self
"""
function find_optimal_params(results::SweepResults)
    max_val, max_idx = findmax(results.effective_accept)
    gi, ti = Tuple(max_idx)

    return (
        gamma = results.gamma_range[gi],
        t_total = results.t_range[ti],
        effective_accept = max_val,
        self_proposal = results.self_proposal[gi, ti],
        jump_prob = results.jump_prob[gi, ti],
        accept_rate_excluding_self = results.accept_rate_excluding_self[gi, ti]
    )
end

#==============================================================================#
# GPU Implementation (stub - actual implementation in extension)
#==============================================================================#

"""
    hyperparameter_sweep_mh_acceptance_gpu(Ez, n_valid, gamma_range, t_range, start_indices; ...) -> SweepResults

GPU-accelerated version of hyperparameter sweep.

Uses batched evolution and GPU MH metrics computation.
Requires: `using CUDA; using qADV` to load GPU extension.

# Additional Arguments (compared to CPU version)
- `batch_size::Int=4`: Number of states to evolve in parallel

See `hyperparameter_sweep_mh_acceptance` for other arguments.
"""
function hyperparameter_sweep_mh_acceptance_gpu end
