# AverageMHAcceptance.jl
# CPU implementation of average Metropolis-Hastings acceptance rate computation.
#
# Computes the expected move rate over the quantum proposal distribution:
#   move_rate = Σ_{j≠i} |ψ[j]|² × min(1, exp(-β(E_j - E_i)))
#
# GPU version in AverageMHAcceptance_GPU.jl (auto-loaded via Package Extension).

"""
Metrics from a single starting point evolution for Metropolis-Hastings.

# Fields
- `self_proposal::Float64`: p(i|i) = |ψ[i]|², probability of proposing to stay at current state
- `move_rate::Float64`: probability of actually moving = Σ_{j≠i} |ψ[j]|² × min(1, exp(-β(E_j - E_i)))

# Usage
```julia
# CPU: from quantum state
metrics = compute_metrics_from_state(state, Ez, init_idx, n_valid, beta)

# GPU: from quantum state (see AverageMHAcceptance_GPU.jl)
metrics = compute_mh_metrics_gpu(state_gpu, Ez_gpu, init_idx, n_valid, beta)
```
"""
struct ProposalMetrics
    self_proposal::Float64
    move_rate::Float64
end

"""
    compute_metrics_from_state(state, Ez, init_idx, n_valid, beta) -> ProposalMetrics

Compute MH acceptance metrics from quantum state (CPU version).

# Arguments
- `state::AbstractVector{<:Complex}`: Quantum state ψ (complex amplitudes)
- `Ez::AbstractVector{<:Real}`: Energy values E_j for each state
- `init_idx::Int`: Initial state index (0-indexed, matches MCMC convention)
- `n_valid::Int`: Number of valid templates (first n_valid entries are valid)
- `beta::Float64`: Inverse temperature β = 1/T

# Returns
- `ProposalMetrics`: Contains self_proposal (stay probability) and move_rate (actual move probability)

# Algorithm
move_rate = Σ_{j≠i} |ψ[j]|² × min(1, exp(-β(E_j - E_i)))

For E_j ≤ E_i (downhill): accept_prob = 1
For E_j > E_i (uphill): accept_prob = exp(-β(E_j - E_i))

# Example
```julia
N = 1 << 14
state = randn(ComplexF64, N); state ./= sqrt(sum(abs2, state))
Ez = randn(Float64, N)
n_valid = N ÷ 2
init_idx = 0  # 0-indexed

metrics = compute_metrics_from_state(state, Ez, init_idx, n_valid, 1.0)
println("Move rate: ", metrics.move_rate)
```
"""
function compute_metrics_from_state(
    state::AbstractVector{<:Complex},
    Ez::AbstractVector{<:Real},
    init_idx::Int,
    n_valid::Int,
    beta::Float64
)::ProposalMetrics
    # Convert to 1-indexed for Julia
    init_idx_1based = init_idx + 1

    self_proposal = abs2(state[init_idx_1based])
    E_i = Float64(Ez[init_idx_1based])

    # Compute move_rate = Σ_{j≠i} |ψ[j]|² × min(1, exp(-β(E_j - E_i)))
    move_rate = 0.0
    @inbounds for j in 1:n_valid
        if j != init_idx_1based
            p_j = abs2(state[j])
            dE = Float64(Ez[j]) - E_i
            accept_prob = dE <= 0.0 ? 1.0 : exp(-beta * dE)
            move_rate += p_j * accept_prob
        end
    end

    return ProposalMetrics(self_proposal, move_rate)
end

# Function stub for GPU version (implemented in AverageMHAcceptance_GPU.jl via Package Extension)
function compute_mh_metrics_gpu end
function compute_mh_metrics_batch_gpu end
