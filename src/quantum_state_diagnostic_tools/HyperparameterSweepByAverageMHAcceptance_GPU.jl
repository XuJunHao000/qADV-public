# HyperparameterSweepByAverageMHAcceptance_GPU.jl
# GPU-accelerated hyperparameter sweep for MH acceptance rate.
#
# Auto-loaded via Package Extension when: using CUDA; using qADV
# Extends qADV.hyperparameter_sweep_mh_acceptance_gpu
#
# Supports Frobenius (gamma), direct-field (B_perp), and dimensionless (c) modes.

"""
    hyperparameter_sweep_mh_acceptance_gpu(Ez, n_valid, field_range, t_range, start_indices; ...) -> SweepResults

GPU-accelerated version of hyperparameter sweep.

# Arguments
- `Ez::Vector{Float64}`: Energy landscape
- `n_valid::Int`: Number of valid states
- `field_range::AbstractVector{Float64}`: Field strength values to sweep
- `t_range::AbstractVector{Float64}`: t_total values to sweep
- `start_indices::Vector{Int}`: Initial state indices (0-indexed)
- `mode::Symbol=:gamma`: `:gamma`, `:B_perp`, or `:c`
- `dt::Float64=0.1`: Trotter step size
- `beta::Float64=1.0`: Inverse temperature
- `batch_size::Int=4`: Number of states to evolve in parallel
- `verbose::Bool=true`: Print progress

# Example
```julia
using CUDA, qADV

Ez = randn(Float64, 2^20)
# Frobenius mode
results = hyperparameter_sweep_mh_acceptance_gpu(
    Ez, length(Ez), 0.1:0.1:0.9, 1.0:1.0:20.0, rand(0:length(Ez)-1, 20))

# Direct-field mode (c sweep)
results = hyperparameter_sweep_mh_acceptance_gpu(
    Ez, length(Ez), 0.5:0.5:4.0, 1.0:1.0:20.0, rand(0:length(Ez)-1, 20); mode=:c)
```
"""
function qADV.hyperparameter_sweep_mh_acceptance_gpu(
    Ez::Vector{Float64},
    n_valid::Int,
    field_range::AbstractVector{Float64},
    t_range::AbstractVector{Float64},
    start_indices::Vector{Int};
    mode::Symbol = :gamma,
    dt::Float64 = 0.1,
    beta::Float64 = 1.0,
    batch_size::Int = 4,
    verbose::Bool = true
)::qADV.SweepResults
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
    alpha = mode == :gamma ? qADV.compute_alpha_from_valid(Ez, n_valid, n_qubits) : -1.0

    # Pre-upload Ez to GPU (persistent, reused across all iterations)
    Ez_gpu = CuArray(Float32.(Ez))

    # Pre-allocate GPU buffers
    states_gpu = CUDA.zeros(ComplexF32, N, batch_size)
    result_buf = CUDA.zeros(Float64, 1)

    for (fi, field_val) in enumerate(field_range)
        for (ti, t_total) in enumerate(t_range)
            trotter_steps = round(Int, t_total / dt)

            # Create GPU Trotter evolution engine based on mode
            te = if mode == :gamma
                GPUExactTrotterEvolution(n_qubits, Ez_gpu; gamma=field_val, dt=dt, alpha=alpha)
            elseif mode == :B_perp
                GPUExactTrotterEvolution(n_qubits, Ez_gpu; B_perp=field_val, dt=dt)
            else  # :c
                GPUExactTrotterEvolution(n_qubits, Ez_gpu; c=field_val, dt=dt)
            end

            # Average over start points (processed in batches)
            total_effective = 0.0
            total_self = 0.0
            total_jump = 0.0
            total_accept_excl = 0.0

            for batch_start in 1:batch_size:n_starts
                batch_end = min(batch_start + batch_size - 1, n_starts)
                current_batch_size = batch_end - batch_start + 1
                batch_indices = start_indices[batch_start:batch_end]

                fill!(states_gpu, 0)
                for (i, idx) in enumerate(batch_indices)
                    CUDA.@allowscalar states_gpu[idx + 1, i] = 1f0
                end

                states_view = @view states_gpu[:, 1:current_batch_size]
                qADV.evolve!(states_view, te; trotter_steps=trotter_steps)

                for (i, init_idx) in enumerate(batch_indices)
                    state_col = @view states_gpu[:, i]
                    metrics = qADV.compute_mh_metrics_gpu(
                        state_col, Ez_gpu, init_idx, n_valid, beta;
                        result_buf=result_buf
                    )

                    total_effective += metrics.move_rate
                    total_self += metrics.self_proposal
                    jump = 1.0 - metrics.self_proposal
                    total_jump += jump
                    accept_excl = jump > 1e-10 ? metrics.move_rate / jump : 0.0
                    total_accept_excl += accept_excl
                end
            end

            effective_accept[fi, ti] = total_effective / n_starts
            self_proposal[fi, ti] = total_self / n_starts
            jump_prob_mat[fi, ti] = total_jump / n_starts
            accept_rate_excluding_self[fi, ti] = total_accept_excl / n_starts

            if verbose
                idx = (fi - 1) * n_t + ti
                label = mode == :gamma ? "γ" : mode == :B_perp ? "B⊥" : "c"
                @printf("\r  Progress: %d/%d (%s=%.3f, t=%.1f, eff=%.3f, self=%.3f) [GPU]",
                        idx, total, label, field_val, t_total, effective_accept[fi, ti], self_proposal[fi, ti])
            end
        end
    end
    verbose && println()

    CUDA.unsafe_free!(states_gpu)
    CUDA.unsafe_free!(result_buf)
    CUDA.unsafe_free!(Ez_gpu)

    return qADV.SweepResults(
        collect(Float64, field_range),
        collect(Float64, t_range),
        effective_accept,
        self_proposal,
        jump_prob_mat,
        accept_rate_excluding_self
    )
end
