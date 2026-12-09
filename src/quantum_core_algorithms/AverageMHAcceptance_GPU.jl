# AverageMHAcceptance_GPU.jl
# GPU-accelerated average Metropolis-Hastings acceptance rate computation.
#
# Computes the expected move rate over the quantum proposal distribution:
#   move_rate = Σ_{j≠i} |ψ[j]|² × min(1, exp(-β(E_j - E_i)))
#
# Auto-loaded via Package Extension when: using CUDA; using qADV
# Extends qADV.compute_mh_metrics_gpu with CuVector dispatch.
#
# Key design: Accept state_gpu (complex amplitudes) instead of probs_gpu
# to avoid allocating extra GPU memory. Probability |ψ[j]|² is computed on-the-fly.

#==============================================================================#
# CUDA Kernel: MH Move Rate Sum Reduction
#==============================================================================#

"""
Reduction kernel: compute Σ |ψ[j]|² × min(1, exp(-β(E[j] - E_i))) for j ≠ init_idx

Uses shared memory tree reduction with atomic add for final global accumulation.
No intermediate array allocation - all computation fused into single kernel.

# Algorithm
1. Each thread accumulates multiple elements (grid-stride loop)
2. Tree reduction in shared memory within each block
3. Block results atomically added to global result

# Memory
- Shared memory: blockDim.x × 8 bytes (2KB for 256 threads)
- Global output: 1 × Float64 (8 bytes)
"""
function mh_move_rate_kernel!(result, state, Ez, E_i, beta, init_idx_1based, n_valid)
    # Dynamic shared memory for block reduction
    shared = CuDynamicSharedArray(Float64, blockDim().x)

    tid = threadIdx().x
    bid = blockIdx().x
    stride = blockDim().x * gridDim().x
    idx = (bid - 1) * blockDim().x + tid

    # Each thread accumulates multiple elements via grid-stride loop
    local_sum = 0.0
    j = idx
    while j <= n_valid
        if j != init_idx_1based
            # Compute probability on-the-fly: |ψ[j]|²
            z = state[j]
            prob_j = Float64(real(z))^2 + Float64(imag(z))^2

            # MH acceptance: min(1, exp(-β × ΔE))
            dE = Float64(Ez[j]) - E_i
            accept_prob = dE <= 0.0 ? 1.0 : exp(-beta * dE)

            local_sum += prob_j * accept_prob
        end
        j += stride
    end

    shared[tid] = local_sum
    sync_threads()

    # Tree reduction in shared memory
    s = blockDim().x ÷ 2
    while s > 0
        if tid <= s
            shared[tid] += shared[tid + s]
        end
        sync_threads()
        s ÷= 2
    end

    # Atomic add to global result (only thread 1 of each block)
    if tid == 1
        CUDA.@atomic result[1] += shared[1]
    end
    return nothing
end

#==============================================================================#
# Blocks Configuration
#==============================================================================#

"""
Determine optimal number of CUDA blocks for MH move rate reduction.

Trade-offs:
- More blocks: better GPU occupancy, more atomic contention
- Fewer blocks: less atomic contention, potentially underutilized GPU

For n28+ (2.68e8 templates), 2048 blocks with 256 threads = 524K threads.
Each thread processes ~512 elements, atomic contention is acceptable (<1% overhead).
"""
function mh_optimal_blocks(n_valid::Int)
    if n_valid < 65536        # n < 16: few elements
        return max(1, cld(n_valid, 256))
    elseif n_valid < 10_000_000  # 16 ≤ n < 24: medium scale
        return 1024
    else                          # n ≥ 24: large scale
        return 2048
    end
end

#==============================================================================#
# Main API: Single State
#==============================================================================#

"""
    compute_mh_metrics_gpu(state_gpu, Ez_gpu, init_idx, n_valid, beta; result_buf) -> ProposalMetrics

GPU-accelerated MH metrics computation.

Computes probability |ψ|² on-the-fly to avoid allocating separate probs array.
For n28, this saves 1GB VRAM compared to pre-computing probabilities.

# Arguments
- `state_gpu::CuVector{Complex{T}}`: Quantum state amplitudes on GPU
- `Ez_gpu::CuVector{T}`: Energy values on GPU (must be pre-uploaded)
- `init_idx::Int`: Initial state index (0-indexed, matches MCMC convention)
- `n_valid::Int`: Number of valid templates
- `beta::Float64`: Inverse temperature β = 1/T
- `result_buf::CuVector{Float64}`: Pre-allocated buffer of length 1 (optional, avoids allocation)

# Returns
- `ProposalMetrics`: Contains self_proposal and move_rate

# Memory
- Zero allocation when `result_buf` is provided
- Computes |ψ[j]|² in-kernel, saves 1GB for n28

# Performance
Expected ~5ms per call for n28 (vs ~500ms CPU), ~100x speedup.

# Example
```julia
using CUDA

# Pre-upload Ez (once per depth)
Ez_gpu = CuArray(Float32.(Ez))

# Pre-allocate result buffer (reuse across calls)
result_buf = CUDA.zeros(Float64, 1)

# After evolution - use state directly (no probs allocation!)
metrics = compute_mh_metrics_gpu(state_gpu, Ez_gpu, init_idx, n_valid, beta; result_buf)
```
"""
function qADV.compute_mh_metrics_gpu(
    state_gpu::CuVector{Complex{T}},
    Ez_gpu::CuVector{T},
    init_idx::Int,
    n_valid::Int,
    beta::Float64;
    result_buf::Union{CuVector{Float64}, Nothing} = nothing
)::qADV.ProposalMetrics where T<:AbstractFloat
    # Convert to 1-indexed
    init_idx_1based = init_idx + 1

    # Get self-proposal probability (scalar download)
    z_i = CUDA.@allowscalar state_gpu[init_idx_1based]
    self_proposal = Float64(real(z_i))^2 + Float64(imag(z_i))^2

    # Get initial energy (scalar download)
    E_i = Float64(CUDA.@allowscalar Ez_gpu[init_idx_1based])

    # Use provided buffer or allocate
    result = if result_buf === nothing
        CUDA.zeros(Float64, 1)
    else
        fill!(result_buf, 0.0)
        result_buf
    end

    # Kernel launch configuration
    threads = 256
    blocks = mh_optimal_blocks(n_valid)
    shmem = threads * sizeof(Float64)  # 2KB

    @cuda threads=threads blocks=blocks shmem=shmem mh_move_rate_kernel!(
        result, state_gpu, Ez_gpu, E_i, beta, init_idx_1based, n_valid
    )

    # Download result (single Float64)
    move_rate = CUDA.@allowscalar result[1]

    return qADV.ProposalMetrics(self_proposal, move_rate)
end

#==============================================================================#
# Batch API: Multiple States
#==============================================================================#

"""
    compute_mh_metrics_batch_gpu(states_gpu, Ez_gpu, init_indices, n_valid, beta; result_buf)
        -> Vector{ProposalMetrics}

Batch computation of MH metrics. Processes each column sequentially.

For small batch sizes (batch=4), sequential kernel calls have negligible overhead
compared to reduction time (~40μs vs ~5ms), so batched kernel is not needed.

# Arguments
- `states_gpu::CuMatrix{Complex{T}}`: (N, batch_size) quantum states, each column is one state
- `Ez_gpu::CuVector{T}`: Energy values (shared across batch)
- `init_indices::Vector{Int}`: Initial state indices for each batch element (0-indexed)
- `n_valid::Int`: Number of valid templates
- `beta::Float64`: Inverse temperature
- `result_buf::CuVector{Float64}`: Pre-allocated buffer of length 1 (reused across batch)

# Returns
- `Vector{ProposalMetrics}`: One ProposalMetrics per batch element

# Example
```julia
# Batch evolution result: 4 states in parallel
states_gpu = CUDA.randn(ComplexF32, N, 4)
init_indices = [0, 100, 200, 300]

result_buf = CUDA.zeros(Float64, 1)
metrics_batch = compute_mh_metrics_batch_gpu(states_gpu, Ez_gpu, init_indices, n_valid, beta; result_buf)
```
"""
function qADV.compute_mh_metrics_batch_gpu(
    states_gpu::CuMatrix{Complex{T}},
    Ez_gpu::CuVector{T},
    init_indices::Vector{Int},
    n_valid::Int,
    beta::Float64;
    result_buf::Union{CuVector{Float64}, Nothing} = nothing
)::Vector{qADV.ProposalMetrics} where T<:AbstractFloat
    batch_size = length(init_indices)
    size(states_gpu, 2) == batch_size || error("states columns ($(size(states_gpu, 2))) != init_indices length ($batch_size)")

    # Pre-allocate if not provided
    buf = result_buf === nothing ? CUDA.zeros(Float64, 1) : result_buf

    metrics = Vector{qADV.ProposalMetrics}(undef, batch_size)
    for i in 1:batch_size
        state_col = @view states_gpu[:, i]
        metrics[i] = qADV.compute_mh_metrics_gpu(state_col, Ez_gpu, init_indices[i], n_valid, beta; result_buf=buf)
    end

    return metrics
end
