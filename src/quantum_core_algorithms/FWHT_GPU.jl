# FWHT_GPU.jl
# GPU-accelerated Fast Walsh-Hadamard Transform using CUDA.jl kernels.
#
# Two-layer design (following cuda_trotter):
#   - Block-level FWHT: levels 0-9, shared memory (fast)
#   - Cross-block FWHT: levels 10+, global memory (necessary for large N)
#
# This file is included by ext/qADVCUDAExt.jl when CUDA is loaded.
# Do not include directly - CUDA symbols must be available.

#==============================================================================#
# Constants
#==============================================================================#

const FWHT_BLOCK_SIZE = 1024
const FWHT_MAX_BLOCK_LEVELS = 10  # log2(BLOCK_SIZE)

#==============================================================================#
# GPU Kernels
#==============================================================================#

"""
Block-level FWHT butterfly kernel (levels 0-9).
Uses shared memory for fast intra-block operations.
"""
function fwht_block_kernel!(data, max_level, N)
    tid = threadIdx().x
    block_offset = (blockIdx().x - 1) * FWHT_BLOCK_SIZE
    global_idx = block_offset + tid

    # Dynamic shared memory
    shared = CuDynamicSharedArray(eltype(data), FWHT_BLOCK_SIZE)

    # Load to shared memory
    if global_idx <= N
        shared[tid] = data[global_idx]
    else
        shared[tid] = zero(eltype(data))
    end
    sync_threads()

    # Butterfly in shared memory
    for level in 0:min(max_level, FWHT_MAX_BLOCK_LEVELS) - 1
        mask = 1 << level
        if (tid - 1) & mask == 0
            partner = tid + mask
            if partner <= FWHT_BLOCK_SIZE
                temp1 = shared[tid]
                temp2 = shared[partner]
                shared[tid] = temp1 + temp2
                shared[partner] = temp1 - temp2
            end
        end
        sync_threads()
    end

    # Write back
    if global_idx <= N
        data[global_idx] = shared[tid]
    end
    return nothing
end

"""
Cross-block FWHT butterfly kernel (single level, levels 10+).
Uses global memory for inter-block operations.
"""
function fwht_cross_block_kernel!(data, level, N)
    idx = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    mask = 1 << level

    if idx <= N && (idx - 1) & mask == 0
        partner = idx + mask
        if partner <= N
            temp1 = data[idx]
            temp2 = data[partner]
            data[idx] = temp1 + temp2
            data[partner] = temp1 - temp2
        end
    end
    return nothing
end

#==============================================================================#
# Fused Kernels for ExactTrotter Optimization
#==============================================================================#

"""
Block-level FWHT with normalization fused into write-back.
Saves one O(N) kernel launch compared to separate fwht! + norm multiplication.
"""
function fwht_block_with_norm_kernel!(data, max_level, N, norm)
    tid = threadIdx().x
    block_offset = (blockIdx().x - 1) * FWHT_BLOCK_SIZE
    global_idx = block_offset + tid

    shared = CuDynamicSharedArray(eltype(data), FWHT_BLOCK_SIZE)

    if global_idx <= N
        shared[tid] = data[global_idx]
    else
        shared[tid] = zero(eltype(data))
    end
    sync_threads()

    for level in 0:min(max_level, FWHT_MAX_BLOCK_LEVELS) - 1
        mask = 1 << level
        if (tid - 1) & mask == 0
            partner = tid + mask
            if partner <= FWHT_BLOCK_SIZE
                temp1 = shared[tid]
                temp2 = shared[partner]
                shared[tid] = temp1 + temp2
                shared[partner] = temp1 - temp2
            end
        end
        sync_threads()
    end

    # Write back with normalization fused
    if global_idx <= N
        data[global_idx] = shared[tid] * norm
    end
    return nothing
end

"""
Cross-block FWHT with normalization fused (for the last level only).
"""
function fwht_cross_block_with_norm_kernel!(data, level, N, norm)
    idx = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    mask = 1 << level

    if idx <= N && (idx - 1) & mask == 0
        partner = idx + mask
        if partner <= N
            temp1 = data[idx]
            temp2 = data[partner]
            data[idx] = (temp1 + temp2) * norm
            data[partner] = (temp1 - temp2) * norm
        end
    end
    return nothing
end

"""
Block-level FWHT with X-phase applied BEFORE transform and normalization after.

X-phase is applied on load (input is in X-basis), then FWHT transforms X→Z basis.
X-phase: eigenvalue = n_qubits - 2 * popcount(idx-1), phase = exp(i * factor_x * eigenvalue)
"""
function fwht_block_with_x_phase_and_norm_kernel!(data, max_level, N, factor_x, n_qubits, norm)
    tid = threadIdx().x
    block_offset = (blockIdx().x - 1) * FWHT_BLOCK_SIZE
    global_idx = block_offset + tid

    shared = CuDynamicSharedArray(eltype(data), FWHT_BLOCK_SIZE)

    # Load with X-phase applied (input is in X-basis)
    if global_idx <= N
        hw = count_ones(UInt32(global_idx - 1))
        eigenvalue = n_qubits - 2 * hw
        phase_angle = factor_x * eigenvalue
        s, c = sincos(phase_angle)
        phase = Complex{typeof(factor_x)}(c, s)
        shared[tid] = data[global_idx] * phase
    else
        shared[tid] = zero(eltype(data))
    end
    sync_threads()

    # Butterfly (FWHT: X→Z basis transform)
    for level in 0:min(max_level, FWHT_MAX_BLOCK_LEVELS) - 1
        mask = 1 << level
        if (tid - 1) & mask == 0
            partner = tid + mask
            if partner <= FWHT_BLOCK_SIZE
                temp1 = shared[tid]
                temp2 = shared[partner]
                shared[tid] = temp1 + temp2
                shared[partner] = temp1 - temp2
            end
        end
        sync_threads()
    end

    # Write back with normalization only
    if global_idx <= N
        data[global_idx] = shared[tid] * norm
    end
    return nothing
end

"""
Block-level FWHT with X-phase applied on load (no norm).
Used as first kernel when cross-block levels are needed.
"""
function fwht_block_with_x_phase_kernel!(data, max_level, N, factor_x, n_qubits)
    tid = threadIdx().x
    block_offset = (blockIdx().x - 1) * FWHT_BLOCK_SIZE
    global_idx = block_offset + tid

    shared = CuDynamicSharedArray(eltype(data), FWHT_BLOCK_SIZE)

    # Load with X-phase applied (input is in X-basis)
    if global_idx <= N
        hw = count_ones(UInt32(global_idx - 1))
        eigenvalue = n_qubits - 2 * hw
        phase_angle = factor_x * eigenvalue
        s, c = sincos(phase_angle)
        phase = Complex{typeof(factor_x)}(c, s)
        shared[tid] = data[global_idx] * phase
    else
        shared[tid] = zero(eltype(data))
    end
    sync_threads()

    # Butterfly
    for level in 0:min(max_level, FWHT_MAX_BLOCK_LEVELS) - 1
        mask = 1 << level
        if (tid - 1) & mask == 0
            partner = tid + mask
            if partner <= FWHT_BLOCK_SIZE
                temp1 = shared[tid]
                temp2 = shared[partner]
                shared[tid] = temp1 + temp2
                shared[partner] = temp1 - temp2
            end
        end
        sync_threads()
    end

    # Write back (no norm - will be applied in last cross-block kernel)
    if global_idx <= N
        data[global_idx] = shared[tid]
    end
    return nothing
end

#==============================================================================#
# Extend fwht! for CuArray
#==============================================================================#

"""
    qADV.fwht!(data::CuArray{T}) where T -> CuArray{T}

In-place GPU-accelerated Fast Walsh-Hadamard Transform.

Uses two-layer kernel design (following cuda_trotter):
- Layer 1: Block-level FWHT (levels 0-9) using shared memory (~100x faster)
- Layer 2: Cross-block FWHT (levels 10+) using global memory

# Example
```julia
using CUDA
using qADV

data = CUDA.randn(2^20)
fwht!(data)  # GPU-accelerated, returns CuArray
```
"""
function qADV.fwht!(data::CuArray{T}) where T
    N = length(data)
    N > 0 && ispow2(N) || error("FWHT requires power-of-2 length, got $N")
    n_levels = trailing_zeros(N)
    blocks = cld(N, FWHT_BLOCK_SIZE)

    # Block-level butterflies (levels 0-9)
    block_levels = min(n_levels, FWHT_MAX_BLOCK_LEVELS)
    if block_levels > 0
        shared_mem_size = FWHT_BLOCK_SIZE * sizeof(T)
        @cuda threads=FWHT_BLOCK_SIZE blocks=blocks shmem=shared_mem_size fwht_block_kernel!(data, block_levels, N)
    end

    # Cross-block butterflies (levels 10+)
    for level in FWHT_MAX_BLOCK_LEVELS:n_levels-1
        @cuda threads=FWHT_BLOCK_SIZE blocks=blocks fwht_cross_block_kernel!(data, level, N)
    end

    data
end

#==============================================================================#
# Fused Public Functions for ExactTrotter Optimization
#==============================================================================#

"""
    fwht_with_norm!(data::CuArray{Complex{T}}, norm::T) where T -> CuArray

FWHT with normalization fused into the final write-back.
Saves one O(N) kernel launch compared to `fwht!(data); data .*= norm`.

Used in ExactTrotter evolution for Z→X basis transform.
"""
function fwht_with_norm!(data::CuArray{Complex{T}}, norm::T) where T
    N = length(data)
    N > 0 && ispow2(N) || error("FWHT requires power-of-2 length, got $N")
    n_levels = trailing_zeros(N)
    blocks = cld(N, FWHT_BLOCK_SIZE)
    shared_mem_size = FWHT_BLOCK_SIZE * sizeof(Complex{T})

    block_levels = min(n_levels, FWHT_MAX_BLOCK_LEVELS)
    last_level = n_levels - 1

    if n_levels <= FWHT_MAX_BLOCK_LEVELS
        # All levels fit in block kernel - fuse norm into block kernel
        @cuda threads=FWHT_BLOCK_SIZE blocks=blocks shmem=shared_mem_size fwht_block_with_norm_kernel!(data, block_levels, N, norm)
    else
        # Need cross-block levels
        if block_levels > 0
            @cuda threads=FWHT_BLOCK_SIZE blocks=blocks shmem=shared_mem_size fwht_block_kernel!(data, block_levels, N)
        end
        # Cross-block levels: fuse norm into last level only
        for level in FWHT_MAX_BLOCK_LEVELS:last_level-1
            @cuda threads=FWHT_BLOCK_SIZE blocks=blocks fwht_cross_block_kernel!(data, level, N)
        end
        @cuda threads=FWHT_BLOCK_SIZE blocks=blocks fwht_cross_block_with_norm_kernel!(data, last_level, N, norm)
    end

    data
end

"""
    fwht_with_x_phase_and_norm!(data::CuArray{Complex{T}}, factor_x::T, n_qubits::Int, norm::T) where T -> CuArray

FWHT with X-phase and normalization fused.

X-phase computation:
- eigenvalue = n_qubits - 2 * popcount(idx-1)
- phase = exp(i * factor_x * eigenvalue)  where factor_x = -gamma * dt

This fusion saves two O(N) kernel launches compared to separate operations:
1. X-phase multiplication
2. FWHT normalization

Used in ExactTrotter evolution for X→Z basis transform with X-phase applied.
"""
function fwht_with_x_phase_and_norm!(data::CuArray{Complex{T}}, factor_x::T, n_qubits::Int, norm::T) where T
    N = length(data)
    N > 0 && ispow2(N) || error("FWHT requires power-of-2 length, got $N")
    n_levels = trailing_zeros(N)
    blocks = cld(N, FWHT_BLOCK_SIZE)
    shared_mem_size = FWHT_BLOCK_SIZE * sizeof(Complex{T})

    block_levels = min(n_levels, FWHT_MAX_BLOCK_LEVELS)
    last_level = n_levels - 1

    if n_levels <= FWHT_MAX_BLOCK_LEVELS
        # All levels fit in block kernel - fuse X-phase + norm into block kernel
        @cuda threads=FWHT_BLOCK_SIZE blocks=blocks shmem=shared_mem_size fwht_block_with_x_phase_and_norm_kernel!(data, block_levels, N, factor_x, n_qubits, norm)
    else
        # Need cross-block levels: X-phase in first kernel, norm in last kernel
        # 1. Block kernel with X-phase on load (no norm)
        @cuda threads=FWHT_BLOCK_SIZE blocks=blocks shmem=shared_mem_size fwht_block_with_x_phase_kernel!(data, block_levels, N, factor_x, n_qubits)
        # 2. Middle cross-block levels (no X-phase, no norm)
        for level in FWHT_MAX_BLOCK_LEVELS:last_level-1
            @cuda threads=FWHT_BLOCK_SIZE blocks=blocks fwht_cross_block_kernel!(data, level, N)
        end
        # 3. Last cross-block level with norm
        @cuda threads=FWHT_BLOCK_SIZE blocks=blocks fwht_cross_block_with_norm_kernel!(data, last_level, N, norm)
    end

    data
end

#==============================================================================#
# Batched GPU Kernels (for CuMatrix)
#==============================================================================#

# Batched kernels use 2D grid: blocks=(blocks_per_column, batch_size)
# Each kernel differs from single-state version only by:
#   1. Adding `col = blockIdx().y` for column indexing
#   2. Changing `data[idx]` to `data[idx, col]`

"""
Batched block-level FWHT butterfly kernel (levels 0-9).
Grid: (blocks_per_column, batch_size), each block handles one chunk of one column.
"""
function fwht_block_batched_kernel!(data, max_level, N)
    tid = threadIdx().x
    col = blockIdx().y                                    # Column index (batch dimension)
    block_offset = (blockIdx().x - 1) * FWHT_BLOCK_SIZE
    global_idx = block_offset + tid

    shared = CuDynamicSharedArray(eltype(data), FWHT_BLOCK_SIZE)

    if global_idx <= N
        shared[tid] = data[global_idx, col]
    else
        shared[tid] = zero(eltype(data))
    end
    sync_threads()

    for level in 0:min(max_level, FWHT_MAX_BLOCK_LEVELS) - 1
        mask = 1 << level
        if (tid - 1) & mask == 0
            partner = tid + mask
            if partner <= FWHT_BLOCK_SIZE
                temp1 = shared[tid]
                temp2 = shared[partner]
                shared[tid] = temp1 + temp2
                shared[partner] = temp1 - temp2
            end
        end
        sync_threads()
    end

    if global_idx <= N
        data[global_idx, col] = shared[tid]
    end
    return nothing
end

"""
Batched cross-block FWHT butterfly kernel (single level, levels 10+).
Grid: (blocks_per_column, batch_size)
"""
function fwht_cross_block_batched_kernel!(data, level, N)
    idx = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    col = blockIdx().y
    mask = 1 << level

    if idx <= N && (idx - 1) & mask == 0
        partner = idx + mask
        if partner <= N
            temp1 = data[idx, col]
            temp2 = data[partner, col]
            data[idx, col] = temp1 + temp2
            data[partner, col] = temp1 - temp2
        end
    end
    return nothing
end

"""
Batched block-level FWHT with normalization fused.
"""
function fwht_block_with_norm_batched_kernel!(data, max_level, N, norm)
    tid = threadIdx().x
    col = blockIdx().y
    block_offset = (blockIdx().x - 1) * FWHT_BLOCK_SIZE
    global_idx = block_offset + tid

    shared = CuDynamicSharedArray(eltype(data), FWHT_BLOCK_SIZE)

    if global_idx <= N
        shared[tid] = data[global_idx, col]
    else
        shared[tid] = zero(eltype(data))
    end
    sync_threads()

    for level in 0:min(max_level, FWHT_MAX_BLOCK_LEVELS) - 1
        mask = 1 << level
        if (tid - 1) & mask == 0
            partner = tid + mask
            if partner <= FWHT_BLOCK_SIZE
                temp1 = shared[tid]
                temp2 = shared[partner]
                shared[tid] = temp1 + temp2
                shared[partner] = temp1 - temp2
            end
        end
        sync_threads()
    end

    if global_idx <= N
        data[global_idx, col] = shared[tid] * norm
    end
    return nothing
end

"""
Batched cross-block FWHT with normalization fused (for the last level only).
"""
function fwht_cross_block_with_norm_batched_kernel!(data, level, N, norm)
    idx = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    col = blockIdx().y
    mask = 1 << level

    if idx <= N && (idx - 1) & mask == 0
        partner = idx + mask
        if partner <= N
            temp1 = data[idx, col]
            temp2 = data[partner, col]
            data[idx, col] = (temp1 + temp2) * norm
            data[partner, col] = (temp1 - temp2) * norm
        end
    end
    return nothing
end

"""
Batched block-level FWHT with X-phase applied on load and normalization fused.
"""
function fwht_block_with_x_phase_and_norm_batched_kernel!(data, max_level, N, factor_x, n_qubits, norm)
    tid = threadIdx().x
    col = blockIdx().y
    block_offset = (blockIdx().x - 1) * FWHT_BLOCK_SIZE
    global_idx = block_offset + tid

    shared = CuDynamicSharedArray(eltype(data), FWHT_BLOCK_SIZE)

    if global_idx <= N
        hw = count_ones(UInt32(global_idx - 1))
        eigenvalue = n_qubits - 2 * hw
        phase_angle = factor_x * eigenvalue
        s, c = sincos(phase_angle)
        phase = Complex{typeof(factor_x)}(c, s)
        shared[tid] = data[global_idx, col] * phase
    else
        shared[tid] = zero(eltype(data))
    end
    sync_threads()

    for level in 0:min(max_level, FWHT_MAX_BLOCK_LEVELS) - 1
        mask = 1 << level
        if (tid - 1) & mask == 0
            partner = tid + mask
            if partner <= FWHT_BLOCK_SIZE
                temp1 = shared[tid]
                temp2 = shared[partner]
                shared[tid] = temp1 + temp2
                shared[partner] = temp1 - temp2
            end
        end
        sync_threads()
    end

    if global_idx <= N
        data[global_idx, col] = shared[tid] * norm
    end
    return nothing
end

"""
Batched block-level FWHT with X-phase applied on load (no norm).
Used as first kernel when cross-block levels are needed.
"""
function fwht_block_with_x_phase_batched_kernel!(data, max_level, N, factor_x, n_qubits)
    tid = threadIdx().x
    col = blockIdx().y
    block_offset = (blockIdx().x - 1) * FWHT_BLOCK_SIZE
    global_idx = block_offset + tid

    shared = CuDynamicSharedArray(eltype(data), FWHT_BLOCK_SIZE)

    if global_idx <= N
        hw = count_ones(UInt32(global_idx - 1))
        eigenvalue = n_qubits - 2 * hw
        phase_angle = factor_x * eigenvalue
        s, c = sincos(phase_angle)
        phase = Complex{typeof(factor_x)}(c, s)
        shared[tid] = data[global_idx, col] * phase
    else
        shared[tid] = zero(eltype(data))
    end
    sync_threads()

    for level in 0:min(max_level, FWHT_MAX_BLOCK_LEVELS) - 1
        mask = 1 << level
        if (tid - 1) & mask == 0
            partner = tid + mask
            if partner <= FWHT_BLOCK_SIZE
                temp1 = shared[tid]
                temp2 = shared[partner]
                shared[tid] = temp1 + temp2
                shared[partner] = temp1 - temp2
            end
        end
        sync_threads()
    end

    if global_idx <= N
        data[global_idx, col] = shared[tid]
    end
    return nothing
end

#==============================================================================#
# Batched Public API (dispatch on CuMatrix)
#==============================================================================#

"""
    qADV.fwht!(data::CuMatrix{T}) where T -> CuMatrix{T}

In-place GPU-accelerated batched Fast Walsh-Hadamard Transform.
Each column is transformed independently.

# Arguments
- `data`: (N, batch_size) matrix, each column is a state vector

# Example
```julia
data = CUDA.randn(ComplexF32, 2^20, 4)  # 4 states
fwht!(data)  # Transform all columns in parallel
```
"""
function qADV.fwht!(data::CuMatrix{T}) where T
    N, batch_size = size(data)
    N > 0 && ispow2(N) || error("FWHT requires power-of-2 row count, got $N")
    n_levels = trailing_zeros(N)
    blocks_x = cld(N, FWHT_BLOCK_SIZE)

    block_levels = min(n_levels, FWHT_MAX_BLOCK_LEVELS)
    if block_levels > 0
        shared_mem_size = FWHT_BLOCK_SIZE * sizeof(T)
        @cuda threads=FWHT_BLOCK_SIZE blocks=(blocks_x, batch_size) shmem=shared_mem_size fwht_block_batched_kernel!(data, block_levels, N)
    end

    for level in FWHT_MAX_BLOCK_LEVELS:n_levels-1
        @cuda threads=FWHT_BLOCK_SIZE blocks=(blocks_x, batch_size) fwht_cross_block_batched_kernel!(data, level, N)
    end

    data
end

"""
    fwht_with_norm!(data::CuMatrix{Complex{T}}, norm::T) where T -> CuMatrix

Batched FWHT with normalization fused into the final write-back.
Each column is transformed independently.

# Arguments
- `data`: (N, batch_size) matrix, each column is a state vector
- `norm`: Normalization factor (typically 1/sqrt(N))
"""
function fwht_with_norm!(data::CuMatrix{Complex{T}}, norm::T) where T
    N, batch_size = size(data)
    N > 0 && ispow2(N) || error("FWHT requires power-of-2 row count, got $N")
    n_levels = trailing_zeros(N)
    blocks_x = cld(N, FWHT_BLOCK_SIZE)
    shared_mem_size = FWHT_BLOCK_SIZE * sizeof(Complex{T})

    block_levels = min(n_levels, FWHT_MAX_BLOCK_LEVELS)
    last_level = n_levels - 1

    if n_levels <= FWHT_MAX_BLOCK_LEVELS
        @cuda threads=FWHT_BLOCK_SIZE blocks=(blocks_x, batch_size) shmem=shared_mem_size fwht_block_with_norm_batched_kernel!(data, block_levels, N, norm)
    else
        if block_levels > 0
            @cuda threads=FWHT_BLOCK_SIZE blocks=(blocks_x, batch_size) shmem=shared_mem_size fwht_block_batched_kernel!(data, block_levels, N)
        end
        for level in FWHT_MAX_BLOCK_LEVELS:last_level-1
            @cuda threads=FWHT_BLOCK_SIZE blocks=(blocks_x, batch_size) fwht_cross_block_batched_kernel!(data, level, N)
        end
        @cuda threads=FWHT_BLOCK_SIZE blocks=(blocks_x, batch_size) fwht_cross_block_with_norm_batched_kernel!(data, last_level, N, norm)
    end

    data
end

"""
    fwht_with_x_phase_and_norm!(data::CuMatrix{Complex{T}}, factor_x::T, n_qubits::Int, norm::T) where T -> CuMatrix

Batched FWHT with X-phase and normalization fused.
Each column is transformed independently.

# Arguments
- `data`: (N, batch_size) matrix, each column is a state vector
- `factor_x`: X-phase factor (-gamma * dt)
- `n_qubits`: Number of qubits
- `norm`: Normalization factor (typically 1/sqrt(N))
"""
function fwht_with_x_phase_and_norm!(data::CuMatrix{Complex{T}}, factor_x::T, n_qubits::Int, norm::T) where T
    N, batch_size = size(data)
    N > 0 && ispow2(N) || error("FWHT requires power-of-2 row count, got $N")
    n_levels = trailing_zeros(N)
    blocks_x = cld(N, FWHT_BLOCK_SIZE)
    shared_mem_size = FWHT_BLOCK_SIZE * sizeof(Complex{T})

    block_levels = min(n_levels, FWHT_MAX_BLOCK_LEVELS)
    last_level = n_levels - 1

    if n_levels <= FWHT_MAX_BLOCK_LEVELS
        @cuda threads=FWHT_BLOCK_SIZE blocks=(blocks_x, batch_size) shmem=shared_mem_size fwht_block_with_x_phase_and_norm_batched_kernel!(data, block_levels, N, factor_x, n_qubits, norm)
    else
        @cuda threads=FWHT_BLOCK_SIZE blocks=(blocks_x, batch_size) shmem=shared_mem_size fwht_block_with_x_phase_batched_kernel!(data, block_levels, N, factor_x, n_qubits)
        for level in FWHT_MAX_BLOCK_LEVELS:last_level-1
            @cuda threads=FWHT_BLOCK_SIZE blocks=(blocks_x, batch_size) fwht_cross_block_batched_kernel!(data, level, N)
        end
        @cuda threads=FWHT_BLOCK_SIZE blocks=(blocks_x, batch_size) fwht_cross_block_with_norm_batched_kernel!(data, last_level, N, norm)
    end

    data
end
