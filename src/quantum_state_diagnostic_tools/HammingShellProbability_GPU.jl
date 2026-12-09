# HammingShellProbability_GPU.jl
# GPU-accelerated Hamming shell probability measurement.
# Extends qADV functions for CuArray types via method dispatch.
#
# This file is included by ext/qADVCUDAExt.jl when CUDA is loaded.
#
# Precision strategy: Float32 atomic adds accumulate rounding error when 2^n
# values are summed into one bin. For n=28, the d=n/2 shell has ~2^28/√28 ≈ 5×10^7
# terms — Float32 has 24-bit mantissa so relative error ~2^(28-24) = 16x ULP.
# To mitigate: we use Float64 accumulation via per-block partial sums + CPU reduce.
# This avoids Float64 atomics (poorly supported) while maintaining precision.

const HAMMING_BLOCK_SIZE = 256

# --------------------------------------------------------------------------- #
# CUDA kernel: per-block partial sums into (n+1) × n_blocks matrix
# --------------------------------------------------------------------------- #

"""
Kernel: each block processes a contiguous chunk of states.
For each state z in the chunk, compute popcount(z ⊕ z0) and accumulate abs2
into a per-block column of the output matrix using shared memory reduction.

Output: partial_sums[d+1, block_id] = Float64 sum of abs2 for distance d in this block.
Uses shared memory for intra-block accumulation (no atomics needed).
"""
function hamming_shell_block_kernel!(partial_sums, state, z0, n_qubits, N, n_bins)
    # Thread and block indices
    tid = threadIdx().x
    bid = blockIdx().x
    idx = (bid - 1) * blockDim().x + tid

    # Shared memory: n_bins accumulators per block, stored as Float64
    # We use dynamic shared memory
    shmem = CuDynamicSharedArray(Float64, (n_bins, blockDim().x))

    # Initialize this thread's column to zero
    for d in 1:n_bins
        @inbounds shmem[d, tid] = 0.0
    end

    # Each thread computes its contribution
    if idx <= N
        z = idx - 1  # 0-indexed bitstring (UInt32 arithmetic via CUDA intrinsics)
        d = count_ones(z ⊻ z0)
        p = Float64(abs2(state[idx]))
        @inbounds shmem[d + 1, tid] = p
    end

    sync_threads()

    # Parallel reduction across threads within block
    # Thread 1 accumulates all threads' contributions for each bin
    if tid == 1
        for d in 1:n_bins
            total = 0.0
            for t in 1:min(blockDim().x, N - (bid - 1) * blockDim().x)
                @inbounds total += shmem[d, t]
            end
            @inbounds partial_sums[d, bid] = total
        end
    end

    return nothing
end

# --------------------------------------------------------------------------- #
# hamming_shell_probabilities — GPU dispatch
# --------------------------------------------------------------------------- #

"""
    qADV.hamming_shell_probabilities(state_gpu::CuVector{<:Complex}, z0::Integer) -> Vector{Float64}

GPU-accelerated: probability distribution across all Hamming distance shells.

Uses per-block partial sums with Float64 precision to avoid Float32 atomic
accumulation error at large n. Each CUDA block computes partial sums for its
chunk of states, then CPU reduces across blocks.

# Precision
- Individual abs2 computed in Float64
- Intra-block: shared memory Float64 accumulation (no atomics)
- Inter-block: CPU Float64 sum (exact for n+1 × n_blocks matrix)
- Normalization error < 1e-10 for all n ≤ 31

Returns CPU Vector{Float64} of length n+1.
"""
function qADV.hamming_shell_probabilities(
    state_gpu::CuVector{<:Complex},
    z0::Integer
)::Vector{Float64}
    N = length(state_gpu)
    n = trailing_zeros(N)
    (N == 1 << n) || throw(ArgumentError("state length $N is not a power of 2"))
    (0 <= z0 < N) || throw(ArgumentError("z0=$z0 out of range [0, $(N-1)]"))

    n_bins = n + 1
    # Dynamic block size: shared memory = n_bins × threads × 8 must fit in 48 KiB
    max_shmem = 48 * 1024  # 48 KiB hardware limit
    max_threads_for_shmem = max_shmem ÷ (n_bins * sizeof(Float64))
    threads = min(HAMMING_BLOCK_SIZE, prevpow(2, max_threads_for_shmem))
    threads = max(threads, 32)  # minimum warp size
    blocks = cld(N, threads)

    # Allocate per-block partial sums: (n+1) × n_blocks
    partial_sums_gpu = CUDA.zeros(Float64, n_bins, blocks)

    # Shared memory: n_bins × threads × sizeof(Float64)
    shmem_size = n_bins * threads * sizeof(Float64)

    @cuda(threads=threads, blocks=blocks, shmem=shmem_size,
          hamming_shell_block_kernel!(partial_sums_gpu, state_gpu, z0, Int32(n), Int32(N), Int32(n_bins)))

    # Download and reduce on CPU
    partial_sums_cpu = Array(partial_sums_gpu)
    result = zeros(Float64, n_bins)
    for d in 1:n_bins
        for b in 1:blocks
            result[d] += partial_sums_cpu[d, b]
        end
    end

    return result
end

# --------------------------------------------------------------------------- #
# hamming_shell_probability — GPU dispatch (single shell)
# --------------------------------------------------------------------------- #

"""
    qADV.hamming_shell_probability(state_gpu::CuVector{<:Complex}, z0::Integer, d::Integer) -> Float64

GPU-accelerated: probability on a single Hamming distance shell.
Delegates to `hamming_shell_probabilities` and extracts one element.
"""
function qADV.hamming_shell_probability(
    state_gpu::CuVector{<:Complex},
    z0::Integer,
    d::Integer
)::Float64
    N = length(state_gpu)
    n = trailing_zeros(N)
    (0 <= d <= n) || throw(ArgumentError("d=$d out of range [0, $n]"))

    P = qADV.hamming_shell_probabilities(state_gpu, z0)
    return P[d + 1]
end

# --------------------------------------------------------------------------- #
# marked_transfer_probability — GPU dispatch
# --------------------------------------------------------------------------- #

"""
    qADV.marked_transfer_probability(state_gpu::CuVector{<:Complex}, marked_indices::Vector{<:Integer}) -> Float64

GPU-accelerated: total probability on marked states. Downloads only M amplitudes.
marked_indices must not contain duplicates (caller responsibility).
"""
function qADV.marked_transfer_probability(
    state_gpu::CuVector{<:Complex},
    marked_indices::Vector{<:Integer}
)::Float64
    isempty(marked_indices) && return 0.0
    N = length(state_gpu)

    julia_indices = [z + 1 for z in marked_indices]
    any(i -> i < 1 || i > N, julia_indices) && throw(ArgumentError("marked index out of range [0, $(N-1)]"))

    marked_amps = Array(state_gpu[julia_indices])
    return sum(abs2, marked_amps)
end

# --------------------------------------------------------------------------- #
# survival_probability — GPU dispatch
# --------------------------------------------------------------------------- #

"""
    qADV.survival_probability(state_gpu::CuVector{<:Complex}, z0::Integer) -> Float64

GPU-accelerated: survival probability |⟨z0|ψ⟩|². Downloads one element.
"""
function qADV.survival_probability(
    state_gpu::CuVector{<:Complex},
    z0::Integer
)::Float64
    N = length(state_gpu)
    (0 <= z0 < N) || throw(ArgumentError("z0=$z0 out of range [0, $(N-1)]"))
    amp = Array(state_gpu[z0 + 1:z0 + 1])
    return abs2(amp[1])
end
