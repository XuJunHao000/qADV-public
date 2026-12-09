# ExactTrotter_GPU.jl
# GPU-accelerated Trotter evolution and sampling using CUDA.jl kernels.
#
# Features:
# - Trotter evolution: Uses Float32 for optimal GPU performance
# - Pre-computed phase vectors: Z-phase computed at construction, not per-step
# - Sampling: Two-Stage Hierarchical algorithm with O(√N) memory efficiency
#   (enables n=31 on 16GB GPU, where naive O(N) methods fail)
#
# This file is included by ext/qADVCUDAExt.jl when CUDA is loaded.
# Do not include directly - CUDA symbols must be available.

using Random: Random, default_rng

#==============================================================================#
# Constants
#==============================================================================#

const TROTTER_BLOCK_SIZE = 256

# Two-Stage Hierarchical Sampling constants
const SAMPLING_BLOCK_SIZE = 4096   # Elements per logical block (K) - fits in 32KB shared memory
const SAMPLING_THREADS = 256       # CUDA threads for sampling kernels

#==============================================================================#
# GPU Kernels
#==============================================================================#

"""
Apply pre-computed Z-phase rotation: state[i] *= phase_z_half[i]

Direct complex multiplication - no cos/sin computation needed.
"""
function apply_z_phase_kernel!(state, phase_z_half, N)
    idx = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    if idx <= N
        state[idx] *= phase_z_half[idx]
    end
    return nothing
end

"""
Apply full Z-phase rotation by squaring phase_z_half in-kernel.
state[i] *= phase_z_half[i]²

This saves N×sizeof(Complex{T}) bytes of VRAM compared to precomputing phase_z_full.
At n=28 this saves 2GB; at n=31 this saves 16GB.
Used for Z-phase loop fusion in middle Trotter steps.
"""
function apply_z_phase_squared_kernel!(state, phase_z_half, N)
    idx = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    if idx <= N
        p = phase_z_half[idx]
        state[idx] *= p * p  # phase_z_half² = phase_z_full
    end
    return nothing
end

#==============================================================================#
# Threshold Z-Phase Kernels (Binary Energy Mode)
#==============================================================================#

"""
Threshold Z-phase half: if Ez[i] <= E0, multiply by phase_good_half; else skip.
Replaces apply_z_phase_kernel! for binary energy landscapes.
"""
function apply_z_phase_threshold_kernel!(state, Ez_gpu, E0, phase_good_half, N)
    idx = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    if idx <= N
        if Ez_gpu[idx] <= E0
            state[idx] *= phase_good_half
        end
    end
    return nothing
end

"""
Threshold Z-phase full (fused half+half): if Ez[i] <= E0, multiply by phase_good_full; else skip.
Replaces apply_z_phase_squared_kernel! for binary energy landscapes.
"""
function apply_z_phase_threshold_squared_kernel!(state, Ez_gpu, E0, phase_good_full, N)
    idx = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    if idx <= N
        if Ez_gpu[idx] <= E0
            state[idx] *= phase_good_full
        end
    end
    return nothing
end

"""
[LEGACY - kept for compatibility, now superseded by fwht_with_x_phase_and_norm!]
Apply X-phase rotation: state[i] *= exp(im * factor * hmix_eigenvalue[i])

Computes H_mix eigenvalue (n_qubits - 2*popcount) in-kernel using popcount.
This saves N×4 bytes of GPU memory compared to precomputing eigenvalues.
"""
function apply_x_phase_kernel!(state, factor, n_qubits, N)
    idx = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    if idx <= N
        # Compute H_mix eigenvalue in-kernel: n_qubits - 2 * hamming_weight(idx-1)
        hw = count_ones(UInt32(idx - 1))  # idx is 1-indexed, state index is 0-indexed
        eigenvalue = Float32(n_qubits - 2 * hw)
        phase = factor * eigenvalue
        c, s = cos(phase), sin(phase)
        z = state[idx]
        state[idx] = Complex{Float32}(real(z)*c - imag(z)*s, real(z)*s + imag(z)*c)
    end
    return nothing
end

#==============================================================================#
# Two-Stage Hierarchical Sampling Kernels
#==============================================================================#

"""
Compute probability mass for each block using parallel reduction.

Each CUDA block handles one logical block of K=SAMPLING_BLOCK_SIZE elements.
Uses shared memory for efficient intra-block tree reduction.

# Algorithm
- Each thread accumulates K/blockDim.x elements
- Tree reduction in shared memory to get block sum
- Thread 1 writes final result to weights array

# Memory
- Shared memory: blockDim.x × 8 bytes (2KB for 256 threads)
- Output: B weights (B × 8 bytes, e.g., 4MB at n=31)
"""
function block_sum_kernel!(weights, state, K, N)
    bid = blockIdx().x      # Logical block index (1-indexed)
    tid = threadIdx().x     # Thread index (1-indexed)

    # Dynamic shared memory for reduction
    shared = CuDynamicSharedArray(Float64, blockDim().x)

    # Each thread accumulates multiple elements (K / blockDim.x)
    local_sum = 0.0
    block_start = (bid - 1) * K
    for i in tid:Int32(blockDim().x):K
        global_idx = block_start + i
        if global_idx <= N
            z = state[global_idx]
            # ComplexF32 → Float64 for precision
            local_sum += Float64(real(z))^2 + Float64(imag(z))^2
        end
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

    # Thread 1 writes final result
    if tid == 1
        weights[bid] = shared[1]
    end
    return nothing
end

"""
Sample within a specific block using on-the-fly CDF computation.

Loads only K=SAMPLING_BLOCK_SIZE elements into shared memory,
computes local probabilities and CDF, returns sampled index.

# Algorithm
- Load K elements from state into shared memory as Float64 probabilities
- Thread 1 performs sequential CDF scan and binary search
- Returns 0-indexed global index

# Memory
- Shared memory: K × 8 bytes (32KB for K=4096)
- Must fit in GPU shared memory limit (48KB typical)
"""
function inblock_sample_kernel!(result, state, block_idx, K, u_local, N)
    tid = threadIdx().x

    # Shared memory for probabilities
    # K=4096 × 8 bytes = 32KB (within 48KB shared memory limit)
    shared_probs = CuDynamicSharedArray(Float64, K)

    block_start = (block_idx - 1) * K

    # Step 1: Load block elements and compute probabilities
    for i in tid:Int32(blockDim().x):K
        global_idx = block_start + i
        if global_idx <= N
            z = state[global_idx]
            shared_probs[i] = Float64(real(z))^2 + Float64(imag(z))^2
        else
            shared_probs[i] = 0.0
        end
    end
    sync_threads()

    # Step 2: Sequential CDF scan and search (thread 1 only)
    # For K=4096, this is only ~4000 additions - very fast
    if tid == 1
        cumsum = 0.0
        found_idx = K  # Default to last element
        for i in 1:K
            cumsum += shared_probs[i]
            if cumsum >= u_local && found_idx == K
                found_idx = i
            end
        end
        # Return 0-indexed global index
        result[1] = block_start + found_idx - 1
    end
    return nothing
end

#==============================================================================#
# GPUExactTrotterEvolution
#==============================================================================#

"""
    GPUExactTrotterEvolution{T<:AbstractFloat}

GPU-accelerated exact Trotter evolution with configurable precision.

Phase vectors are pre-computed at construction time for efficiency.
Parameters (gamma, dt) are fixed - create a new instance to change them.

# Type Parameter
- `T`: Floating-point precision (Float32 for speed, Float64 for accuracy validation)

# Fields
- `n_qubits::Int`: Number of qubits
- `N::Int`: Hilbert space dimension (2^n_qubits)
- `phase_z_half::CuVector{Complex{T}}`: Pre-computed exp(-i * factor_z * Ez / 2)
- `factor_x::T`: X-phase factor (-gamma * dt)
- `alpha::T`: Scaling factor ||H_mix||_F / ||H_prob||_F
- `dt::T`: Time step per Trotter step
- `fwht_norm::T`: Normalization factor 1/sqrt(N)

# Performance Optimizations (vs naive implementation)
1. FWHT+X-phase fusion: saves one O(N) kernel launch per step
2. FWHT+norm fusion: saves one O(N) kernel launch per FWHT
3. Z-phase loop fusion: middle steps use phase_z_full, saves (steps-1) kernel launches

# Example
```julia
using CUDA
using qADV
const GPUTrotter = Base.get_extension(qADV, :qADVCUDAExt).GPUExactTrotterEvolution

Ez = randn(Float32, 2^10)
te = GPUTrotter(10, Ez; gamma=0.5, dt=0.1)  # Float32 (default)
state = evolve(te, 0; trotter_steps=100)

# For precision validation:
te64 = GPUTrotter(10, Ez; gamma=0.5, dt=0.1, precision=Float64)
```
"""
struct GPUExactTrotterEvolution{T<:AbstractFloat}
    n_qubits::Int
    N::Int
    phase_z_half::CuVector{Complex{T}}  # Pre-computed Z-phase (half step)
    factor_x::T                          # -a_x * dt
    a_z::T                               # Diagonal Hamiltonian coefficient
    dt::T                                # Time per step
    fwht_norm::T
end

"""
    GPUExactTrotterEvolution(n_qubits, Ez; gamma=0.5, dt=0.1, ...)        # Frobenius mode
    GPUExactTrotterEvolution(n_qubits, Ez; B_perp=0.45, dt=0.1, ...)     # Direct-field mode
    GPUExactTrotterEvolution(n_qubits, Ez; c=2.0, dt=0.1, ...)           # Direct-field mode (c)

Construct GPU Trotter evolution engine with pre-computed phase vectors.

# Two Hamiltonian modes

**Frobenius mode** (gamma): H = (1-γ)·α·diag(Ez) + γ·H_mix
**Direct-field mode** (B_perp or c): H = diag(Ez) - B_perp·H_mix

See `ExactTrotterEvolution` docstring for details on the two modes.

# Arguments
- `n_qubits::Int`: Number of qubits
- `Ez::AbstractVector`: Energy vector of length 2^n_qubits
- `gamma::Float64=NaN`: Mixing parameter (Frobenius mode)
- `B_perp::Float64=NaN`: Transverse field strength (direct-field mode)
- `c::Float64=NaN`: Dimensionless field parameter, B_perp = c/√n (direct-field mode)
- `dt::Float64=0.1`: Time step per Trotter step
- `alpha::Float64=-1.0`: Scaling factor. Overridden in direct-field mode.
- `precision::Type{<:AbstractFloat}=Float32`: Float32 for speed, Float64 for validation
"""
function GPUExactTrotterEvolution(
    n_qubits::Int,
    Ez::AbstractVector{<:Real};
    gamma::Float64 = NaN,
    dt::Float64 = 0.1,
    alpha::Float64 = -1.0,
    precision::Type{T} = Float32,
    B_perp::Float64 = NaN,
    c::Float64 = NaN
) where T<:AbstractFloat
    N = 1 << n_qubits
    length(Ez) == N || error("Ez length $(length(Ez)) != 2^$n_qubits = $N")

    mode = qADV._resolve_field_mode(; gamma, B_perp, c, n_qubits)

    # Compute (a_z, a_x) from mode
    if !isnan(mode._B_perp)
        a_z = 1.0
        a_x = mode._B_perp
    else
        if alpha < 0
            norm_prob = sqrt(mapreduce(x -> Float64(abs2(x)), +, Ez))
            norm_mix = sqrt(Float64(n_qubits * N))
            alpha = norm_prob > 1e-9 ? norm_mix / norm_prob : 1.0
        end
        a_z = (1.0 - mode.gamma) * alpha
        a_x = mode.gamma
    end

    dt_T = T(dt)

    # Pre-compute Z-phase half: exp(-i * a_z * dt/2 * Ez)
    factor_z_half = T(-a_z * dt / 2.0)
    Ez_gpu = CuArray(T.(Ez))
    phase_z_half = exp.(im .* factor_z_half .* Ez_gpu)

    # X-phase factor (applied per-step with in-kernel eigenvalue computation)
    factor_x = T(-a_x * dt)

    GPUExactTrotterEvolution{T}(
        n_qubits,
        N,
        phase_z_half,
        factor_x,
        T(a_z),
        dt_T,
        T(1) / sqrt(T(N))
    )
end

"""
    GPUExactTrotterEvolution(n_qubits, Ez_gpu::CuVector{T}; gamma=0.5, dt=0.1, alpha=-1.0, B_perp=NaN, c=NaN)

Construct GPU Trotter evolution using pre-uploaded energy array.
Supports both Frobenius mode (gamma) and direct-field mode (B_perp/c).

Use when creating multiple GPUExactTrotterEvolution instances with same Ez
but different parameters - avoids redundant CPU→GPU transfers.

# Alpha Precision Note
When `alpha < 0` (auto-compute), this constructor computes alpha using GPU reduction
in type T precision (e.g., Float32). For bit-exact reproducibility, pre-compute
alpha on CPU and pass it explicitly.

# Example
```julia
Ez_gpu = CuArray(Float32.(Ez))  # Upload once
for gamma in 0.1:0.1:0.9, t in 1.0:1.0:20.0
    te = GPUExactTrotterEvolution(n_qubits, Ez_gpu; gamma=gamma, dt=t/steps)
end
# Or direct-field mode:
te = GPUExactTrotterEvolution(n_qubits, Ez_gpu; B_perp=0.45, dt=0.1)
```
"""
function GPUExactTrotterEvolution(
    n_qubits::Int,
    Ez_gpu::CuVector{T};
    gamma::Float64 = NaN,
    dt::Float64 = 0.1,
    alpha::Float64 = -1.0,
    B_perp::Float64 = NaN,
    c::Float64 = NaN
) where T<:AbstractFloat
    N = 1 << n_qubits
    length(Ez_gpu) == N || error("Ez length $(length(Ez_gpu)) != 2^$n_qubits = $N")

    mode = qADV._resolve_field_mode(; gamma, B_perp, c, n_qubits)

    if !isnan(mode._B_perp)
        a_z = 1.0
        a_x = mode._B_perp
    else
        if alpha < 0
            norm_prob = sqrt(Float64(sum(abs2, Ez_gpu)))
            norm_mix = sqrt(Float64(n_qubits * N))
            alpha = norm_prob > 1e-9 ? norm_mix / norm_prob : 1.0
        end
        a_z = (1.0 - mode.gamma) * alpha
        a_x = mode.gamma
    end

    dt_T = T(dt)

    factor_z_half = T(-a_z * dt / 2.0)
    phase_z_half = exp.(im .* factor_z_half .* Ez_gpu)

    factor_x = T(-a_x * dt)

    GPUExactTrotterEvolution{T}(
        n_qubits,
        N,
        phase_z_half,
        factor_x,
        T(a_z),
        dt_T,
        T(1) / sqrt(T(N))
    )
end

#==============================================================================#
# Evolution Functions
#==============================================================================#

"""
    qADV.evolve!(state, te::GPUExactTrotterEvolution{T}; trotter_steps) -> CuVector{Complex{T}}

GPU in-place Trotter evolution with three optimizations:
1. FWHT+norm fusion: saves one O(N) kernel per FWHT
2. FWHT+X-phase+norm fusion: saves two O(N) kernels per step
3. Z-phase loop fusion: middle steps use phase_z_full, saves (steps-1) kernel launches

Total time = trotter_steps * te.dt.

# Arguments
- `state::CuVector{Complex{T}}`: State vector on GPU (modified in-place)
- `te::GPUExactTrotterEvolution{T}`: GPU evolution engine
- `trotter_steps::Int`: Number of Trotter steps

# Optimized Flow (vs naive 5-step per iteration)
```
Naive per step:  Z_half → FWHT → norm → X_phase → FWHT → norm → Z_half  (7 kernels)
Optimized:       Z_half → FWHT+norm → FWHT+X+norm → Z_full/half          (4 kernels)
Loop fusion:     First step starts with Z_half, middle steps use Z_full, last ends with Z_half
```

# Example
```julia
te = GPUExactTrotterEvolution(10, Ez; gamma=0.5, dt=0.1)
state = CUDA.zeros(ComplexF32, 1024)
CUDA.@allowscalar state[1] = 1f0

qADV.evolve!(state, te; trotter_steps=50)  # 5.0 time units
```
"""
function qADV.evolve!(
    state::CuVector{Complex{T}},
    te::GPUExactTrotterEvolution{T};
    trotter_steps::Int = 10
) where T<:AbstractFloat
    grid_size = cld(te.N, TROTTER_BLOCK_SIZE)

    # Optimized second-order symmetric Trotter evolution with loop fusion
    #
    # Original per-step: Z_half → FWHT → X → FWHT → Z_half
    # Optimized:
    #   Step 1:        Z_half → FWHT+norm → FWHT+X+norm → Z_full
    #   Steps 2..n-1:         → FWHT+norm → FWHT+X+norm → Z_full
    #   Step n:               → FWHT+norm → FWHT+X+norm → Z_half
    #
    # Z-phase loop fusion: adjacent Z_half + Z_half = Z_full

    # Initial Z_half (first half of first step)
    @cuda threads=TROTTER_BLOCK_SIZE blocks=grid_size apply_z_phase_kernel!(
        state, te.phase_z_half, te.N)

    for step in 1:trotter_steps
        # FWHT Z→X with normalization fused
        fwht_with_norm!(state, te.fwht_norm)

        # FWHT X→Z with X-phase and normalization fused
        fwht_with_x_phase_and_norm!(state, te.factor_x, te.n_qubits, te.fwht_norm)

        # Z-phase: full for middle steps, half for last step
        if step < trotter_steps
            # Z_half (end of this step) + Z_half (start of next step) = Z_full
            # Compute phase_z_half² in-kernel to save VRAM
            @cuda threads=TROTTER_BLOCK_SIZE blocks=grid_size apply_z_phase_squared_kernel!(
                state, te.phase_z_half, te.N)
        else
            # Final Z_half
            @cuda threads=TROTTER_BLOCK_SIZE blocks=grid_size apply_z_phase_kernel!(
                state, te.phase_z_half, te.N)
        end
    end

    state
end

"""
    qADV.evolve(te::GPUExactTrotterEvolution{T}, initial_state; trotter_steps) -> CuVector{Complex{T}}

Initialize state and evolve. Returns quantum state vector.

# Arguments
- `te::GPUExactTrotterEvolution{T}`: GPU evolution engine
- `initial_state::Int`: Initial basis state (0-indexed)
- `trotter_steps::Int=100`: Number of Trotter steps

Total evolution time = trotter_steps * te.dt

# Example
```julia
te = GPUExactTrotterEvolution(10, Ez; gamma=0.5, dt=0.1)
state = qADV.evolve(te, 0; trotter_steps=100)  # Evolves for 10.0 time
probs = abs2.(state)
```
"""
function qADV.evolve(
    te::GPUExactTrotterEvolution{T},
    initial_state::Int;
    trotter_steps::Int = 100
) where T<:AbstractFloat
    0 <= initial_state < te.N || error("initial_state $initial_state out of range [0, $(te.N))")

    state = CUDA.zeros(Complex{T}, te.N)
    CUDA.@allowscalar state[initial_state + 1] = Complex{T}(one(T))

    qADV.evolve!(state, te; trotter_steps=trotter_steps)
end

#==============================================================================#
# Utility Functions
#==============================================================================#

"""Get diagonal coefficient a_z."""
get_a_z(te::GPUExactTrotterEvolution{T}) where T = te.a_z

"""Get transverse field coefficient a_x = -factor_x / dt."""
get_a_x(te::GPUExactTrotterEvolution{T}) where T = -te.factor_x / te.dt

"""Compute alpha = a_z / (1 - a_x) (meaningful in Frobenius mode)."""
compute_alpha(te::GPUExactTrotterEvolution{T}) where T = te.a_z

"""Get the time step per Trotter step."""
get_dt(te::GPUExactTrotterEvolution{T}) where T = te.dt

#==============================================================================#
# GPU Sampling (Two-Stage Hierarchical)
#==============================================================================#

"""
    qADV.sample(state::CuVector{Complex{T}}, n::Int; rng=nothing) -> Vector{Int}

GPU sampling using Two-Stage Hierarchical Sampling algorithm.

# Algorithm
1. **Block Sum Reduction**: Compute probability mass for each of B blocks (one-time, O(N))
2. **Block Selection**: Sample which block contains the target (on CPU, O(B))
3. **In-Block Sampling**: Re-read selected block, compute local CDF, sample (O(K) per sample)

# Memory Efficiency
- Extra GPU memory: Only B×8 bytes (e.g., 4 MB at n=31)
- Enables sampling at n=31 on 16GB GPU

# Arguments
- `state::CuVector{Complex{T}}`: State vector on GPU
- `n::Int`: Number of samples
- `rng`: Optional RNG for reproducibility

# Returns
- `Vector{Int}`: Sampled state indices (0-indexed)
"""
function qADV.sample(state::CuVector{Complex{T}}, n::Int; rng=nothing) where T<:AbstractFloat
    rng = isnothing(rng) ? Random.default_rng() : rng

    N = length(state)
    K = SAMPLING_BLOCK_SIZE  # 4096
    B = cld(N, K)            # Number of blocks

    samples = Vector{Int}(undef, n)

    # Phase 1: Block Sum Reduction (one-time)
    weights = CUDA.zeros(Float64, B)
    shmem_size = SAMPLING_THREADS * sizeof(Float64)
    @cuda threads=SAMPLING_THREADS blocks=B shmem=shmem_size block_sum_kernel!(
        weights, state, K, N)

    weights_cpu = Array(weights)
    total_weight = sum(weights_cpu)
    block_cdf = cumsum(weights_cpu)

    # Phase 2 & 3: For each sample
    result_gpu = CUDA.zeros(Int32, 1)
    shmem_size_inblock = K * sizeof(Float64)

    for i in 1:n
        u = rand(rng) * total_weight
        block_idx = searchsortedfirst(block_cdf, u)
        block_idx = min(block_idx, B)
        u_local = u - (block_idx > 1 ? block_cdf[block_idx - 1] : 0.0)

        @cuda threads=SAMPLING_THREADS blocks=1 shmem=shmem_size_inblock inblock_sample_kernel!(
            result_gpu, state, block_idx, K, u_local, N)

        samples[i] = CUDA.@allowscalar result_gpu[1]
    end

    samples
end

#==============================================================================#
# Batched GPU Kernels (for CuMatrix)
#==============================================================================#

# Batched kernels use 2D grid: blocks=(blocks_per_column, batch_size)
# Each kernel differs from single-state version only by adding column indexing.

"""
Batched Z-phase kernel with 2D grid.
Grid: (ceil(N/TROTTER_BLOCK_SIZE), batch_size)
"""
function apply_z_phase_batched_kernel!(states, phase_z_half, N)
    idx = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    col = blockIdx().y
    if idx <= N
        states[idx, col] *= phase_z_half[idx]
    end
    return nothing
end

"""
Batched Z-phase squared kernel (for loop fusion).
Grid: (ceil(N/TROTTER_BLOCK_SIZE), batch_size)
"""
function apply_z_phase_squared_batched_kernel!(states, phase_z_half, N)
    idx = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    col = blockIdx().y
    if idx <= N
        p = phase_z_half[idx]
        states[idx, col] *= p * p
    end
    return nothing
end

#==============================================================================#
# Batched Evolution (dispatch on CuMatrix)
#==============================================================================#

"""
    qADV.evolve!(states::CuMatrix{Complex{T}}, te::GPUExactTrotterEvolution{T}; trotter_steps) -> CuMatrix{Complex{T}}

GPU in-place batched Trotter evolution.
All states share the same evolution parameters (gamma, dt).

# Arguments
- `states`: (N, batch_size) matrix, each column is a state vector
- `te`: GPU evolution engine (shared parameters)
- `trotter_steps`: Number of Trotter steps

Total time = trotter_steps * te.dt.

# Example
```julia
te = GPUExactTrotterEvolution(20, Ez; gamma=0.5, dt=0.1)
states = CUDA.zeros(ComplexF32, 2^20, 4)
CUDA.@allowscalar states[1, 1] = 1f0
CUDA.@allowscalar states[100, 2] = 1f0

qADV.evolve!(states, te; trotter_steps=10)
```
"""
function qADV.evolve!(
    states::CuMatrix{Complex{T}},
    te::GPUExactTrotterEvolution{T};
    trotter_steps::Int = 10
) where T<:AbstractFloat
    N, batch_size = size(states)
    N == te.N || error("State dimension $N != te.N $(te.N)")

    grid_x = cld(N, TROTTER_BLOCK_SIZE)

    # Initial Z_half
    @cuda threads=TROTTER_BLOCK_SIZE blocks=(grid_x, batch_size) apply_z_phase_batched_kernel!(
        states, te.phase_z_half, N)

    for step in 1:trotter_steps
        # FWHT Z→X with normalization fused (dispatches to batched version for CuMatrix)
        fwht_with_norm!(states, te.fwht_norm)

        # FWHT X→Z with X-phase and normalization fused
        fwht_with_x_phase_and_norm!(states, te.factor_x, te.n_qubits, te.fwht_norm)

        # Z-phase: full for middle steps, half for last step
        if step < trotter_steps
            @cuda threads=TROTTER_BLOCK_SIZE blocks=(grid_x, batch_size) apply_z_phase_squared_batched_kernel!(
                states, te.phase_z_half, N)
        else
            @cuda threads=TROTTER_BLOCK_SIZE blocks=(grid_x, batch_size) apply_z_phase_batched_kernel!(
                states, te.phase_z_half, N)
        end
    end

    states
end

#==============================================================================#
# Threshold Trotter Evolution (Binary Energy Mode)
#==============================================================================#

"""
    GPUThresholdTrotterEvolution{T}

GPU Trotter evolution with binary (threshold) energy landscape.

Instead of storing N complex phase values, uses the raw energy vector Ez_gpu
plus a threshold E0: states with E(z) <= E0 get phase_good, others get phase 1.

This reduces Z-phase storage from O(N) complex to O(N) real (Ez already on GPU)
plus 2 complex scalars. At n=32, this saves ~34 GB VRAM.

Supports both Frobenius mode (gamma) and direct-field mode (B_perp/c).
"""
struct GPUThresholdTrotterEvolution{T<:AbstractFloat}
    n_qubits::Int
    N::Int
    Ez_gpu::CuVector{T}             # Raw energy vector (shared reference, not copied)
    E0::T                            # Threshold energy
    phase_good_half::Complex{T}      # exp(-i·a_z·gap·dt/2)
    phase_good_full::Complex{T}      # phase_good_half²
    count_good::Int                  # #{z : Ez[z] <= E0}
    a_z::T                           # Diagonal Hamiltonian coefficient
    a_x::T                           # Transverse field coefficient
    factor_x::T                      # -a_x·dt
    dt::T
    fwht_norm::T
    gap::T                           # Energy for good states (-1 default)
    _B_perp::T                       # NaN = Frobenius mode
end

"""
    GPUThresholdTrotterEvolution(n_qubits, Ez_gpu; E0, gamma=0.5, dt=0.1, ...)     # Frobenius mode
    GPUThresholdTrotterEvolution(n_qubits, Ez_gpu; E0, B_perp=0.45, dt=0.1, ...)  # Direct-field mode
    GPUThresholdTrotterEvolution(n_qubits, Ez_gpu; E0, c=2.0, dt=0.1, ...)        # Direct-field mode (c)

Construct threshold Trotter evolution from a CuVector energy.
See `ThresholdTrotterEvolution` docstring for details on the two modes.
"""
function GPUThresholdTrotterEvolution(
    n_qubits::Int,
    Ez_gpu::CuVector{T};
    E0::Real,
    gamma::Float64 = NaN,
    dt::Float64 = 0.1,
    gap::Float64 = -1.0,
    B_perp::Float64 = NaN,
    c::Float64 = NaN
) where T<:AbstractFloat
    mode = qADV._resolve_field_mode(; gamma, B_perp, c, n_qubits)
    is_direct = !isnan(mode._B_perp)

    if is_direct
        gap = -1.0  # mandatory for direct-field mode
        qADV._warn_wkb_resonance(n_qubits, mode._B_perp)
    end

    N = 1 << n_qubits
    length(Ez_gpu) == N || error("Ez length $(length(Ez_gpu)) != 2^$n_qubits = $N")

    # Count good states via GPU reduction
    count_good = Int(sum(Ez_gpu .<= T(E0)))

    # Compute (a_z, a_x) from mode
    if is_direct
        a_z = 1.0
        a_x = mode._B_perp
    else
        alpha = qADV.compute_threshold_alpha(gap, count_good, n_qubits)
        a_z = (1.0 - mode.gamma) * alpha
        a_x = mode.gamma
    end

    dt_T = T(dt)

    # Z-phase for "good" states: exp(-i·a_z·gap·dt/2)
    z_arg_half = T(-a_z * gap * dt / 2.0)
    phase_good_half = Complex{T}(cos(z_arg_half), sin(z_arg_half))
    phase_good_full = phase_good_half * phase_good_half

    factor_x = T(-a_x * dt)
    stored_bperp = is_direct ? T(mode._B_perp) : T(NaN)

    GPUThresholdTrotterEvolution{T}(
        n_qubits, N, Ez_gpu, T(E0),
        phase_good_half, phase_good_full,
        count_good, T(a_z), T(a_x), factor_x, dt_T,
        T(1) / sqrt(T(N)),
        T(gap), stored_bperp
    )
end

"""
    update_threshold(te::GPUThresholdTrotterEvolution, E0_new) -> GPUThresholdTrotterEvolution

Create a new evolution engine with updated threshold E0.
Ez_gpu is shared (no copy). Cost: one GPU reduction + one exp.
Preserves the Hamiltonian mode (Frobenius or direct-field) from the original.
"""
function update_threshold(
    te::GPUThresholdTrotterEvolution{T},
    E0_new::Real
) where T<:AbstractFloat
    if isnan(te._B_perp)
        # Frobenius mode
        GPUThresholdTrotterEvolution(
            te.n_qubits, te.Ez_gpu;
            E0=E0_new, gamma=Float64(te.a_x), dt=Float64(te.dt),
            gap=Float64(te.gap)
        )
    else
        # Direct-field mode
        GPUThresholdTrotterEvolution(
            te.n_qubits, te.Ez_gpu;
            E0=E0_new, B_perp=Float64(te._B_perp), dt=Float64(te.dt)
        )
    end
end

"""
    qADV.evolve!(state::CuVector, te::GPUThresholdTrotterEvolution; trotter_steps) -> CuVector

GPU in-place Trotter evolution with threshold (binary) Z-phase.
Same Trotter algorithm as GPUExactTrotterEvolution, but Z-phase uses
fused threshold kernel instead of pre-computed phase array.
"""
function qADV.evolve!(
    state::CuVector{Complex{T}},
    te::GPUThresholdTrotterEvolution{T};
    trotter_steps::Int = 10
) where T<:AbstractFloat
    grid_size = cld(te.N, TROTTER_BLOCK_SIZE)

    # Initial Z_half
    @cuda threads=TROTTER_BLOCK_SIZE blocks=grid_size apply_z_phase_threshold_kernel!(
        state, te.Ez_gpu, te.E0, te.phase_good_half, te.N)

    for step in 1:trotter_steps
        fwht_with_norm!(state, te.fwht_norm)
        fwht_with_x_phase_and_norm!(state, te.factor_x, te.n_qubits, te.fwht_norm)

        if step < trotter_steps
            @cuda threads=TROTTER_BLOCK_SIZE blocks=grid_size apply_z_phase_threshold_squared_kernel!(
                state, te.Ez_gpu, te.E0, te.phase_good_full, te.N)
        else
            @cuda threads=TROTTER_BLOCK_SIZE blocks=grid_size apply_z_phase_threshold_kernel!(
                state, te.Ez_gpu, te.E0, te.phase_good_half, te.N)
        end
    end

    state
end

"""
    qADV.evolve(te::GPUThresholdTrotterEvolution, initial_state; trotter_steps) -> CuVector

Convenience: allocate state from initial index (0-indexed) and evolve.
"""
function qADV.evolve(
    te::GPUThresholdTrotterEvolution{T},
    initial_state::Int;
    trotter_steps::Int = 100
) where T<:AbstractFloat
    0 <= initial_state < te.N || error("initial_state $initial_state out of range [0, $(te.N))")
    state = CUDA.zeros(Complex{T}, te.N)
    CUDA.@allowscalar state[initial_state + 1] = Complex{T}(one(T))
    qADV.evolve!(state, te; trotter_steps=trotter_steps)
end

get_a_z(te::GPUThresholdTrotterEvolution{T}) where T = te.a_z
get_a_x(te::GPUThresholdTrotterEvolution{T}) where T = te.a_x
compute_alpha(te::GPUThresholdTrotterEvolution{T}) where T = te.a_z
get_dt(te::GPUThresholdTrotterEvolution{T}) where T = te.dt
