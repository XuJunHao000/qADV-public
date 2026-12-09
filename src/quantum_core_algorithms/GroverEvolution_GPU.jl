# GroverEvolution_GPU.jl
# GPU-accelerated discrete Grover search (CUDA kernels).
#
# Each Grover iteration = oracle phase flip + diffusion (reflect about uniform |s⟩).
# On GPU this is two O(N) kernels: a simple diagonal mark-flip and a
# mean-subtracted reflection (sum reduction + scaled subtraction).
#
# Used by: IQAE state_vector mode on GPU backend.
#
# This file is included by ext/qADVCUDAExt.jl when CUDA is loaded.

const GROVER_GPU_BLOCK = 256

#==============================================================================#
# CUDA Kernels
#==============================================================================#

"""
Apply oracle: state[i] *= -1 if Ez[i] ≤ E0, else unchanged.
"""
function grover_oracle_kernel!(state::CuDeviceVector{Complex{T}}, Ez::CuDeviceVector{Float64},
                                E0::Float64, N::Int) where {T<:AbstractFloat}
    idx = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    if idx <= N
        if Ez[idx] <= E0
            state[idx] = -state[idx]
        end
    end
    return nothing
end

"""
Apply Grover diffusion: state[i] ← 2·mean - state[i],
where mean = (1/N)·Σ state[j]. Two-pass on host side.
"""
function grover_diffusion_kernel!(state::CuDeviceVector{Complex{T}}, two_mean::Complex{T},
                                   N::Int) where {T<:AbstractFloat}
    idx = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    if idx <= N
        state[idx] = two_mean - state[idx]
    end
    return nothing
end

"""
Initialize state to uniform: state[i] = 1/√N for all i.
"""
function grover_init_uniform_kernel!(state::CuDeviceVector{Complex{T}},
                                      amp::Complex{T}, N::Int) where {T<:AbstractFloat}
    idx = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    if idx <= N
        state[idx] = amp
    end
    return nothing
end

#==============================================================================#
# GPUGroverEvolution
#==============================================================================#

"""
    GPUGroverEvolution{T}

GPU-side Grover handle. Stores the energy landscape and threshold on the device,
plus a precomputed mask for O(1) access in iteration kernels.

T ∈ {Float32, Float64} chooses state-vector precision.
"""
mutable struct GPUGroverEvolution{T<:AbstractFloat}
    n_qubits::Int
    N::Int
    Ez::CuVector{Float64}
    E0::Float64
    count_marked::Int
end

function GPUGroverEvolution(n_qubits::Int, Ez::Vector{Float64}, E0::Real;
                            precision::Type{T}=Float64) where {T<:AbstractFloat}
    N = 1 << n_qubits
    length(Ez) == N || throw(DimensionMismatch(
        "Ez length $(length(Ez)) != 2^$n_qubits = $N"))
    Ez_gpu = CuVector{Float64}(Ez)
    count_marked = count(e -> e <= Float64(E0), Ez)
    GPUGroverEvolution{T}(n_qubits, N, Ez_gpu, Float64(E0), count_marked)
end

"""
    grover_iterate_gpu!(state::CuVector{Complex{T}}, ge::GPUGroverEvolution{T}; iterations)

Apply `iterations` Grover rounds to `state` in-place on GPU.
"""
function grover_iterate_gpu!(
    state::CuVector{Complex{T}},
    ge::GPUGroverEvolution{T};
    iterations::Int,
) where {T<:AbstractFloat}
    length(state) == ge.N || throw(DimensionMismatch(
        "state length $(length(state)) != $(ge.N)"))
    iterations >= 0 || throw(ArgumentError("iterations must be >= 0"))
    iterations == 0 && return state

    N = ge.N
    blocks = cld(N, GROVER_GPU_BLOCK)
    for _ in 1:iterations
        # Step 1: oracle phase flip
        @cuda threads=GROVER_GPU_BLOCK blocks=blocks grover_oracle_kernel!(
            state, ge.Ez, ge.E0, N)
        # Step 2: diffusion — compute sum then state[i] = 2·mean - state[i]
        s = sum(state)                       # CUDA.jl scalar reduction (Complex{T})
        two_mean = 2 * s / N
        @cuda threads=GROVER_GPU_BLOCK blocks=blocks grover_diffusion_kernel!(
            state, two_mean, N)
    end
    state
end

"""
    grover_search_gpu(ge::GPUGroverEvolution; iterations) -> CuVector{Complex{T}}

Build uniform initial state on GPU and apply `iterations` Grover rounds.
"""
function grover_search_gpu(ge::GPUGroverEvolution{T}; iterations::Int) where {T<:AbstractFloat}
    state = CUDA.zeros(Complex{T}, ge.N)
    amp = Complex{T}(1 / sqrt(Float64(ge.N)))
    @cuda threads=GROVER_GPU_BLOCK blocks=cld(ge.N, GROVER_GPU_BLOCK) grover_init_uniform_kernel!(
        state, amp, ge.N)
    iterations > 0 && grover_iterate_gpu!(state, ge; iterations=iterations)
    state
end

#==============================================================================#
# IQAE GPU integration — override CPU stubs
#==============================================================================#

# Init hook: constructor calls this when backend=:gpu.
function qADV._iqae_init_gpu_context(
    n_qubits::Int,
    Ez::Vector{Float64},
    threshold::Float64,
    precision::Type{<:AbstractFloat},
)
    # Edge cases r=0 or r=N: GPU handle built but grover_iterate will work (trivially).
    GPUGroverEvolution(n_qubits, Ez, threshold; precision=precision)
end

"""
Run Grover Q^k on uniform |s⟩ and sample n_shots measurements of the resulting
state. Counts how many samples land in `iqae.marked_indices`.

Uses the two-stage hierarchical sampler `qADV.sample(::CuVector, n)`
(defined by ExactTrotter_GPU.jl and proven at n=31). State stays on device;
no host copy of the full probability vector — essential at n ≥ 24 where that
copy would be multi-GB.
"""
function _iqae_sample_good_count_gpu(
    iqae::IterativeQuantumAmplitudeEstimation,
    k::Int,
    n_shots::Int,
)::Int
    ge_gpu = iqae.ge_gpu_ctx
    state = grover_search_gpu(ge_gpu; iterations=k)
    samples = qADV.sample(state, n_shots; rng=iqae.rng)  # two-stage GPU sampler
    # Direct Ez check — no marked_indices vector (would be 4 GB at n=30, r~N/2).
    count(s -> iqae.Ez[s + 1] <= iqae.threshold, samples)
end

# Override the CPU-only stub defined in IQAE.jl
function qADV._sample_good_count_gpu(
    iqae::IterativeQuantumAmplitudeEstimation,
    k::Int,
    n_shots::Int,
)
    _iqae_sample_good_count_gpu(iqae, k, n_shots)
end
