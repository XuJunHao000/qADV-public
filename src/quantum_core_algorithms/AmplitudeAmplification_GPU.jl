# AmplitudeAmplification_GPU.jl
# GPU-accelerated AA (Brassard et al. 2002) with generic prepared state |ψ⟩.
#
# Q = (2|ψ⟩⟨ψ| - I) · S_χ
#
# Each Q application is:
#   1. Oracle phase flip on marked states.
#   2. Reflection about |ψ⟩: state ← 2·⟨ψ|state⟩·ψ - state
#      (computed as inner product on device + scaled AXPY).
#
# This file is included by ext/qADVCUDAExt.jl when CUDA is loaded.

using LinearAlgebra: dot

const AA_GPU_BLOCK = 256

#==============================================================================#
# CUDA Kernels
#==============================================================================#

"""
Apply oracle S_χ: state[i] *= -1 if marked_mask[i], else unchanged.
marked_mask is a dense Bool/UInt8 vector of length N (true/1 = marked).
"""
function aa_oracle_kernel!(state::CuDeviceVector{Complex{T}},
                            mask::CuDeviceVector{UInt8}, N::Int) where {T<:AbstractFloat}
    idx = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    if idx <= N
        if mask[idx] != UInt8(0)
            state[idx] = -state[idx]
        end
    end
    return nothing
end

"""
Apply generic-|ψ⟩ reflection: state[i] ← 2·⟨ψ|state⟩·ψ[i] - state[i]
Takes two_amp = 2·⟨ψ|state⟩ as precomputed scalar (ComplexF64 → Complex{T}).
"""
function aa_reflect_kernel!(state::CuDeviceVector{Complex{T}},
                             psi::CuDeviceVector{Complex{T}},
                             two_amp::Complex{T}, N::Int) where {T<:AbstractFloat}
    idx = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    if idx <= N
        state[idx] = two_amp * psi[idx] - state[idx]
    end
    return nothing
end

#==============================================================================#
# GPUAmplitudeAmplification
#==============================================================================#

"""
    GPUAmplitudeAmplification{T}

GPU-side AA handle. `psi` is the prepared |ψ⟩ on device; `marked_mask` is
a dense 0/1 byte vector (length N) used by the oracle kernel.
"""
mutable struct GPUAmplitudeAmplification{T<:AbstractFloat}
    n_qubits::Int
    N::Int
    psi::CuVector{Complex{T}}
    marked_mask::CuVector{UInt8}
    r::Int
end

function GPUAmplitudeAmplification(
    psi_host::Vector{ComplexF64},
    marked_indices::Vector{Int};
    precision::Type{T}=Float64,
) where {T<:AbstractFloat}
    N = length(psi_host)
    psi_gpu = CuVector{Complex{T}}(Complex{T}.(psi_host))

    mask = zeros(UInt8, N)
    for idx in marked_indices
        mask[idx + 1] = 0x01
    end
    mask_gpu = CuVector{UInt8}(mask)

    GPUAmplitudeAmplification{T}(
        Int(log2(N)), N, psi_gpu, mask_gpu, length(marked_indices)
    )
end

"""
    aa_iterate_gpu!(state, aa_gpu; iterations) -> state

Apply `iterations` AA rounds on GPU in-place.
"""
function aa_iterate_gpu!(
    state::CuVector{Complex{T}},
    aa_gpu::GPUAmplitudeAmplification{T};
    iterations::Int,
) where {T<:AbstractFloat}
    length(state) == aa_gpu.N || throw(DimensionMismatch(
        "state length $(length(state)) != $(aa_gpu.N)"))
    iterations >= 0 || throw(ArgumentError("iterations must be >= 0"))
    iterations == 0 && return state

    N = aa_gpu.N
    blocks = cld(N, AA_GPU_BLOCK)
    for _ in 1:iterations
        @cuda threads=AA_GPU_BLOCK blocks=blocks aa_oracle_kernel!(
            state, aa_gpu.marked_mask, N)
        # ⟨ψ|state⟩ = Σ conj(ψ_i) · state_i — CUDA.jl dot
        a = dot(aa_gpu.psi, state)
        two_amp = Complex{T}(2 * a)
        @cuda threads=AA_GPU_BLOCK blocks=blocks aa_reflect_kernel!(
            state, aa_gpu.psi, two_amp, N)
    end
    state
end

"""
    aa_search_gpu(aa_gpu; iterations) -> CuVector{Complex{T}}

Initialize `state = ψ` on device and apply `iterations` Q rounds.
"""
function aa_search_gpu(aa_gpu::GPUAmplitudeAmplification{T}; iterations::Int) where {T<:AbstractFloat}
    state = copy(aa_gpu.psi)
    iterations > 0 && aa_iterate_gpu!(state, aa_gpu; iterations=iterations)
    state
end

#==============================================================================#
# AA GPU integration — override CPU stub
#==============================================================================#

function qADV._aa_init_gpu_context(
    psi::Vector{ComplexF64},
    marked_indices::Vector{Int},
    precision::Type{<:AbstractFloat},
)
    GPUAmplitudeAmplification(psi, marked_indices; precision=precision)
end

"""
    aa_iterate!(state::CuVector, aa::AmplitudeAmplification; iterations)

GPU dispatch: apply Q^iterations on a device state.
"""
function qADV.aa_iterate!(
    state::CuVector{Complex{T}},
    aa::qADV.AmplitudeAmplification;
    iterations::Int,
) where {T<:AbstractFloat}
    aa.mode == :state_vector || error(
        "aa_iterate! requires mode=:state_vector, got $(aa.mode)")
    aa.backend == :gpu || error(
        "GPU aa_iterate! called on backend=:cpu instance. Construct AA with backend=:gpu.")
    aa.gpu_ctx isa GPUAmplitudeAmplification{T} || error(
        "GPU context type mismatch (expected precision T=$T)")
    aa_iterate_gpu!(state, aa.gpu_ctx; iterations=iterations)
end

"""
    aa_search_gpu(aa::AmplitudeAmplification; iterations) -> CuVector{Complex{T}}

Convenience entry point mirroring CPU `aa_search`.
"""
function qADV.aa_search_gpu(aa::qADV.AmplitudeAmplification; iterations::Int)
    aa.mode == :state_vector || error("requires mode=:state_vector")
    aa.backend == :gpu || error("requires backend=:gpu")
    aa_search_gpu(aa.gpu_ctx; iterations=iterations)
end
