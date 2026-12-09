# HyperCubeProbability_GPU.jl
# GPU-accelerated hypercube probability calculation.
# Computes entirely on GPU, no CPU download needed.
#
# This file is included by ext/qADVCUDAExt.jl when CUDA is loaded.

"""
    qADV.compute_hypercube_probability(state_gpu::CuArray, encoder, center, radius) -> Float64

GPU-optimized hypercube probability via method dispatch on CuArray.
Computes entirely on GPU, no CPU download needed.

For d=7, b=4, radius=1: processes ~2000 elements on GPU vs downloading 2GB.
"""
function qADV.compute_hypercube_probability(
    state_gpu::CuArray{<:Complex},
    encoder::qADV.ParameterEncoder,
    center::Vector{Float64},
    radius::Float64
)
    encoder.code_type == :binary || error("GPU version only supports binary encoding")

    configs = encoder.ordered_configs
    n_dims = length(configs)

    # Compute index ranges per dimension (same logic as CPU version)
    ranges = Vector{UnitRange{Int}}(undef, n_dims)
    tensor_dims = Vector{Int}(undef, n_dims)

    for d in 1:n_dims
        config = configs[d]
        lo, hi = config.range
        bits = config.bits
        n_states = 1 << bits
        tensor_dims[d] = n_states

        step = (hi - lo) / n_states

        p_min = max(lo, center[d] - radius)
        p_max = min(hi, center[d] + radius)

        if p_min > p_max
            return 0.0
        end

        if encoder.grid_alignment == :right
            k_min = ceil(Int, (p_min - lo) / step - 1.0)
            k_max = floor(Int, (p_max - lo) / step - 1.0)
        else
            k_min = ceil(Int, (p_min - lo) / step - 0.5)
            k_max = floor(Int, (p_max - lo) / step - 0.5)
        end
        k_min = max(0, k_min)
        k_max = min(n_states - 1, k_max)

        if k_min > k_max
            return 0.0
        end

        ranges[d] = (k_min + 1):(k_max + 1)
    end

    # Reshape on GPU, extract slice, compute sum entirely on GPU
    state_tensor = reshape(state_gpu, Tuple(tensor_dims))
    slice_gpu = state_tensor[ranges...]

    # sum(abs2, ...) runs entirely on GPU, returns scalar
    return Float64(sum(abs2, slice_gpu))
end
