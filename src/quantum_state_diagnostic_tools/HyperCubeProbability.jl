# src/quantum_core_algorithms/HyperCubeProbability.jl

using Base.Threads: @threads, nthreads, threadid

"""
    compute_hypercube_probability(state::Vector{ComplexF64}, encoder::ParameterEncoder, center::Vector{Float64}, radius::Float64)

High-performance calculation of probability mass within an L_inf hypercube.

# Algorithm
Uses a "Construction Method" via Cartesian products of valid bit-patterns per dimension.
- Complexity: O(V/T + D*2^B) where V is volume of hypercube, T is threads, B is bits/dim.
- Speedup: Exponential vs brute force for small/medium sub-regions.
- Parallelism: Threaded over the highest-order dimension to maximize memory locality and minimize false sharing.

# Arguments
- `state`: Quantum state vector (2^N).
- `encoder`: ParameterEncoder containing geometry info.
- `center`: Target center point [p1, p2, ...]. Must match `encoder.encoding_order`.
- `radius`: Chebyshev (L_inf) radius.

# Returns
- `Float64`: Sum of probabilities sum(|ψ_i|²).
"""
function compute_hypercube_probability(
    state::Vector{ComplexF64},
    encoder::ParameterEncoder,
    center::Vector{Float64},
    radius::Float64
)
    # 1. Setup and Validations
    configs = encoder.ordered_configs
    n_dims = length(configs)
    if length(center) != n_dims
        throw(DimensionMismatch("Center vector length $(length(center)) does not match encoder dimensions $n_dims"))
    end
    if radius < 0.0
        error("radius must be non-negative")
    end
    if length(state) != encoder.total_size
        throw(DimensionMismatch("State length $(length(state)) does not match encoder size $(encoder.total_size)"))
    end

    # Fast path: binary encoding with uniform bits per dimension
    if encoder.code_type == :binary
        return _compute_hypercube_prob_binary_fast(state, encoder, center, radius)
    end

    # General path for gray code
    return _compute_hypercube_prob_general(state, encoder, center, radius)
end

# Fast path for binary encoding: tensor reshape + view slicing
function _compute_hypercube_prob_binary_fast(
    state::Vector{ComplexF64},
    encoder::ParameterEncoder,
    center::Vector{Float64},
    radius::Float64
)
    configs = encoder.ordered_configs
    n_dims = length(configs)

    # Compute index ranges per dimension
    ranges = Vector{UnitRange{Int}}(undef, n_dims)
    tensor_dims = Vector{Int}(undef, n_dims)

    for d in 1:n_dims
        config = configs[d]
        lo, hi = config.range
        bits = config.bits
        n_states = 1 << bits
        tensor_dims[d] = n_states

        step = (hi - lo) / n_states
        offset_val = (encoder.grid_alignment == :right) ? 1.0 : 0.5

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

        # Julia 1-based indexing
        ranges[d] = (k_min + 1):(k_max + 1)
    end

    # Zero-allocation: reshape state directly, sum abs2 over view
    state_tensor = reshape(state, Tuple(tensor_dims))
    return sum(abs2, view(state_tensor, ranges...))
end

# General path for gray code (recursive)
function _compute_hypercube_prob_general(
    state::Vector{ComplexF64},
    encoder::ParameterEncoder,
    center::Vector{Float64},
    radius::Float64
)
    configs = encoder.ordered_configs
    n_dims = length(configs)

    valid_patterns = Vector{Vector{Int}}(undef, n_dims)

    for d in 1:n_dims
        config = configs[d]
        valid_patterns[d] = _get_valid_patterns_dim(
            config,
            center[d],
            radius,
            encoder.code_type,
            encoder.grid_alignment
        )

        if isempty(valid_patterns[d])
            return 0.0
        end
    end

    offsets = encoder.bit_offsets
    outer_dim = n_dims
    outer_patterns = valid_patterns[outer_dim]
    outer_shift = offsets[outer_dim]
    partial_sums = zeros(Float64, nthreads())

    @threads for k in 1:length(outer_patterns)
        tid = threadid()
        pat = outer_patterns[k]
        current_idx = pat << outer_shift
        @inbounds partial_sums[tid] += _recursive_sum_internal(
            state,
            valid_patterns,
            offsets,
            outer_dim - 1,
            current_idx
        )
    end

    return sum(partial_sums)
end

#==============================================================================#
# Core Recursive Logic
#==============================================================================#

function _recursive_sum_internal(
    state::Vector{ComplexF64},
    valid_patterns::Vector{Vector{Int}},
    offsets::Vector{Int},
    dim::Int,
    current_idx::Int
)
    if dim == 0
        @inbounds return abs2(state[current_idx + 1])
    end
    # Base Case: Dimension 1 (Lowest bits, Stride 1)
    # This is the "Hot Loop". It iterates adjacent memory addresses.
    if dim == 1
        patterns = valid_patterns[1]
        shift = offsets[1] # Should be 0 usually
        local_sum = 0.0
        
        # Vectorization friendly loop
        for pat in patterns
            # Final index construction
            # +1 because Julia is 1-based
            full_idx = (current_idx | (pat << shift)) + 1
            @inbounds local_sum += abs2(state[full_idx])
        end
        return local_sum
    end
    
    # Recursive Step
    patterns = valid_patterns[dim]
    shift = offsets[dim]
    local_sum = 0.0
    
    for pat in patterns
        # Combine current index with this dimension's contribution
        next_idx = current_idx | (pat << shift)
        local_sum += _recursive_sum_internal(state, valid_patterns, offsets, dim - 1, next_idx)
    end
    
    return local_sum
end

#==============================================================================#
# Discrete Grid Version
#==============================================================================#

"""
    compute_hypercube_probability_discrete(state::Vector{ComplexF64}, encoder::ParameterEncoder,
                                           center_idx::Vector{Int}, radius::Int)

Exact probability mass within an L_inf hypercube in discrete grid index space.

# Arguments
- `state`: Quantum state vector (2^N).
- `encoder`: ParameterEncoder containing geometry info.
- `center_idx`: Discrete grid indices per dimension.
- `radius`: Chebyshev (L_inf) radius in grid steps (non-negative).
"""
function compute_hypercube_probability_discrete(
    state::Vector{ComplexF64},
    encoder::ParameterEncoder,
    center_idx::Vector{Int},
    radius::Int
)
    configs = encoder.ordered_configs
    n_dims = length(configs)
    if length(center_idx) != n_dims
        throw(DimensionMismatch("Center vector length $(length(center_idx)) does not match encoder dimensions $n_dims"))
    end
    if radius < 0
        error("radius must be non-negative")
    end
    if length(state) != encoder.total_size
        throw(DimensionMismatch("State length $(length(state)) does not match encoder size $(encoder.total_size)"))
    end

    valid_patterns = Vector{Vector{Int}}(undef, n_dims)
    for d in 1:n_dims
        config = configs[d]
        valid_patterns[d] = _get_valid_patterns_dim_discrete(
            config,
            center_idx[d],
            radius,
            encoder.code_type
        )
        if isempty(valid_patterns[d])
            return 0.0
        end
    end

    offsets = encoder.bit_offsets
    outer_dim = n_dims
    outer_patterns = valid_patterns[outer_dim]
    outer_shift = offsets[outer_dim]
    partial_sums = zeros(Float64, nthreads())

    @threads for k in 1:length(outer_patterns)
        tid = threadid()
        pat = outer_patterns[k]
        current_idx = pat << outer_shift
        @inbounds partial_sums[tid] += _recursive_sum_internal(
            state,
            valid_patterns,
            offsets,
            outer_dim - 1,
            current_idx
        )
    end

    return sum(partial_sums)
end

#==============================================================================#
# Pattern Pre-calculation
#==============================================================================#

function _get_valid_patterns_dim(
    config::ParamConfig,
    center_val::Float64,
    radius::Float64,
    code_type::Symbol,
    grid_alignment::Symbol
)
    # Extract bounds
    lo, hi = config.range
    bits = config.bits
    n_states = 1 << bits
    
    # Calculate step size
    # Grid logic matches Encoding.jl
    step = (hi - lo) / n_states
    offset_val = (grid_alignment == :right) ? 1.0 : 0.5
    
    # Target physical range with auto-clipping
    p_min = max(lo, center_val - radius)
    p_max = min(hi, center_val + radius)
    if p_min > p_max
        return Int[]
    end
    
    valid_ints = Int[]

    if code_type == :binary
        if grid_alignment == :right
            k_min = ceil(Int, (p_min - lo) / step - 1.0)
            k_max = floor(Int, (p_max - lo) / step - 1.0)
        else
            k_min = ceil(Int, (p_min - lo) / step - 0.5)
            k_max = floor(Int, (p_max - lo) / step - 0.5)
        end
        k_min = max(0, k_min)
        k_max = min(n_states - 1, k_max)
        if k_min > k_max
            return Int[]
        end
        valid_ints = Vector{Int}(undef, k_max - k_min + 1)
        idx = 1
        for k in k_min:k_max
            valid_ints[idx] = k
            idx += 1
        end
        return valid_ints
    end

    sizehint!(valid_ints, max(1, n_states ÷ 4)) # Heuristic alloc
    for k in 0:(n_states - 1)
        idx = _local_gray_decode(k)
        val = lo + step * (idx + offset_val)
        if val >= p_min && val <= p_max
            push!(valid_ints, k)
        end
    end

    return valid_ints
end

function _get_valid_patterns_dim_discrete(
    config::ParamConfig,
    center_idx::Int,
    radius::Int,
    code_type::Symbol
)
    bits = config.bits
    n_states = 1 << bits

    idx_min = max(0, center_idx - radius)
    idx_max = min(n_states - 1, center_idx + radius)

    if idx_min > idx_max
        return Int[]
    end

    if code_type == :binary
        valid_ints = Vector{Int}(undef, idx_max - idx_min + 1)
        idx = 1
        for k in idx_min:idx_max
            valid_ints[idx] = k
            idx += 1
        end
        return valid_ints
    end

    valid_ints = Int[]
    sizehint!(valid_ints, max(1, idx_max - idx_min + 1))

    for k in 0:(n_states - 1)
        idx = _local_gray_decode(k)
        if idx >= idx_min && idx <= idx_max
            push!(valid_ints, k)
        end
    end

    return valid_ints
end

# Fast local implementation to avoid dependency issues if not exported
@inline function _local_gray_decode(g::Int)
    g ⊻= (g >> 1)
    g ⊻= (g >> 2)
    g ⊻= (g >> 4)
    g ⊻= (g >> 8)
    g ⊻= (g >> 16)
    g ⊻= (g >> 32) # Covers up to 64 bits
    return g
end
