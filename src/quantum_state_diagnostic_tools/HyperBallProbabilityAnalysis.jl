# HyperBallProbabilityAnalysis.jl
# Analysis tools for computing P_hyper_ball (probability within d-dimensional hyperball).
#
# P_hyper_ball = Σ_{z: ||x(z) - center|| ≤ R} |ψ[z]|²
#
# Methods:
# 1. Brute-force (n ≤ 25): enumerate all 2^n states
# 2. Dimension-block (any n): dimension-wise search with distance pruning
# 3. Sampling (any n): Monte Carlo estimation from bitstring samples
# 4. Box-bounds (any n): fast upper/lower bounds using hyperrectangle approximation

#==============================================================================#
# Encoding/Decoding Functions
#==============================================================================#

"""
    gray_to_binary(gray::Int, bits::Int) -> Int

Convert Gray code to binary integer.
"""
function gray_to_binary(gray::Int, bits::Int)::Int
    binary = gray
    shift = 1
    while shift < bits
        binary = binary ⊻ (binary >> shift)
        shift <<= 1
    end
    binary
end

"""
    binary_to_gray(binary::Int) -> Int

Convert binary to Gray code.
"""
binary_to_gray(binary::Int)::Int = binary ⊻ (binary >> 1)

"""
    decode_bitstring(z::Int, d::Int, b::Int; domain=(-4.0, 4.0)) -> Vector{Float64}

Decode bitstring to physical coordinates using Gray code.
Matches Python ParameterEncoder convention.

# Arguments
- `z`: Bitstring as integer (LSB convention)
- `d`: Number of dimensions
- `b`: Bits per dimension
- `domain`: Physical coordinate range

# Returns
- Vector of d physical coordinates
"""
function decode_bitstring(z::Int, d::Int, b::Int;
                          domain::Tuple{Float64,Float64}=(-4.0, 4.0))::Vector{Float64}
    lo, hi = domain
    n_grid = 1 << b
    coords = zeros(Float64, d)

    for dim in 1:d
        # Extract bits for this dimension
        offset = (dim - 1) * b
        val = (z >> offset) & (n_grid - 1)

        # Gray decode
        val = gray_to_binary(val, b)

        # Map to physical coordinate (half-open interval)
        coords[dim] = lo + (hi - lo) * (val + 1) / n_grid
    end

    coords
end

"""
    encode_physical(x::Vector{Float64}, d::Int, b::Int; domain=(-4.0, 4.0)) -> Int

Encode physical coordinates to bitstring using Gray code.
"""
function encode_physical(x::Vector{Float64}, d::Int, b::Int;
                         domain::Tuple{Float64,Float64}=(-4.0, 4.0))::Int
    lo, hi = domain
    n_grid = 1 << b
    z = 0

    for dim in 1:d
        # Physical to grid index
        val = round(Int, (x[dim] - lo) / (hi - lo) * n_grid) - 1
        val = clamp(val, 0, n_grid - 1)

        # Binary to Gray
        gray_val = binary_to_gray(val)

        # Pack into bitstring
        z |= gray_val << ((dim - 1) * b)
    end

    z
end

#==============================================================================#
# P_hyper_ball Computation: Brute Force (n ≤ 25)
#==============================================================================#

"""
    compute_p_hyper_ball_bruteforce(state::AbstractVector{<:Complex}, d::Int, b::Int,
                                    center::Vector{Float64}, R::Float64;
                                    domain=(-4.0, 4.0)) -> Float64

Compute P_hyper_ball by enumerating all 2^n states.
Only feasible for n ≤ 25.

# Arguments
- `state`: State vector of length 2^n (complex amplitudes)
- `d`: Number of dimensions
- `b`: Bits per dimension (n = d * b)
- `center`: Center of hyperball in physical coordinates
- `R`: Radius of hyperball
- `domain`: Physical coordinate range

# Returns
- P_hyper_ball: exact probability within sphere
"""
function compute_p_hyper_ball_bruteforce(state::AbstractVector{<:Complex}, d::Int, b::Int,
                                         center::Vector{Float64}, R::Float64;
                                         domain::Tuple{Float64,Float64}=(-4.0, 4.0))::Float64
    N = length(state)
    n = trailing_zeros(N)
    N == (1 << n) || error("State vector length must be power of 2")
    n > 25 && error("Brute force only for n ≤ 25. Use sampling method for larger systems.")
    n == d * b || error("State vector length 2^$n doesn't match d=$d, b=$b (expected 2^$(d*b))")

    R_sq = R * R
    p_ball = 0.0

    for z in 0:(N - 1)
        prob = abs2(state[z + 1])

        # Skip negligible probabilities
        if prob < 1e-16
            continue
        end

        x = decode_bitstring(z, d, b; domain=domain)
        dist_sq = sum((x[i] - center[i])^2 for i in 1:d)

        if dist_sq <= R_sq
            p_ball += prob
        end
    end

    p_ball
end

#==============================================================================#
# P_hyper_ball Computation: Dimension-Block Search with Pruning
#==============================================================================#

"""
    DimensionBlockCache

Precomputed data for dimension-block P_hyper_ball computation.

# Fields
- `d::Int`: Number of dimensions
- `b::Int`: Bits per dimension
- `n_grid::Int`: Grid points per dimension (2^b)
- `dist_sq::Vector{Vector{Float64}}`: dist_sq[dim][gray_val+1] = squared distance to center
- `min_dist_sq::Vector{Float64}`: Minimum squared distance for each dimension
- `min_suffix::Vector{Float64}`: min_suffix[dim] = sum of min_dist_sq[dim:d]
- `allowed::Vector{Vector{Int}}`: Gray values with single-dim distance ≤ R
- `marginal_prob::Vector{Vector{Float64}}`: Marginal probability for each dimension/value
"""
struct DimensionBlockCache
    d::Int
    b::Int
    n_grid::Int
    dist_sq::Vector{Vector{Float64}}
    min_dist_sq::Vector{Float64}
    min_suffix::Vector{Float64}
    allowed::Vector{Vector{Int}}
    marginal_prob::Vector{Vector{Float64}}
end

"""
    _precompute_dimension_blocks(state, d, b, center, R; domain) -> DimensionBlockCache

Precompute distance tables, allowed values, and marginal probabilities for dimension-block search.
"""
function _precompute_dimension_blocks(state::AbstractVector{<:Complex}, d::Int, b::Int,
                                      center::Vector{Float64}, R::Float64;
                                      domain::Tuple{Float64,Float64}=(-4.0, 4.0))::DimensionBlockCache
    lo, hi = domain
    n_grid = 1 << b
    R_sq = R * R
    N = length(state)

    # Precompute probability vector (avoid repeated abs2 calls)
    probs = abs2.(state)

    dist_sq = Vector{Vector{Float64}}(undef, d)
    min_dist_sq = Vector{Float64}(undef, d)
    allowed = Vector{Vector{Int}}(undef, d)
    marginal_prob = Vector{Vector{Float64}}(undef, d)

    for dim_idx in 1:d
        # Distance table for this dimension
        dist_sq[dim_idx] = Vector{Float64}(undef, n_grid)

        for gray_val in 0:(n_grid - 1)
            binary_val = gray_to_binary(gray_val, b)
            coord = lo + (binary_val + 1) / n_grid * (hi - lo)
            delta = coord - center[dim_idx]
            dist_sq[dim_idx][gray_val + 1] = delta * delta
        end

        # Minimum distance for pruning
        min_dist_sq[dim_idx] = minimum(dist_sq[dim_idx])

        # Allowed gray values (single-dim distance ≤ R)
        allowed[dim_idx] = [g for g in 0:(n_grid - 1) if dist_sq[dim_idx][g + 1] <= R_sq]

        # Marginal probability: P(dim_idx has value gray_val) = Σ_{other dims} |ψ|²
        # This allows skipping branches with zero probability
        marginal_prob[dim_idx] = zeros(Float64, n_grid)
        bit_offset = (dim_idx - 1) * b
        mask = n_grid - 1

        for z in 0:(N - 1)
            gray_val = (z >> bit_offset) & mask
            marginal_prob[dim_idx][gray_val + 1] += probs[z + 1]
        end
    end

    # Suffix sums of minimum distances for pruning
    min_suffix = Vector{Float64}(undef, d + 1)
    min_suffix[d + 1] = 0.0
    for dim_idx in d:-1:1
        min_suffix[dim_idx] = min_suffix[dim_idx + 1] + min_dist_sq[dim_idx]
    end

    DimensionBlockCache(d, b, n_grid, dist_sq, min_dist_sq, min_suffix, allowed, marginal_prob)
end

"""
    compute_p_hyper_ball_dimension_block(state::AbstractVector{<:Complex}, d::Int, b::Int,
                                         center::Vector{Float64}, R::Float64;
                                         domain=(-4.0, 4.0), prob_threshold=1e-16) -> Float64

Compute P_hyper_ball using dimension-block search with distance pruning.

This method is more efficient than brute-force when:
- The hyperball covers a small fraction of the space
- The state has structure (not uniform distribution)

# Algorithm
1. Precompute: distance table, minimum distances per dimension, marginal probabilities
2. Search: recursive dimension-by-dimension enumeration with pruning:
   - Skip gray_val if single-dim distance > R
   - Skip gray_val if marginal_prob ≈ 0
   - Prune branch if current_dist + min_suffix[dim+1] > R²

# Arguments
- `state`: State vector of length 2^n
- `d`: Number of dimensions
- `b`: Bits per dimension (n = d * b)
- `center`: Center of hyperball in physical coordinates
- `R`: Radius of hyperball
- `domain`: Physical coordinate range
- `prob_threshold`: Skip values with marginal probability below this

# Returns
- P_hyper_ball: exact probability within sphere
"""
function compute_p_hyper_ball_dimension_block(state::AbstractVector{<:Complex}, d::Int, b::Int,
                                              center::Vector{Float64}, R::Float64;
                                              domain::Tuple{Float64,Float64}=(-4.0, 4.0),
                                              prob_threshold::Float64=1e-16)::Float64
    N = length(state)
    n = trailing_zeros(N)
    N == (1 << n) || error("State vector length must be power of 2")
    n == d * b || error("State vector length 2^$n doesn't match d=$d, b=$b (expected 2^$(d*b))")

    R_sq = R * R

    # Precompute
    cache = _precompute_dimension_blocks(state, d, b, center, R; domain=domain)

    # Precompute probability vector
    probs = abs2.(state)

    # Stack-based search: (dim_idx, partial_z, current_dist_sq)
    # partial_z accumulates the bitstring as we fix each dimension
    stack = [(1, 0, 0.0)]
    P_total = 0.0

    while !isempty(stack)
        dim_idx, partial_z, current_dist_sq = pop!(stack)

        for gray_val in cache.allowed[dim_idx]
            # Skip if marginal probability is negligible
            if cache.marginal_prob[dim_idx][gray_val + 1] < prob_threshold
                continue
            end

            new_dist_sq = current_dist_sq + cache.dist_sq[dim_idx][gray_val + 1]

            # Pruning: if best possible remaining distance exceeds R², skip
            if new_dist_sq + cache.min_suffix[dim_idx + 1] > R_sq
                continue
            end

            # Update partial bitstring
            new_partial_z = partial_z | (gray_val << ((dim_idx - 1) * cache.b))

            if dim_idx == d
                # All dimensions fixed, check final distance and accumulate
                if new_dist_sq <= R_sq
                    P_total += probs[new_partial_z + 1]
                end
            else
                push!(stack, (dim_idx + 1, new_partial_z, new_dist_sq))
            end
        end
    end

    P_total
end

#==============================================================================#
# P_hyper_ball Computation: Sampling (any n)
#==============================================================================#

"""
    compute_p_hyper_ball_sampling(samples::Vector{Int}, d::Int, b::Int,
                                  center::Vector{Float64}, R::Float64;
                                  domain=(-4.0, 4.0)) -> Float64

Estimate P_hyper_ball from bitstring samples.

# Arguments
- `samples`: Vector of sampled bitstrings (as integers)
- `d`: Number of dimensions
- `b`: Bits per dimension
- `center`: Center of hyperball
- `R`: Radius of hyperball
- `domain`: Physical coordinate range

# Returns
- Estimated P_hyper_ball = (count within sphere) / (total samples)
"""
function compute_p_hyper_ball_sampling(samples::Vector{Int}, d::Int, b::Int,
                                       center::Vector{Float64}, R::Float64;
                                       domain::Tuple{Float64,Float64}=(-4.0, 4.0))::Float64
    R_sq = R * R
    n_inside = count(samples) do z
        x = decode_bitstring(z, d, b; domain=domain)
        sum((x[i] - center[i])^2 for i in 1:d) <= R_sq
    end
    n_inside / length(samples)
end

#==============================================================================#
# P_hyper_ball Computation: Box Bounds (any n)
#==============================================================================#

"""
    compute_p_hyper_ball_box_bounds(state::AbstractVector{<:Complex}, d::Int, b::Int,
                                    center::Vector{Float64}, R::Float64;
                                    domain=(-4.0, 4.0)) -> Tuple{Float64, Float64}

Compute fast upper/lower bounds for P_hyper_ball using hyperrectangle approximation.

The bounding box is the smallest axis-aligned hyperrectangle containing the hyperball.
- Lower bound: probability of states whose grid cells are entirely inside the ball
- Upper bound: probability of states whose grid cells intersect the ball

# Arguments
- `state`: State vector of length 2^n
- `d`: Number of dimensions
- `b`: Bits per dimension
- `center`: Center of hyperball
- `R`: Radius of hyperball
- `domain`: Physical coordinate range

# Returns
- `(lower_bound, upper_bound)`: Bounds on P_hyper_ball
"""
function compute_p_hyper_ball_box_bounds(state::AbstractVector{<:Complex}, d::Int, b::Int,
                                         center::Vector{Float64}, R::Float64;
                                         domain::Tuple{Float64,Float64}=(-4.0, 4.0))::Tuple{Float64, Float64}
    N = length(state)
    n = trailing_zeros(N)
    N == (1 << n) || error("State vector length must be power of 2")
    n == d * b || error("State vector length 2^$n doesn't match d=$d, b=$b")

    lo, hi = domain
    n_grid = 1 << b
    cell_size = (hi - lo) / n_grid
    cell_diagonal = cell_size * sqrt(d)  # Diagonal of a grid cell

    R_sq = R * R
    R_inner_sq = max(0.0, R - cell_diagonal)^2  # Inner radius for lower bound
    R_outer_sq = (R + cell_diagonal)^2          # Outer radius for upper bound

    p_lower = 0.0
    p_upper = 0.0

    for z in 0:(N - 1)
        prob = abs2(state[z + 1])

        if prob < 1e-16
            continue
        end

        x = decode_bitstring(z, d, b; domain=domain)
        dist_sq = sum((x[i] - center[i])^2 for i in 1:d)

        # Cell center within inner radius -> definitely inside
        if dist_sq <= R_inner_sq
            p_lower += prob
            p_upper += prob
        # Cell center within outer radius -> possibly inside
        elseif dist_sq <= R_outer_sq
            p_upper += prob
        end
    end

    (p_lower, p_upper)
end

"""
    verify_hyper_ball_bounds(state::AbstractVector{<:Complex}, d::Int, b::Int,
                             center::Vector{Float64}, R::Float64;
                             domain=(-4.0, 4.0)) -> NamedTuple

Compute and verify P_hyper_ball using multiple methods.

# Returns
NamedTuple with fields:
- `exact`: Exact P_hyper_ball (brute force)
- `lower_bound`: Lower bound from box method
- `upper_bound`: Upper bound from box method
- `bounds_valid`: Whether lower ≤ exact ≤ upper
"""
function verify_hyper_ball_bounds(state::AbstractVector{<:Complex}, d::Int, b::Int,
                                  center::Vector{Float64}, R::Float64;
                                  domain::Tuple{Float64,Float64}=(-4.0, 4.0))
    exact = compute_p_hyper_ball_bruteforce(state, d, b, center, R; domain=domain)
    lower, upper = compute_p_hyper_ball_box_bounds(state, d, b, center, R; domain=domain)

    (
        exact = exact,
        lower_bound = lower,
        upper_bound = upper,
        bounds_valid = (lower <= exact + 1e-10) && (exact <= upper + 1e-10)
    )
end
