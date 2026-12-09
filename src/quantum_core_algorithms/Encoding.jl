# src/Encoding.jl
# Julia implementation of Python qcore/encoding.py

"""
    ParamConfig

Type definition for parameter configuration.

# Fields
- `name::String`: Parameter name identifier
- `range::Tuple{Float64, Float64}`: (min_value, max_value) for parameter bounds
- `bits::Int`: Number of bits allocated for encoding this parameter
"""
struct ParamConfig
    name::String
    range::Tuple{Float64, Float64}
    bits::Int
end

"""
    ParameterEncoder

Universal parameter encoder supporting arbitrary dimensions and flexible encoding order.

This encoder maps continuous physical parameters to discrete quantum bit states using
configurable bit allocation and encoding schemes. It supports both binary and Gray code
encoding, with Gray code providing smoother energy landscapes for better quantum circuit
approximation performance.

# Supported Encoding Types
- `:binary`: Standard binary encoding
- `:gray`: Gray code encoding (recommended for quantum applications)

# Design Goals
- Flexible parameter configuration with independent bit allocation
- Customizable encoding order for optimal quantum circuit layout
- Efficient bit manipulation with pre-computed masks and offsets
- Gray code support for improved quantum optimization convergence

# Fields
- `param_config::Vector{ParamConfig}`: Parameter configurations
- `encoding_order::Vector{String}`: Order of parameters in bitstring
- `code_type::Symbol`: :binary or :gray
- `grid_alignment::Symbol`: :right (half-open) or :center (bin center)

# Grid Alignment
- `:right` - Half-open interval (min, max]. Grid i = lo + (i+1)*(hi-lo)/2^bits.
             Maximum value is exactly on grid, minimum is not.
- `:center` - Open interval (min, max). Grid i = lo + (i+0.5)*(hi-lo)/2^bits.
              Grid points are at bin centers, symmetric quantization error.

# Examples
```julia
config = [
    ParamConfig("amplitude", (0.0, 1.0), 4),
    ParamConfig("frequency", (1.0, 10.0), 6)
]
encoder = ParameterEncoder(config, ["amplitude", "frequency"]; code_type=:binary)
bitstring = encode(encoder, [0.5, 5.0])
params = decode(encoder, bitstring)
```

# Note
Gray code encoding is recommended for quantum MCMC applications as it provides
smoother energy transitions between adjacent parameter values, leading to better
quantum circuit approximation performance.
"""
struct ParameterEncoder
    param_config::Vector{ParamConfig}
    encoding_order::Vector{String}
    code_type::Symbol
    grid_alignment::Symbol

    # Precomputed values
    ordered_configs::Vector{ParamConfig}
    bit_offsets::Vector{Int}
    bit_masks::Vector{Int}
    total_bits::Int
    total_size::Int

    function ParameterEncoder(
        param_config::Vector{ParamConfig},
        encoding_order::Vector{String};
        code_type::Symbol = :binary,
        grid_alignment::Symbol = :right
    )
        @assert code_type in (:binary, :gray) "code_type must be :binary or :gray"
        @assert grid_alignment in (:right, :center) "grid_alignment must be :right or :center"

        # Build name -> config mapping
        name_to_config = Dict(p.name => p for p in param_config)
        ordered_configs = [name_to_config[name] for name in encoding_order]

        # Compute bit offsets and masks
        bit_offsets = Int[]
        bit_masks = Int[]
        offset = 0
        for config in ordered_configs
            push!(bit_offsets, offset)
            push!(bit_masks, (1 << config.bits) - 1)
            offset += config.bits
        end

        total_bits = offset
        total_size = 1 << total_bits

        new(param_config, encoding_order, code_type, grid_alignment,
            ordered_configs, bit_offsets, bit_masks, total_bits, total_size)
    end
end

# Convenience constructor from Dict-like configs
function ParameterEncoder(
    configs::Vector{<:AbstractDict},
    encoding_order::Vector{String};
    code_type::Symbol = :binary,
    grid_alignment::Symbol = :right
)
    param_config = [
        ParamConfig(
            String(c["name"]),
            (Float64(c["range"][1]), Float64(c["range"][2])),
            Int(c["bits"])
        )
        for c in configs
    ]
    ParameterEncoder(param_config, encoding_order; code_type, grid_alignment)
end

"""
    gray_encode(k::Int) -> Int

Convert an integer to its Gray code representation.

Gray code (also known as reflected binary code) ensures that adjacent
integers differ by exactly one bit. This property is crucial for quantum
circuit optimization where single-bit changes result in smoother energy
transitions between parameter values.

# Arguments
- `k::Int`: Non-negative integer to be encoded in Gray code.

# Returns
- `Int`: Gray code representation of the input integer.

# Notes
- Time complexity: O(log k) due to bit shift operations
- Space complexity: O(1)
- Gray code provides optimal Hamming distance properties for quantum optimization

# Examples
```julia
gray_encode(0)  # 0 -> 0 (binary: 000 -> 000)
gray_encode(1)  # 1 -> 1 (binary: 001 -> 001)
gray_encode(2)  # 2 -> 3 (binary: 010 -> 011)
gray_encode(3)  # 3 -> 2 (binary: 011 -> 010)
```
"""
function gray_encode(k::Int)::Int
    k ⊻ (k >> 1)
end

"""
    gray_decode(g::Int) -> Int

Convert a Gray code representation back to its original integer value.

This function performs the inverse operation of gray_encode, ensuring
that gray_decode(gray_encode(k)) == k for any non-negative integer k.
The decoding algorithm uses iterative XOR operations to reconstruct
the original binary representation from the Gray code.

# Arguments
- `g::Int`: Gray code representation to be decoded.

# Returns
- `Int`: Original integer value before Gray code encoding.

# Notes
- Time complexity: O(log g) due to iterative bit processing
- Space complexity: O(1)
- Guarantees perfect inverse relationship: gray_decode(gray_encode(k)) == k
- Essential for maintaining parameter precision in quantum circuit optimization

# Examples
```julia
gray_decode(0)  # 0 -> 0 (binary: 000 -> 000)
gray_decode(1)  # 1 -> 1 (binary: 001 -> 001)
gray_decode(3)  # 3 -> 2 (binary: 011 -> 010)
gray_decode(2)  # 2 -> 3 (binary: 010 -> 011)
```
"""
function gray_decode(g::Int)::Int
    b = 0
    while g != 0
        b ⊻= g
        g >>= 1
    end
    b
end

"""
    gray_decode_scalar(g::Integer) -> Integer

GPU-friendly Gray code decode using parallel prefix XOR.

Uses 6 fixed iterations to cover all 64 bits, avoiding while loops
that are inefficient in GPU kernels. Mathematically equivalent to
`gray_decode` but with constant-time execution.

# Algorithm
Gray code inverse is a prefix XOR operation. By doubling the shift
distance each iteration, we cover all bit positions in log₂(64) = 6 steps:
- Step 1: XOR with 1-bit shift (covers adjacent bits)
- Step 2: XOR with 2-bit shift (covers 2-bit distances)
- ...
- Step 6: XOR with 32-bit shift (covers up to 64 bits total)

# Arguments
- `g::Integer`: Gray code value (supports Int, Int32, etc.)

# Returns
- Original binary integer value

# Notes
- Constant time O(1) - always 6 XOR operations
- Suitable for GPU broadcasting: `gray_decode_scalar.(codes)`
- Limited to 64-bit integers (sufficient for QBridge's <64 qubit scope)
"""
function gray_decode_scalar(g::T)::T where T<:Integer
    g ⊻= (g >> 1)
    g ⊻= (g >> 2)
    g ⊻= (g >> 4)
    g ⊻= (g >> 8)
    g ⊻= (g >> 16)
    g ⊻= (g >> 32)
    return g
end

"""
    encode(encoder::ParameterEncoder, params::Vector{Float64}) -> Int

Encode physical parameters into a single integer bitstring representation.

Maps continuous parameter values to discrete bit patterns using the configured
bit allocation and encoding scheme. Parameters are automatically clipped to
their defined ranges for boundary protection.

# Arguments
- `encoder::ParameterEncoder`: The encoder instance with configuration.
- `params::Vector{Float64}`: Physical parameter values in the same order as encoding_order.
  Each value should ideally be within the corresponding range defined in param_config,
  though out-of-bounds values will be clipped.

# Returns
- `Int`: Encoded bitstring as a single integer where each parameter occupies
  its allocated bit positions according to encoding_order.

# Notes
- Out-of-bounds parameter values are automatically clipped to the valid range
- Gray code encoding (if enabled) provides single-bit transitions between
  adjacent parameter values for smoother quantum circuit optimization
- Grid alignment depends on the grid_alignment parameter:
  - `:right`: Half-open interval (min, max]
  - `:center`: Open interval (min, max), grid points at bin centers

# Examples
```julia
encoder = ParameterEncoder([
    ParamConfig("x", (0.0, 1.0), 2),
    ParamConfig("y", (0.0, 3.0), 2)
], ["x", "y"]; code_type=:binary)
# Default (right): grid points at 0.25, 0.5, 0.75, 1.0 for x
bitstring = encode(encoder, [0.5, 1.5])  # Maps to nearest grid points
```
"""
function encode(encoder::ParameterEncoder, params::Vector{Float64})::Int
    @assert length(params) == length(encoder.ordered_configs) "Parameter count mismatch"

    bitstring = 0
    for (param_val, config, offset, mask) in zip(
        params, encoder.ordered_configs, encoder.bit_offsets, encoder.bit_masks
    )
        lo, hi = config.range
        bits = config.bits

        # Clip to range
        param_val = clamp(param_val, lo, hi)

        # Compute code based on grid alignment
        if encoder.grid_alignment == :right
            # Half-open interval (min, max]
            first_grid = lo + (hi - lo) / (1 << bits)
            if param_val < (lo + first_grid) / 2
                code = 0
            else
                normalized = (param_val - lo) / (hi - lo)
                i_plus_1 = round(Int, normalized * (1 << bits))
                code = clamp(i_plus_1 - 1, 0, (1 << bits) - 1)
            end
        else  # :center
            # Open interval, grid at bin centers
            normalized = (param_val - lo) / (hi - lo)
            code = round(Int, normalized * (1 << bits) - 0.5)
            code = clamp(code, 0, (1 << bits) - 1)
        end

        # Apply Gray encoding if needed
        if encoder.code_type == :gray
            code = gray_encode(code)
        end

        # Place code in bitstring
        bitstring |= code << offset
    end

    bitstring
end

"""
    decode(encoder::ParameterEncoder, bitstring::Int) -> Vector{Float64}

Decode an integer bitstring back to physical parameter values.

Extracts parameter values from their corresponding bit positions and maps
them back to the continuous parameter space using the configured ranges
and encoding scheme.

# Arguments
- `encoder::ParameterEncoder`: The encoder instance with configuration.
- `bitstring::Int`: Encoded integer containing all parameter values in their allocated
  bit positions. Should be a non-negative integer that fits within the total bit width.

# Returns
- `Vector{Float64}`: Physical parameter values in the same order as encoding_order.
  Each value is guaranteed to be within its configured range.

# Notes
- Gray code decoding (if enabled) is automatically applied when extracting
  bit patterns before mapping to continuous values
- Parameter precision is limited by the bit allocation for each parameter
- The decoding process is the exact inverse of the encoding operation
- Grid alignment depends on the grid_alignment parameter:
  - `:right`: Half-open interval (min, max]
  - `:center`: Open interval (min, max), grid points at bin centers

# Examples
```julia
encoder = ParameterEncoder([
    ParamConfig("x", (0.0, 1.0), 2),
    ParamConfig("y", (0.0, 3.0), 2)
], ["x", "y"]; code_type=:binary)
params = decode(encoder, 0b1001)  # Binary: 10|01
# Default (right): x grid points at 0.25, 0.5, 0.75, 1.0
# Returns [0.75, 1.5] for codes [2, 1]
```
"""
function decode(encoder::ParameterEncoder, bitstring::Int)::Vector{Float64}
    params = Float64[]

    for (config, offset, mask) in zip(
        encoder.ordered_configs, encoder.bit_offsets, encoder.bit_masks
    )
        # Extract code segment
        code = (bitstring >> offset) & mask

        # Apply Gray decoding if needed
        if encoder.code_type == :gray
            code = gray_decode(code)
        end

        # Compute parameter value based on grid alignment
        lo, hi = config.range
        bits = config.bits

        if encoder.grid_alignment == :right
            # Half-open interval (min, max]
            param_val = lo + (hi - lo) * (code + 1) / (1 << bits)
        else  # :center
            # Open interval, grid at bin centers
            param_val = lo + (hi - lo) * (code + 0.5) / (1 << bits)
        end

        push!(params, param_val)
    end

    params
end

# Accessor function

"""
    n_params(encoder::ParameterEncoder) -> Int

Get the number of parameters.
"""
n_params(encoder::ParameterEncoder) = length(encoder.param_config)

#==============================================================================#
# Batch Decode (GPU-compatible)
#==============================================================================#

"""
    decode_batch(encoder::ParameterEncoder, states::AbstractVector{<:Integer}) -> Matrix{Float64}

Batch decode multiple quantum states to physical parameters.

Returns a Matrix where row i contains the decoded parameters for states[i].
Supports both CPU vectors and GPU CuArrays through Julia's broadcasting.

# Arguments
- `encoder::ParameterEncoder`: The encoder configuration
- `states::AbstractVector{<:Integer}`: Vector of quantum state indices (0-indexed)

# Returns
- `Matrix{Float64}`: Shape (n_states, n_params), each row is decoded parameters

# GPU Usage
```julia
using CUDA
states_gpu = CuArray(0:255)
params_gpu = decode_batch(encoder, states_gpu)  # Returns CuMatrix
```

# Notes
- Uses `gray_decode_scalar` for GPU-friendly Gray code decoding
- Broadcasting operations work on both CPU and GPU arrays
- For single state decode, use `decode(encoder, state)` instead
"""
function decode_batch(
    encoder::ParameterEncoder,
    states::AbstractVector{<:Integer}
)
    n_states = length(states)
    n_p = length(encoder.ordered_configs)

    # Pre-extract encoder configuration
    offsets = encoder.bit_offsets
    masks = encoder.bit_masks

    los = [c.range[1] for c in encoder.ordered_configs]
    his = [c.range[2] for c in encoder.ordered_configs]
    bits_arr = [c.bits for c in encoder.ordered_configs]

    # Compute scale for each parameter
    scales = [(hi - lo) / (1 << b) for (lo, hi, b) in zip(los, his, bits_arr)]
    grid_offset = encoder.grid_alignment == :right ? 1.0 : 0.5

    # Allocate output matrix (same array type as input for GPU compatibility)
    params = similar(states, Float64, n_states, n_p)

    # Decode each parameter column using broadcasting
    for j in 1:n_p
        # Extract bit field for this parameter
        codes = (states .>> offsets[j]) .& masks[j]

        # Apply Gray decoding if needed
        if encoder.code_type == :gray
            codes = gray_decode_scalar.(codes)
        end

        # Convert to physical values
        params[:, j] .= los[j] .+ scales[j] .* (codes .+ grid_offset)
    end

    return params
end
