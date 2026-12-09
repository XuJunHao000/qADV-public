"""
Breakpoint classifier using qADV.ParameterEncoder.

Classifies quantum states by:
1. Decoding state_index to coordinate using ParameterEncoder
2. Finding which region the coordinate falls into based on breakpoints
"""



"""
    create_breakpoint_classifier(breakpoints, domain, bits_per_dim; encoding_type="gray")

Create breakpoint-based classifier.

Classifies quantum states by:
1. Decoding state_index to coordinate using qADV.ParameterEncoder
2. Finding which region the coordinate falls into based on breakpoints

# Arguments
- `breakpoints`: Vector of n-1 breakpoints (defines n regions)
- `domain`: Parameter domain (min, max)
- `bits_per_dim`: Number of bits per dimension for encoding
- `encoding_type`: Encoding scheme ("gray" or "binary")

# Returns
- Tuple `(classifier_func, encoder)`:
  - classifier: Function mapping state_index (Int) -> class_label (Int)
  - encoder: ParameterEncoder instance

# Examples
```julia
breakpoints = [-1.0, 0.0, 1.0]  # 4 regions
classifier, encoder = create_breakpoint_classifier(
    breakpoints,
    (-2.0, 2.0),
    10;
    encoding_type="gray"
)
# States are classified based on decoded coordinate
```
"""
function create_breakpoint_classifier(
    breakpoints::AbstractVector{<:Real},
    domain::Tuple{Real, Real},
    bits_per_dim::Integer;
    encoding_type::String = "gray"
)
    # Create encoder
    param_config = ParamConfig(
        name = "param_0",
        range = (Float64(domain[1]), Float64(domain[2])),
        bits = bits_per_dim
    )
    encoder = ParameterEncoder([param_config]; code_type = Symbol(encoding_type))

    # Sort breakpoints for binary search
    sorted_bp = sort(collect(Float64.(breakpoints)))

    function classifier(state_index::Integer)::Int
        # Decode to coordinate (returns a vector, take first element)
        coords = decode(encoder, state_index)
        coord = coords[1]

        # Find class by comparing to breakpoints
        for (i, bp) in enumerate(sorted_bp)
            if coord < bp
                return i - 1  # 0-indexed class
            end
        end
        return length(sorted_bp)  # Last class
    end

    return (classifier, encoder)
end


"""
    create_virtual_breakpoint_config(energy_vector, n_classes, n_qubits)

Create virtual breakpoint configuration that emulates bitcount classifier.

KEY INNOVATION: Maps bitcount classifier to virtual piecewise constant function!

This allows visualization code to show step-like energy landscape for
bitcount classifier. The trick:
1. Sort states by bitcount class (virtual reordering)
2. Define breakpoints at class boundaries in sorted space
3. Energy function maps virtual_coord -> bitcount -> energy
4. Result: Perfect step-like visualization!

# Arguments
- `energy_vector`: Energy values for each class (Vector of n_classes)
- `n_classes`: Number of classes
- `n_qubits`: Number of qubits (determines state space size = 2^n_qubits)

# Returns
- Dict with keys:
  - `breakpoints`: Virtual breakpoints at class boundaries
  - `domain`: Virtual domain (0, n_states)
  - `values`: Energy values (for reference)
  - `state_mapping`: sorted_position -> original_state_index
  - `inverse_mapping`: Dict{original_state_index => sorted_position}
  - `energy_func`: Energy function for virtual coordinate space
  - `n_qubits`, `n_classes`, `type`
"""
function create_virtual_breakpoint_config(
    energy_vector::AbstractVector{<:Real},
    n_classes::Integer,
    n_qubits::Integer
)
    n_states = 1 << n_qubits
    classifier = create_bitcount_classifier(n_classes)

    # Sort states by class (creates virtual ordering)
    # This groups all states of class 0, then class 1, etc.
    states_with_class = [(s, classifier(s)) for s in 0:(n_states - 1)]
    sort!(states_with_class, by = x -> x[2])

    # State mapping: virtual_position (1-based) -> original_state_index
    state_mapping = [x[1] for x in states_with_class]

    # Inverse mapping: original_state_index -> virtual_position (1-based)
    inverse_mapping = Dict{Int, Int}()
    for (pos, orig) in enumerate(state_mapping)
        inverse_mapping[orig] = pos
    end

    # Count states per class (for breakpoint generation)
    class_counts = zeros(Int, n_classes)
    for (_, cls) in states_with_class
        class_counts[cls + 1] += 1  # Julia is 1-indexed
    end

    # Generate virtual breakpoints at class boundaries
    # Breakpoints separate consecutive classes in the virtual space
    breakpoints = Float64[]
    cumsum = 0
    for i in 1:(n_classes - 1)
        cumsum += class_counts[i]
        push!(breakpoints, Float64(cumsum))
    end

    # Virtual domain spans [0, n_states]
    domain = (0.0, Float64(n_states))

    # Energy function working in virtual coordinate space
    function energy_func(virtual_coord::Real)::Float64
        # Quantize to integer position (1-based index in Julia)
        pos = clamp(round(Int, virtual_coord), 1, n_states)

        # Map to original state index
        original_state = state_mapping[pos]

        # Classify using bitcount
        cls = classifier(original_state)

        # Return energy for this class
        return energy_vector[cls + 1]  # Julia is 1-indexed
    end

    return Dict{String, Any}(
        "breakpoints" => breakpoints,
        "domain" => domain,
        "values" => collect(Float64.(energy_vector)),
        "state_mapping" => state_mapping,
        "inverse_mapping" => inverse_mapping,
        "energy_func" => energy_func,
        "n_qubits" => n_qubits,
        "n_classes" => n_classes,
        "type" => "virtual_bitcount"
    )
end
