"""
Energy Landscape Preset Configurations for Quantum Validation.

Provides convenience functions to generate common energy landscape patterns
for testing quantum resonance sampling behavior.

Two primary modes:
1. Detuning mode: Source and target at same energy (resonance), others high
2. Uniform spacing mode: Evenly distributed energies with target resonance
"""


"""
    create_detuning_landscape(n_classes, source_class, target_class; delta=0.0, barrier_energy=10.0) -> Vector{Float64}

Create detuning energy landscape for resonance testing.

Configuration Strategy:
    En[source_class] = 0.0                (source low energy)
    En[target_class] = delta              (target resonance when delta=0)
    En[other classes] = barrier_energy    (high energy barrier)

Physical Interpretation:
    When delta=0 (perfect resonance), quantum evolution has equal
    probability to tunnel between source and target, while transitions
    to barrier states are suppressed.

    When delta>0 (detuning), source and target are no longer degenerate,
    breaking the resonance condition.

# Arguments
- `n_classes::Int`: Total number of classes M
- `source_class::Int`: Source state class label (0 to M-1)
- `target_class::Int`: Target state class label (0 to M-1)
- `delta::Float64=0.0`: Energy detuning (offset between source and target)
- `barrier_energy::Float64=10.0`: Energy of non-resonant states

# Returns
- `Vector{Float64}`: Energy vector of length n_classes

# Example
```julia
# Perfect resonance: source class 2, target class 4
En = create_detuning_landscape(5, 2, 4; delta=0.0)
# En ≈ [10., 10., 0., 10., 0.]
#       cls0 cls1 src  cls3 tgt

# Detuning test: slight offset
En = create_detuning_landscape(5, 2, 4; delta=1.0)
# En ≈ [10., 10., 0., 10., 1.]
```
"""
function create_detuning_landscape(
    n_classes::Integer,
    source_class::Integer,
    target_class::Integer;
    delta::Real = 0.0,
    barrier_energy::Real = 10.0
)::Vector{Float64}
    # Validate inputs (0-indexed classes)
    0 <= source_class < n_classes || throw(ArgumentError(
        "source_class=$source_class out of range [0, $n_classes)"
    ))
    0 <= target_class < n_classes || throw(ArgumentError(
        "target_class=$target_class out of range [0, $n_classes)"
    ))
    source_class != target_class || throw(ArgumentError(
        "source_class and target_class cannot be the same ($source_class)"
    ))

    # Initialize all to barrier energy
    energy_vector = fill(Float64(barrier_energy), n_classes)

    # Set source and target energies (convert to 1-indexed)
    energy_vector[source_class + 1] = 0.0
    energy_vector[target_class + 1] = Float64(delta)

    return energy_vector
end


"""
    create_uniform_spacing_landscape(n_classes, source_class, target_class; delta=1.0) -> Vector{Float64}

Create uniformly spaced energy landscape with target resonance.

Configuration Strategy:
    Step 1: En[k] = k * delta  (evenly spaced energies)
    Step 2: En[target_class] = En[source_class]  (force resonance)

Physical Interpretation:
    Creates a linear energy gradient across classes, but enforces
    resonance between source and target. This tests whether quantum
    sampling can selectively tunnel to the resonant target while
    avoiding other classes with similar energy spacing.

# Arguments
- `n_classes::Int`: Total number of classes M
- `source_class::Int`: Source state class label (0 to M-1)
- `target_class::Int`: Target state class label (0 to M-1)
- `delta::Float64=1.0`: Energy spacing between adjacent classes

# Returns
- `Vector{Float64}`: Energy vector of length n_classes

# Example
```julia
# Linear gradient with resonance
En = create_uniform_spacing_landscape(5, 1, 3)
# En ≈ [0., 1., 2., 1., 4.]
#       cls0 src cls2 tgt cls4
# Note: target energy (1.0) matches source energy (1.0)
```
"""
function create_uniform_spacing_landscape(
    n_classes::Integer,
    source_class::Integer,
    target_class::Integer;
    delta::Real = 1.0
)::Vector{Float64}
    # Validate inputs
    0 <= source_class < n_classes || throw(ArgumentError(
        "source_class=$source_class out of range [0, $n_classes)"
    ))
    0 <= target_class < n_classes || throw(ArgumentError(
        "target_class=$target_class out of range [0, $n_classes)"
    ))
    source_class != target_class || throw(ArgumentError(
        "source_class and target_class cannot be the same ($source_class)"
    ))

    # Step 1: Create uniform spacing (0-indexed class -> energy)
    energy_vector = Float64.(0:(n_classes - 1)) .* Float64(delta)

    # Step 2: Force target resonance with source (1-indexed access)
    energy_vector[target_class + 1] = energy_vector[source_class + 1]

    return energy_vector
end


"""
    create_flat_landscape(n_classes; energy=5.0) -> Vector{Float64}

Create completely flat energy landscape (negative control).

Configuration Strategy:
    En[k] = energy (constant for all k)

Physical Interpretation:
    No energy gradient exists. Quantum evolution should behave
    identically to classical random sampling (no quantum advantage).
    This is a critical negative control.

# Arguments
- `n_classes::Int`: Total number of classes M
- `energy::Float64=5.0`: Constant energy value for all classes

# Returns
- `Vector{Float64}`: Energy vector of length n_classes
"""
function create_flat_landscape(
    n_classes::Integer;
    energy::Real = 5.0
)::Vector{Float64}
    n_classes >= 1 || throw(ArgumentError("n_classes must be >= 1, got $n_classes"))
    return fill(Float64(energy), n_classes)
end


"""
    create_multi_target_landscape(n_classes, source_class, target_classes; resonance_energy=1.0, barrier_energy=10.0) -> Vector{Float64}

Create landscape with multiple resonant target states.

Configuration Strategy:
    En[source_class] = resonance_energy
    En[target_classes[i]] = resonance_energy (for all i)
    En[other classes] = barrier_energy

Physical Interpretation:
    Tests whether quantum sampling distributes probability uniformly
    across multiple degenerate target states, or if it shows preference
    based on other factors (e.g., Hamming distance).

# Arguments
- `n_classes::Int`: Total number of classes M
- `source_class::Int`: Source state class label (0 to M-1)
- `target_classes::Vector{Int}`: List of target class labels (0 to M-1)
- `resonance_energy::Float64=1.0`: Energy for source and all targets
- `barrier_energy::Float64=10.0`: Energy for non-resonant states

# Returns
- `Vector{Float64}`: Energy vector of length n_classes
"""
function create_multi_target_landscape(
    n_classes::Integer,
    source_class::Integer,
    target_classes::AbstractVector{<:Integer};
    resonance_energy::Real = 1.0,
    barrier_energy::Real = 10.0
)::Vector{Float64}
    # Validate inputs
    0 <= source_class < n_classes || throw(ArgumentError(
        "source_class=$source_class out of range [0, $n_classes)"
    ))

    for tgt in target_classes
        0 <= tgt < n_classes || throw(ArgumentError(
            "target class $tgt out of range [0, $n_classes)"
        ))
        tgt != source_class || throw(ArgumentError(
            "target_classes cannot contain source_class ($source_class)"
        ))
    end

    # Initialize to barrier energy
    energy_vector = fill(Float64(barrier_energy), n_classes)

    # Set source energy (1-indexed)
    energy_vector[source_class + 1] = Float64(resonance_energy)

    # Set all target energies (1-indexed)
    for tgt in target_classes
        energy_vector[tgt + 1] = Float64(resonance_energy)
    end

    return energy_vector
end


# ============================================================================
# Energy Landscape Transformations (M2: binary vs continuous vs quantized)
# ============================================================================

"""
    quantize_energy_landscape(Ez::Vector{Float64}, L::Int; method::Symbol=:quantile) -> Vector{Float64}

Map continuous energy landscape to L discrete energy levels.

Each state is assigned the centroid energy of its quantization bin.
The solution_set (defined externally from the original continuous Ez)
remains unchanged — only the energy values seen by the MH sampler change.

# Methods
- `:quantile` — bins have approximately equal population (equal-frequency binning)
- `:uniform` — bins have equal energy width (equal-width binning)

# Arguments
- `Ez::Vector{Float64}`: Continuous energy vector (length 2^n)
- `L::Int`: Number of discrete energy levels (L >= 2)
- `method::Symbol`: Binning strategy, `:quantile` (default) or `:uniform`

# Returns
- `Vector{Float64}`: Quantized energy vector (same length, L unique values)
"""
function quantize_energy_landscape(
    Ez::Vector{Float64},
    L::Int;
    method::Symbol = :quantile
)::Vector{Float64}
    L >= 2 || throw(ArgumentError("L must be >= 2, got $L"))
    method in (:quantile, :uniform) || throw(ArgumentError(
        "method must be :quantile or :uniform, got :$method"
    ))

    N = length(Ez)
    result = similar(Ez)

    if method == :quantile
        # Equal-frequency binning: each bin has ~N/L states
        sorted_indices = sortperm(Ez)
        bin_size = N / L
        # Compute centroid for each bin, assign to states in that bin
        for b in 0:(L-1)
            start_idx = round(Int, b * bin_size) + 1
            end_idx = round(Int, (b + 1) * bin_size)
            end_idx = min(end_idx, N)
            bin_indices = sorted_indices[start_idx:end_idx]
            centroid = mean(Ez[bin_indices])
            result[bin_indices] .= centroid
        end
    else  # :uniform
        # Equal-width binning
        e_min, e_max = extrema(Ez)
        bin_width = (e_max - e_min) / L
        for i in 1:N
            # Bin index: 0 to L-1
            b = clamp(floor(Int, (Ez[i] - e_min) / bin_width), 0, L - 1)
            # Centroid of bin b
            result[i] = e_min + (b + 0.5) * bin_width
        end
    end

    return result
end


"""
    binarize_energy_landscape(Ez::Vector{Float64}, threshold::Float64;
                              solution_energy=0.0, barrier_energy=10.0) -> Vector{Float64}

Convert continuous energy landscape to binary (two-level) energy.

States with Ez[i] <= threshold become `solution_energy` (low),
all others become `barrier_energy` (high). This is the extreme case
of quantize_energy_landscape with L=2, but with explicit control
over the output energy values.

# Arguments
- `Ez::Vector{Float64}`: Continuous energy vector
- `threshold::Float64`: Energy threshold separating solutions from non-solutions
- `solution_energy::Float64=0.0`: Energy assigned to solution states
- `barrier_energy::Float64=10.0`: Energy assigned to non-solution states

# Returns
- `Vector{Float64}`: Binary energy vector (two unique values)
"""
function binarize_energy_landscape(
    Ez::Vector{Float64},
    threshold::Float64;
    solution_energy::Float64 = 0.0,
    barrier_energy::Float64 = 10.0
)::Vector{Float64}
    solution_energy < barrier_energy || throw(ArgumentError(
        "solution_energy ($solution_energy) must be < barrier_energy ($barrier_energy)"
    ))
    return [e <= threshold ? solution_energy : barrier_energy for e in Ez]
end


"""
    define_solution_set(Ez::Vector{Float64}, threshold::Float64) -> Set{Int}

Define solution set from continuous energy landscape by threshold.

Returns 0-indexed state indices where Ez[i+1] <= threshold.
Use with quantile(Ez, ρ) to control solution density:

    threshold = quantile(Ez, ρ)  # ρ fraction of states are "solutions"
    S = define_solution_set(Ez, threshold)
    # |S| ≈ ρ * 2^n

# Arguments
- `Ez::Vector{Float64}`: Energy vector (length 2^n)
- `threshold::Float64`: Energy threshold

# Returns
- `Set{Int}`: 0-indexed state indices with energy <= threshold
"""
function define_solution_set(
    Ez::Vector{Float64},
    threshold::Float64
)::Set{Int}
    return Set{Int}(i - 1 for i in eachindex(Ez) if Ez[i] <= threshold)
end
