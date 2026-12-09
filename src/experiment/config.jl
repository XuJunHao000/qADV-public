"""
Experiment configuration for QADV experiments.
"""


"""
    ExperimentConfig

Unified configuration for QADV experiments.

Supports multiple experiment modes:
- sample: Single configuration sampling (default)
- sweep: Energy spacing parameter sweep
- phase_diagram: Phase diagram generation
- quantum_vs_classical: Compare quantum sampling with classical baseline

# Example
```julia
config = ExperimentConfig(
    n_classes = 5,
    bits_per_dim = 10,
    domain = (-3.0, 3.0),
    source_class = 0,
    target_class = 2
)
validate(config)
```
"""
@kwdef struct ExperimentConfig
    # Basic parameters
    experiment_name::String = "qadv_experiment"
    mode::String = "sample"  # sample, sweep, phase_diagram, scaling, quantum_vs_classical
    random_seed::Int = 42

    # Backend and parallelization
    n_cores::Int = 1

    # Classifier configuration
    classifier_type::String = "breakpoint"  # breakpoint, bitcount
    n_classes::Int = 5
    bits_per_dim::Int = 10
    domain::Tuple{Float64, Float64} = (-3.0, 3.0)
    encoding_type::String = "gray"

    # Energy configuration
    source_class::Int = 0
    target_class::Int = 2
    energy_values::Union{Vector{Float64}, Nothing} = nothing
    resonance_energy::Float64 = 1.0
    barrier_energy::Float64 = 10.0

    # Sampling parameters
    n_backend_queries::Int = 100
    n_samples_per_run::Int = 10
    t_param_range::Tuple{Float64, Float64} = (1.0, 5.0)
    gamma_range::Tuple{Float64, Float64} = (0.4, 0.6)

    # Phase diagram parameters
    phase_diag_t_range::Tuple{Float64, Float64} = (0.01, 15.0)
    phase_diag_gamma_range::Tuple{Float64, Float64} = (0.01, 0.9)
    phase_diag_t_steps::Int = 40
    phase_diag_gamma_steps::Int = 40

    # Class scaling experiment parameters
    scaling_n_classes_range::Tuple{Int, Int} = (3, 16)
    scaling_min_gamma_width::Float64 = 0.2
    scaling_min_t_width::Float64 = 3.0

    # Validation mode parameters
    resonance_threshold::Float64 = 2.0  # Advantage factor threshold

    # Output configuration
    output_dir::String = "temp_results"
    generate_plots::Bool = true
end


"""
    validate(config::ExperimentConfig)

Validate configuration completeness and consistency.
Throws ArgumentError on invalid configuration.
"""
function validate(config::ExperimentConfig)
    config.n_classes >= 2 || throw(ArgumentError("n_classes must be >= 2, got $(config.n_classes)"))
    config.bits_per_dim >= 1 || throw(ArgumentError("bits_per_dim must be >= 1, got $(config.bits_per_dim)"))
    config.domain[1] < config.domain[2] || throw(ArgumentError("Invalid domain: $(config.domain)"))

    config.classifier_type in ("breakpoint", "bitcount") ||
        throw(ArgumentError("Unknown classifier_type: $(config.classifier_type)"))

    config.mode in ("sample", "sweep", "phase_diagram", "scaling", "quantum_vs_classical") ||
        throw(ArgumentError("Unknown mode: $(config.mode)"))

    0 <= config.source_class < config.n_classes ||
        throw(ArgumentError("source_class $(config.source_class) out of range [0, $(config.n_classes))"))

    0 <= config.target_class < config.n_classes ||
        throw(ArgumentError("target_class $(config.target_class) out of range [0, $(config.n_classes))"))

    nothing
end


"""
    generate_breakpoints(config::ExperimentConfig) -> Vector{Float64}

Generate evenly spaced breakpoints for breakpoint classifier.
"""
function generate_breakpoints(config::ExperimentConfig)::Vector{Float64}
    points = range(config.domain[1], config.domain[2], length=config.n_classes + 1)
    return collect(points)[2:end-1]
end


"""
    generate_energy_vector(config::ExperimentConfig) -> Vector{Float64}

Generate energy vector based on source/target configuration.

Returns:
- Energy array where source and target have resonance_energy,
  others have barrier_energy.
"""
function generate_energy_vector(config::ExperimentConfig)::Vector{Float64}
    if config.energy_values !== nothing
        return config.energy_values
    end

    energies = fill(config.barrier_energy, config.n_classes)
    energies[config.source_class + 1] = config.resonance_energy  # Julia 1-indexed
    energies[config.target_class + 1] = config.resonance_energy
    return energies
end


"""
    to_dict(config::ExperimentConfig) -> Dict{String, Any}

Convert configuration to dictionary for serialization.
"""
function to_dict(config::ExperimentConfig)::Dict{String, Any}
    Dict{String, Any}(
        "experiment_name" => config.experiment_name,
        "mode" => config.mode,
        "random_seed" => config.random_seed,
        "n_cores" => config.n_cores,
        "classifier_type" => config.classifier_type,
        "n_classes" => config.n_classes,
        "bits_per_dim" => config.bits_per_dim,
        "domain" => collect(config.domain),
        "encoding_type" => config.encoding_type,
        "source_class" => config.source_class,
        "target_class" => config.target_class,
        "energy_values" => config.energy_values,
        "resonance_energy" => config.resonance_energy,
        "barrier_energy" => config.barrier_energy,
        "n_backend_queries" => config.n_backend_queries,
        "n_samples_per_run" => config.n_samples_per_run,
        "t_param_range" => collect(config.t_param_range),
        "gamma_range" => collect(config.gamma_range),
        "resonance_threshold" => config.resonance_threshold,
        "output_dir" => config.output_dir,
        "generate_plots" => config.generate_plots
    )
end
