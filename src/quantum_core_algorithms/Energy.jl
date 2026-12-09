# Energy.jl
# Unified energy computation module for quantum-classical hybrid computing.
#
# Energy is defined as any function f: Domain → ℝ
# Three scenarios are supported:
#   - QSGD: f: ℝⁿ → ℝ (continuous optimization)
#   - QADV: f: {0,...,2^n-1} → ℝ (discrete, e.g., image classification)
#   - QMCMC: f: ℝⁿ → ℝ (Bayesian posterior, a special case of continuous)
#
# All scenarios reduce to building energy vector: Ez[i] = f(decode(i))
#
# GPU support via Package Extension (Julia 1.9+):
#   When user loads CUDA, ext/qADVCUDAExt.jl auto-loads GPU implementations
#   from src/qcore/Energy_GPU.jl, adding GPUBackend methods for build_energy_vector.

using ProgressBars: ProgressBar

#==============================================================================#
# Compute Backends
#==============================================================================#

"""
    ComputeBackend

Abstract type for computation backends (CPU/GPU).
"""
abstract type ComputeBackend end

"""
    CPUBackend(n_threads::Int = 0)

CPU computation backend.

# Arguments
- `n_threads`: Number of threads to use.
  - `0`: Serial execution (default)
  - `-1`: Use all available threads
  - `n > 0`: Use exactly n threads
"""
struct CPUBackend <: ComputeBackend
    n_threads::Int
end
CPUBackend() = CPUBackend(0)

"""
    GPUBackend()

GPU computation backend using CUDA.jl.
Requires CUDA to be loaded: `using CUDA; using qADV`

GPU methods for build_energy_vector are provided by Package Extension
(see src/qcore/Energy_GPU.jl).
"""
struct GPUBackend <: ComputeBackend end

#==============================================================================#
# Energy Types
#==============================================================================#

"""
    ContinuousEnergy{F}

Energy function on continuous domain ℝⁿ → ℝ.
Used for QSGD (arbitrary function optimization) and QMCMC (Bayesian inference).

# Fields
- `f::F`: Function that takes `Vector{Float64}` and returns `Float64`

# Example
```julia
# Rastrigin function
rastrigin(x) = 10*length(x) + sum(xi^2 - 10*cos(2π*xi) for xi in x)
energy = ContinuousEnergy(rastrigin)
E = compute_energy(energy, [0.0, 0.0])  # = 0.0 (global minimum)
```
"""
struct ContinuousEnergy{F}
    f::F
end

"""
    DiscreteEnergy{F}

Energy function on discrete domain {0, 1, ..., n_states-1} → ℝ.
Used for QADV when energy is defined directly on quantum states.

# Fields
- `f::F`: Function that takes `Int` (state) and returns `Float64`
- `n_states::Int`: Total number of states (typically 2^n_qubits)

# Example
```julia
# Hamming weight as energy
hamming_energy(state) = Float64(count_ones(state))
energy = DiscreteEnergy(hamming_energy, 256)  # 8 qubits
E = compute_energy(energy, 0b11111111)  # = 8.0
```
"""
struct DiscreteEnergy{F}
    f::F
    n_states::Int
end

"""
    ClassifierEnergy{C}

Energy function based on classifier output.
Used for QADV where energy is determined by class labels.

The energy of state `s` is: E(s) = class_energies[classifier(s) + 1]

# Fields
- `classifier::C`: Function that takes `Int` (state) and returns `Int` (class label, 0-indexed)
- `class_energies::Vector{Float64}`: Energy value for each class
- `n_qubits::Int`: Number of qubits (state space size = 2^n_qubits)

# Example
```julia
# Bitcount classifier with 5 classes
bitcount_classifier(state) = count_ones(state) % 5
class_energies = [1.0, 2.0, 3.0, 4.0, 5.0]
energy = ClassifierEnergy(bitcount_classifier, class_energies, 8)
```
"""
struct ClassifierEnergy{C}
    classifier::C
    class_energies::Vector{Float64}
    n_qubits::Int
end

#==============================================================================#
# Compute Energy (Single Point)
#==============================================================================#

"""
    compute_energy(e::ContinuousEnergy, params::Vector{Float64}) -> Float64

Compute energy for continuous parameter values.
"""
function compute_energy(e::ContinuousEnergy, params::Vector{Float64})::Float64
    return e.f(params)
end

"""
    compute_energy(e::DiscreteEnergy, state::Int) -> Float64

Compute energy for a discrete quantum state.
"""
function compute_energy(e::DiscreteEnergy, state::Int)::Float64
    if state < 0 || state >= e.n_states
        error("State $state out of range [0, $(e.n_states))")
    end
    return e.f(state)
end

"""
    compute_energy(e::ClassifierEnergy, state::Int) -> Float64

Compute energy for a state based on its class label.
"""
function compute_energy(e::ClassifierEnergy, state::Int)::Float64
    n_states = 1 << e.n_qubits
    if state < 0 || state >= n_states
        error("State $state out of range [0, $n_states)")
    end
    class_label = e.classifier(state)
    # class_label is 0-indexed, Julia arrays are 1-indexed
    return e.class_energies[class_label + 1]
end

#==============================================================================#
# Build Energy Vector
#==============================================================================#

"""
    build_energy_vector(e::ContinuousEnergy, encoder::ParameterEncoder;
                        backend::ComputeBackend=CPUBackend(),
                        show_progress::Bool=true) -> Vector{Float64}

Build complete energy vector for all quantum states.

Returns Ez where Ez[i+1] = f(decode(encoder, i)) for i ∈ {0, ..., 2^n - 1}.
Note: Julia uses 1-indexed arrays, so state i maps to Ez[i+1].

# GPU Support
When using GPUBackend (requires `using CUDA`), energy function `f` must be **vectorized**:
- Input: `params::AbstractMatrix{Float64}` of shape (n_states, n_params)
- Output: `Vector{Float64}` of shape (n_states,)

Example vectorized Rastrigin:
```julia
function rastrigin_vec(params::AbstractMatrix)
    n = size(params, 2)
    return 10n .+ dropdims(sum(params.^2 .- 10*cos.(2π*params), dims=2), dims=2)
end
energy = ContinuousEnergy(rastrigin_vec)
Ez = build_energy_vector(energy, encoder; backend=GPUBackend())
```

For scalar functions (CPU only), use CPUBackend with threading.
"""
function build_energy_vector(
    e::ContinuousEnergy,
    encoder::ParameterEncoder;
    backend::ComputeBackend = CPUBackend(),
    show_progress::Bool = true
)::Vector{Float64}
    # Dispatch to backend-specific implementation
    _build_energy_vector(e, encoder, backend; show_progress=show_progress)
end

# CPU implementation for ContinuousEnergy
function _build_energy_vector(
    e::ContinuousEnergy,
    encoder::ParameterEncoder,
    backend::CPUBackend;
    show_progress::Bool = true
)::Vector{Float64}
    n = encoder.total_size

    if backend.n_threads != 0
        # Threaded CPU execution
        Ez = Vector{Float64}(undef, n)
        Threads.@threads for i in 0:n-1
            params = decode(encoder, i)
            Ez[i+1] = e.f(params)
        end
        return Ez
    else
        # Serial execution
        Ez = Vector{Float64}(undef, n)
        iter = show_progress ? ProgressBar(0:n-1) : (0:n-1)
        for i in iter
            params = decode(encoder, i)
            Ez[i+1] = e.f(params)
        end
        return Ez
    end
end

"""
    build_energy_vector(e::DiscreteEnergy;
                        backend::ComputeBackend=CPUBackend(),
                        show_progress::Bool=true) -> Vector{Float64}

Build complete energy vector for discrete energy function.
GPUBackend version provided by Package Extension (see Energy_GPU.jl).
"""
function build_energy_vector(
    e::DiscreteEnergy;
    backend::ComputeBackend = CPUBackend(),
    show_progress::Bool = true
)::Vector{Float64}
    _build_energy_vector(e, backend; show_progress=show_progress)
end

# CPU implementation for DiscreteEnergy
function _build_energy_vector(
    e::DiscreteEnergy,
    backend::CPUBackend;
    show_progress::Bool = true
)::Vector{Float64}
    Ez = Vector{Float64}(undef, e.n_states)

    if backend.n_threads != 0
        Threads.@threads for state in 0:e.n_states-1
            Ez[state+1] = e.f(state)
        end
    else
        iter = show_progress ? ProgressBar(0:e.n_states-1) : (0:e.n_states-1)
        for state in iter
            Ez[state+1] = e.f(state)
        end
    end

    return Ez
end

"""
    build_energy_vector(e::ClassifierEnergy;
                        backend::ComputeBackend=CPUBackend(),
                        show_progress::Bool=true) -> Vector{Float64}

Build complete energy vector for classifier-based energy.
GPUBackend version provided by Package Extension (see Energy_GPU.jl).
"""
function build_energy_vector(
    e::ClassifierEnergy;
    backend::ComputeBackend = CPUBackend(),
    show_progress::Bool = true
)::Vector{Float64}
    _build_energy_vector(e, backend; show_progress=show_progress)
end

# CPU implementation for ClassifierEnergy
function _build_energy_vector(
    e::ClassifierEnergy,
    backend::CPUBackend;
    show_progress::Bool = true
)::Vector{Float64}
    n_states = 1 << e.n_qubits
    Ez = Vector{Float64}(undef, n_states)

    if backend.n_threads != 0
        Threads.@threads for state in 0:n_states-1
            class_label = e.classifier(state)
            Ez[state+1] = e.class_energies[class_label + 1]
        end
    else
        iter = show_progress ? ProgressBar(0:n_states-1) : (0:n_states-1)
        for state in iter
            class_label = e.classifier(state)
            Ez[state+1] = e.class_energies[class_label + 1]
        end
    end

    return Ez
end

#==============================================================================#
# Bayesian Energy Helper (QMCMC convenience)
#==============================================================================#

"""
    bayesian_energy(forward_model, y_obs::Vector{Float64}, sigma_eps::Float64;
                    prior_func=nothing) -> ContinuousEnergy

Create a Bayesian energy function from a forward model.

Energy = -log P(θ|y) = -log P(y|θ) - log P(θ) + const
       = 0.5/σ² ||y_obs - forward(θ)||² + E_prior

# Arguments
- `forward_model`: Function that takes params and returns predicted signal
- `y_obs`: Observed data vector
- `sigma_eps`: Noise standard deviation
- `prior_func`: Optional prior probability function P(θ) (default: uniform prior)

# Example
```julia
# Simple sine model
t = range(0, 1, length=100)
forward(params) = params[1] * sin.(2π * params[2] * t)

y_obs = forward([1.0, 5.0]) + 0.1 * randn(100)
energy = bayesian_energy(forward, y_obs, 0.1)
```
"""
function bayesian_energy(
    forward_model,
    y_obs::Vector{Float64},
    sigma_eps::Float64;
    prior_func = nothing
)::ContinuousEnergy

    function energy_func(params::Vector{Float64})::Float64
        # Likelihood energy: 0.5/σ² ||y_obs - forward(params)||²
        y_pred = forward_model(params)
        residual = y_obs .- y_pred
        likelihood_energy = 0.5 / sigma_eps^2 * sum(residual.^2)

        # Prior energy: -log P(params)
        prior_energy = 0.0
        if prior_func !== nothing
            p = prior_func(params)
            if p > 0
                prior_energy = -log(p)
            else
                prior_energy = Inf
            end
        end

        return likelihood_energy + prior_energy
    end

    return ContinuousEnergy(energy_func)
end
