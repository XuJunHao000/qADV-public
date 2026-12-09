# Energy_GPU.jl
# GPU-accelerated energy vector computation using CUDA.jl.
#
# Extends _build_energy_vector for GPUBackend using CuArray operations.
# This file is included by ext/qADVCUDAExt.jl when CUDA is loaded.
# Do not include directly - CUDA symbols must be available.

#==============================================================================#
# GPU _build_energy_vector implementations
#==============================================================================#

"""
GPU implementation for ContinuousEnergy.
Energy function `f` must be vectorized: Matrix{Float64} -> Vector{Float64}.
"""
function qADV._build_energy_vector(
    e::qADV.ContinuousEnergy,
    encoder::qADV.ParameterEncoder,
    ::qADV.GPUBackend;
    show_progress::Bool = true
)::Vector{Float64}
    n = encoder.total_size

    # Decode all states on GPU
    states_gpu = CuArray(0:n-1)
    params_gpu = qADV.decode_batch(encoder, states_gpu)  # CuMatrix (n, n_params)

    # Apply vectorized energy function on GPU
    # User's f must accept Matrix and return Vector
    Ez_gpu = e.f(params_gpu)

    return Array(Ez_gpu)
end

"""
GPU implementation for DiscreteEnergy.
"""
function qADV._build_energy_vector(
    e::qADV.DiscreteEnergy,
    ::qADV.GPUBackend;
    show_progress::Bool = true
)::Vector{Float64}
    # GPU kernel: apply f to each state index via broadcasting
    states_gpu = CuArray(0:e.n_states-1)
    Ez_gpu = e.f.(states_gpu)
    return Array(Ez_gpu)
end

"""
GPU implementation for ClassifierEnergy.
"""
function qADV._build_energy_vector(
    e::qADV.ClassifierEnergy,
    ::qADV.GPUBackend;
    show_progress::Bool = true
)::Vector{Float64}
    n_states = 1 << e.n_qubits

    # GPU kernel: classifier(state) -> class_label, then lookup energy
    states_gpu = CuArray(0:n_states-1)
    class_energies_gpu = CuArray(e.class_energies)

    # classifier returns 0-indexed, Julia arrays are 1-indexed
    class_labels_gpu = e.classifier.(states_gpu)
    Ez_gpu = class_energies_gpu[class_labels_gpu .+ 1]

    return Array(Ez_gpu)
end
