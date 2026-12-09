using Test
using qADV
using JSON
using Random: MersenneTwister
using Statistics
using LinearAlgebra: diagm, exp

# GPU tests require an explicit opt-in and a functional CUDA installation.
# An opted-in run must fail clearly instead of reporting a CPU-only success.
const HAS_GPU = if get(ENV, "QADV_TEST_GPU", "false") == "true"
    @eval using CUDA
    CUDA.functional() || error("QADV_TEST_GPU=true requires a functional CUDA device")
    @info "Running CPU and GPU tests" device=string(CUDA.device())
    true
else
    false
end

@testset "Quantum algorithms" begin
    @testset "CPU Tests" begin
        # Encoding tests
        @testset "Encoding" begin
            include("test_encoding.jl")
        end

        # Energy tests
        @testset "Energy" begin
            include("test_energy.jl")
            include("test_energy_golden.jl")
            include("test_energy_cache.jl")
        end

        # ExactTrotter tests
        @testset "ExactTrotter" begin
            include("test_exact_trotter.jl")
            include("test_exact_trotter_golden.jl")
        end

        # Grover family (already-existing standalone suites)
        @testset "GroverAnalytic" begin
            include("test_grover_analytic.jl")
        end
        @testset "GroverAnalytic retrofit" begin
            include("test_grover_analytic_retrofit.jl")
        end
        @testset "GroverAdaptiveSearch" begin
            include("test_grover_adaptive_search.jl")
        end

        # Amplitude Amplification + IQAE (new)
        @testset "AmplitudeAmplification" begin
            include("test_amplitude_amplification.jl")
        end
        @testset "AmplitudeAmplification retrofit" begin
            include("test_amplitude_amplification_retrofit.jl")
        end
        @testset "IQAE" begin
            include("test_iqae.jl")
        end
        @testset "QuantumCounting" begin
            include("test_quantum_counting.jl")
        end

        # Pauli noise channel (MCWF unraveling; CPU)
        @testset "PauliNoise" begin
            include("test_pauli_noise.jl")
        end
        @testset "Noise physics crossover" begin
            include("test_noise_physics.jl")
        end
        @testset "Noisy IQAE + AA (per-iter)" begin
            include("test_noisy_iqae_aa.jl")
        end
    end

    # Exercise evolution and diagnostics in separate modules so standalone
    # test helpers cannot overwrite each other in the combined package suite.
    @testset "Evolution and diagnostics" begin
        for file in ["test_grover_evolution.jl", "test_threshold_trotter_cpu.jl", "test_direct_field_hamiltonian.jl", "test_gas_cached_equivalence.jl", "test_sequential_hbaa.jl", "test_hypercube_probability.jl", "test_hamming_shell_probability.jl", "test_iso_energy_metrics_unit.jl", "test_wkb_resonance_diagnostic.jl", "test_krylov_exact_evolution.jl"]
            suite = Module(gensym(:QuantumTest))
            Core.eval(suite, :(using Test, qADV, JSON, Random, Statistics, LinearAlgebra))
            Base.include(suite, joinpath(@__DIR__, file))
        end
    end

    # GPU tests (conditional)
    if HAS_GPU
        @testset "GPU Tests" begin
            # Encoding GPU tests
            @testset "Encoding (GPU)" begin
                include("test_encoding_batch_operations_gpu.jl")
            end

            # Energy GPU tests
            @testset "Energy (GPU)" begin
                include("test_energy_gpu.jl")
            end

            # ExactTrotter StateVector GPU tests
            @testset "ExactTrotter StateVector (GPU)" begin
                include("test_exact_trotter_statevector_gpu.jl")
            end

            # AA GPU
            @testset "AmplitudeAmplification (GPU)" begin
                include("test_amplitude_amplification_gpu.jl")
            end

            # IQAE GPU
            @testset "IQAE (GPU)" begin
                include("test_iqae_gpu.jl")
            end

            # PauliNoise GPU
            @testset "PauliNoise (GPU)" begin
                include("test_pauli_noise_gpu.jl")
            end
        end
    end
end
