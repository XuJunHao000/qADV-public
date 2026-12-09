# test/test_energy_gpu.jl
# GPU backend tests for Energy module
# Auto-skips when GPU is not available
#
# To run with GPU: julia -e 'using CUDA; using qADV; include("test/quantum/test_energy_gpu.jl")'

@testset "Energy GPU Backend" begin

    # Check if CUDA is available via Package Extension
    cuda_available = false
    try
        @eval using CUDA
        cuda_available = CUDA.functional()
    catch
        cuda_available = false
    end

    if !cuda_available
        @warn "CUDA not loaded or GPU not available, skipping GPU tests. Load CUDA first: using CUDA"
        @test_skip "GPU not available"
        return
    end

    @info "CUDA GPU available, running GPU tests"

    #==========================================================================#
    # DiscreteEnergy GPU Tests
    #==========================================================================#

    @testset "DiscreteEnergy GPU" begin
        # Hamming weight as energy (GPU-compatible: simple bitcount)
        hamming_energy(state) = Float64(count_ones(state))
        energy = DiscreteEnergy(hamming_energy, 256)  # 8 qubits

        @testset "GPU vs CPU consistency" begin
            Ez_cpu = build_energy_vector(energy; backend=CPUBackend(), show_progress=false)
            Ez_gpu = build_energy_vector(energy; backend=GPUBackend(), show_progress=false)

            @test length(Ez_gpu) == length(Ez_cpu)
            @test Ez_gpu ≈ Ez_cpu atol=1e-10
        end

        @testset "Large state space" begin
            # 16 qubits = 65536 states
            large_energy = DiscreteEnergy(hamming_energy, 65536)

            Ez_cpu = build_energy_vector(large_energy; backend=CPUBackend(), show_progress=false)
            Ez_gpu = build_energy_vector(large_energy; backend=GPUBackend(), show_progress=false)

            @test length(Ez_gpu) == 65536
            @test Ez_gpu ≈ Ez_cpu atol=1e-10
        end
    end

    #==========================================================================#
    # ClassifierEnergy GPU Tests
    #==========================================================================#

    @testset "ClassifierEnergy GPU" begin
        # Bitcount classifier: class = popcount mod 5
        bitcount_classifier(state) = count_ones(state) % 5
        class_energies = [1.0, 2.0, 3.0, 4.0, 5.0]
        energy = ClassifierEnergy(bitcount_classifier, class_energies, 8)

        @testset "GPU vs CPU consistency" begin
            Ez_cpu = build_energy_vector(energy; backend=CPUBackend(), show_progress=false)
            Ez_gpu = build_energy_vector(energy; backend=GPUBackend(), show_progress=false)

            @test length(Ez_gpu) == length(Ez_cpu)
            @test Ez_gpu ≈ Ez_cpu atol=1e-10
        end

        @testset "Verify class mapping" begin
            Ez_gpu = build_energy_vector(energy; backend=GPUBackend(), show_progress=false)

            # state 0: popcount=0, class=0, energy=1.0
            @test Ez_gpu[1] ≈ 1.0

            # state 255: popcount=8, class=3, energy=4.0
            @test Ez_gpu[256] ≈ 4.0

            # All energies should be in class_energies
            @test all(E -> E in class_energies, Ez_gpu)
        end

        @testset "Large state space" begin
            # 12 qubits = 4096 states
            large_energy = ClassifierEnergy(bitcount_classifier, class_energies, 12)

            Ez_cpu = build_energy_vector(large_energy; backend=CPUBackend(), show_progress=false)
            Ez_gpu = build_energy_vector(large_energy; backend=GPUBackend(), show_progress=false)

            @test length(Ez_gpu) == 4096
            @test Ez_gpu ≈ Ez_cpu atol=1e-10
        end
    end

    #==========================================================================#
    # ContinuousEnergy GPU Tests
    #==========================================================================#

    @testset "ContinuousEnergy GPU" begin
        # Scalar version for CPU
        rastrigin_scalar(x) = 10*length(x) + sum(xi^2 - 10*cos(2π*xi) for xi in x)

        # Vectorized version for GPU: input Matrix (n_states, n_params), output Vector (n_states,)
        function rastrigin_vec(params::AbstractMatrix)
            n = size(params, 2)
            return 10n .+ dropdims(sum(params.^2 .- 10 .* cos.(2π .* params), dims=2), dims=2)
        end

        energy_cpu = ContinuousEnergy(rastrigin_scalar)
        energy_gpu = ContinuousEnergy(rastrigin_vec)

        @testset "1D GPU vs CPU consistency" begin
            config = [
                Dict("name" => "x", "range" => (-2.0, 2.0), "bits" => 6),
            ]
            encoder = ParameterEncoder(config, ["x"])

            Ez_cpu = build_energy_vector(energy_cpu, encoder; backend=CPUBackend(), show_progress=false)
            Ez_gpu = build_energy_vector(energy_gpu, encoder; backend=GPUBackend(), show_progress=false)

            @test length(Ez_gpu) == length(Ez_cpu)
            @test Ez_gpu ≈ Ez_cpu atol=1e-10
        end

        @testset "2D GPU vs CPU consistency" begin
            config = [
                Dict("name" => "x", "range" => (-2.0, 2.0), "bits" => 4),
                Dict("name" => "y", "range" => (-2.0, 2.0), "bits" => 4),
            ]
            encoder = ParameterEncoder(config, ["x", "y"])

            Ez_cpu = build_energy_vector(energy_cpu, encoder; backend=CPUBackend(), show_progress=false)
            Ez_gpu = build_energy_vector(energy_gpu, encoder; backend=GPUBackend(), show_progress=false)

            @test length(Ez_gpu) == 256  # 2^8 = 256 states
            @test Ez_gpu ≈ Ez_cpu atol=1e-10
        end

        @testset "Gray code GPU vs CPU consistency" begin
            config = [
                Dict("name" => "x", "range" => (-2.0, 2.0), "bits" => 4),
                Dict("name" => "y", "range" => (-2.0, 2.0), "bits" => 4),
            ]
            encoder = ParameterEncoder(config, ["x", "y"]; code_type=:gray)

            Ez_cpu = build_energy_vector(energy_cpu, encoder; backend=CPUBackend(), show_progress=false)
            Ez_gpu = build_energy_vector(energy_gpu, encoder; backend=GPUBackend(), show_progress=false)

            @test length(Ez_gpu) == 256
            @test Ez_gpu ≈ Ez_cpu atol=1e-10
        end

        @testset "Center grid alignment GPU" begin
            config = [
                Dict("name" => "x", "range" => (-2.0, 2.0), "bits" => 4),
            ]
            encoder = ParameterEncoder(config, ["x"]; grid_alignment=:center)

            Ez_cpu = build_energy_vector(energy_cpu, encoder; backend=CPUBackend(), show_progress=false)
            Ez_gpu = build_energy_vector(energy_gpu, encoder; backend=GPUBackend(), show_progress=false)

            @test Ez_gpu ≈ Ez_cpu atol=1e-10
        end

        @testset "Large state space (12 qubits)" begin
            config = [
                Dict("name" => "x", "range" => (-2.0, 2.0), "bits" => 6),
                Dict("name" => "y", "range" => (-2.0, 2.0), "bits" => 6),
            ]
            encoder = ParameterEncoder(config, ["x", "y"])

            Ez_cpu = build_energy_vector(energy_cpu, encoder; backend=CPUBackend(), show_progress=false)
            Ez_gpu = build_energy_vector(energy_gpu, encoder; backend=GPUBackend(), show_progress=false)

            @test length(Ez_gpu) == 4096  # 2^12 = 4096 states
            @test Ez_gpu ≈ Ez_cpu atol=1e-10
        end
    end

    #==========================================================================#
    # decode_batch GPU Tests
    #==========================================================================#

    @testset "decode_batch GPU" begin
        config = [
            Dict("name" => "x", "range" => (0.0, 1.0), "bits" => 4),
            Dict("name" => "y", "range" => (-1.0, 1.0), "bits" => 4),
        ]
        encoder = ParameterEncoder(config, ["x", "y"])

        @testset "GPU vs CPU consistency" begin
            states_cpu = collect(0:255)
            states_gpu = CuArray(0:255)

            params_cpu = decode_batch(encoder, states_cpu)
            params_gpu = decode_batch(encoder, states_gpu)

            @test size(params_cpu) == (256, 2)
            @test size(params_gpu) == (256, 2)
            @test Array(params_gpu) ≈ params_cpu atol=1e-10
        end

        @testset "Gray code decode_batch" begin
            encoder_gray = ParameterEncoder(config, ["x", "y"]; code_type=:gray)

            states_cpu = collect(0:255)
            states_gpu = CuArray(0:255)

            params_cpu = decode_batch(encoder_gray, states_cpu)
            params_gpu = decode_batch(encoder_gray, states_gpu)

            @test Array(params_gpu) ≈ params_cpu atol=1e-10
        end

        @testset "Matches single decode" begin
            states = 0:255
            params_batch = decode_batch(encoder, collect(states))

            for (i, state) in enumerate(states)
                params_single = decode(encoder, state)
                @test params_batch[i, :] ≈ params_single atol=1e-10
            end
        end
    end

end
