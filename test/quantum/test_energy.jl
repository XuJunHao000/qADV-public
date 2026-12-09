# test/test_energy.jl
# Unit tests for Energy module

@testset "Energy Module" begin

    #==========================================================================#
    # ContinuousEnergy Tests
    #==========================================================================#

    @testset "ContinuousEnergy" begin
        # Rastrigin function
        rastrigin(x) = 10*length(x) + sum(xi^2 - 10*cos(2π*xi) for xi in x)
        energy = ContinuousEnergy(rastrigin)

        @testset "compute_energy" begin
            # Global minimum at origin
            @test compute_energy(energy, [0.0, 0.0]) ≈ 0.0 atol=1e-10

            # Non-zero points
            E1 = compute_energy(energy, [1.0, 1.0])
            @test E1 > 0

            E2 = compute_energy(energy, [-1.0, 1.0])
            @test E2 > 0

            # Symmetry
            @test compute_energy(energy, [1.0, 0.0]) ≈ compute_energy(energy, [-1.0, 0.0]) atol=1e-10
        end

        @testset "build_energy_vector" begin
            config = [
                Dict("name" => "x", "range" => (-2.0, 2.0), "bits" => 2),
                Dict("name" => "y", "range" => (-2.0, 2.0), "bits" => 2),
            ]
            encoder = ParameterEncoder(config, ["x", "y"])

            Ez = build_energy_vector(energy, encoder; show_progress=false)

            # Check dimensions
            @test length(Ez) == encoder.total_size
            @test length(Ez) == 16  # 2^4

            # Check all energies are non-negative (Rastrigin property)
            @test all(Ez .>= 0)
        end
    end

    #==========================================================================#
    # DiscreteEnergy Tests
    #==========================================================================#

    @testset "DiscreteEnergy" begin
        # Hamming weight as energy
        hamming_energy(state) = Float64(count_ones(state))
        energy = DiscreteEnergy(hamming_energy, 256)  # 8 qubits

        @testset "compute_energy" begin
            @test compute_energy(energy, 0) ≈ 0.0
            @test compute_energy(energy, 1) ≈ 1.0
            @test compute_energy(energy, 3) ≈ 2.0      # 0b11
            @test compute_energy(energy, 255) ≈ 8.0   # 0b11111111
            @test compute_energy(energy, 170) ≈ 4.0   # 0b10101010
        end

        @testset "boundary checks" begin
            @test_throws ErrorException compute_energy(energy, -1)
            @test_throws ErrorException compute_energy(energy, 256)
        end

        @testset "build_energy_vector" begin
            Ez = build_energy_vector(energy; show_progress=false)

            @test length(Ez) == 256
            @test Ez[1] ≈ 0.0  # state 0
            @test Ez[256] ≈ 8.0  # state 255

            # Sum of all Hamming weights for 8 bits
            @test sum(Ez) ≈ 256 * 4  # average is 4
        end
    end

    #==========================================================================#
    # ClassifierEnergy Tests
    #==========================================================================#

    @testset "ClassifierEnergy" begin
        # Bitcount classifier: class = popcount mod 5
        bitcount_classifier(state) = count_ones(state) % 5
        class_energies = [1.0, 2.0, 3.0, 4.0, 5.0]
        energy = ClassifierEnergy(bitcount_classifier, class_energies, 8)

        @testset "compute_energy" begin
            # state 0: popcount=0, class=0, energy=1.0
            @test compute_energy(energy, 0) ≈ 1.0

            # state 1: popcount=1, class=1, energy=2.0
            @test compute_energy(energy, 1) ≈ 2.0

            # state 31: popcount=5, class=0, energy=1.0
            @test compute_energy(energy, 31) ≈ 1.0  # 0b11111

            # state 255: popcount=8, class=3, energy=4.0
            @test compute_energy(energy, 255) ≈ 4.0
        end

        @testset "boundary checks" begin
            @test_throws ErrorException compute_energy(energy, -1)
            @test_throws ErrorException compute_energy(energy, 256)
        end

        @testset "build_energy_vector" begin
            Ez = build_energy_vector(energy; show_progress=false)

            @test length(Ez) == 256
            @test all(E -> E in class_energies, Ez)
        end
    end

    #==========================================================================#
    # bayesian_energy Tests
    #==========================================================================#

    @testset "bayesian_energy" begin
        # Simple linear model: y = A*t + B
        t = range(0, 1, length=20) |> collect

        forward_model(params) = params[1] .* t .+ params[2]

        # Generate synthetic data
        true_params = [2.0, 0.5]
        sigma_eps = 0.1
        y_obs = forward_model(true_params)  # no noise for deterministic test

        energy = bayesian_energy(forward_model, y_obs, sigma_eps)

        @testset "compute_energy" begin
            # At true parameters, energy should be 0 (perfect fit, no prior)
            E_true = compute_energy(energy, true_params)
            @test E_true ≈ 0.0 atol=1e-10

            # Away from true parameters, energy should be positive
            E_off = compute_energy(energy, [1.0, 0.0])
            @test E_off > 0
        end

        @testset "with prior" begin
            # Gaussian prior centered at [2.0, 0.5]
            prior_func(params) = exp(-sum((params .- true_params).^2))

            energy_with_prior = bayesian_energy(forward_model, y_obs, sigma_eps;
                                                prior_func=prior_func)

            # At true params: likelihood=0, prior=1, prior_energy=-log(1)=0
            E = compute_energy(energy_with_prior, true_params)
            @test E ≈ 0.0 atol=1e-10

            # Away from prior center: prior_energy > 0
            E_off = compute_energy(energy_with_prior, [3.0, 1.0])
            @test E_off > 0
        end

        @testset "zero prior returns Inf" begin
            # Prior that returns 0 should give Inf energy
            zero_prior(params) = 0.0

            energy_zero_prior = bayesian_energy(forward_model, y_obs, sigma_eps;
                                                prior_func=zero_prior)

            E = compute_energy(energy_zero_prior, true_params)
            @test E == Inf
        end
    end

    #==========================================================================#
    # Backend Tests
    #==========================================================================#

    @testset "Compute Backends" begin
        @testset "CPUBackend construction" begin
            backend_serial = CPUBackend()
            @test backend_serial.n_threads == 0

            backend_all = CPUBackend(-1)
            @test backend_all.n_threads == -1

            backend_explicit = CPUBackend(4)
            @test backend_explicit.n_threads == 4
        end

        @testset "Serial vs Threaded gives same result" begin
            rastrigin(x) = 10*length(x) + sum(xi^2 - 10*cos(2π*xi) for xi in x)
            energy = ContinuousEnergy(rastrigin)

            config = [
                Dict("name" => "x", "range" => (-2.0, 2.0), "bits" => 3),
            ]
            encoder = ParameterEncoder(config, ["x"])

            Ez_serial = build_energy_vector(energy, encoder;
                                            backend=CPUBackend(0), show_progress=false)
            Ez_threaded = build_energy_vector(energy, encoder;
                                              backend=CPUBackend(-1), show_progress=false)

            @test Ez_serial ≈ Ez_threaded atol=1e-10
        end
    end

end
