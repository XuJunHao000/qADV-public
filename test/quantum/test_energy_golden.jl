# test/test_energy_golden.jl
# Tests against Python-generated golden data for bit-exact compatibility

@testset "Energy Golden Data Compatibility" begin
    golden_file = joinpath(@__DIR__, "..", "golden_data", "energy_golden.json")

    if !isfile(golden_file)
        @warn "Golden data file not found: $golden_file. Run generate_energy_golden.py first."
        @test_skip "Golden data not available"
        return
    end

    data = JSON.parsefile(golden_file)

    #==========================================================================#
    # ContinuousEnergy: Rastrigin function
    #==========================================================================#

    @testset "ContinuousEnergy (Rastrigin)" begin
        rastrigin(x) = 10*length(x) + sum(xi^2 - 10*cos(2π*xi) for xi in x)
        energy = ContinuousEnergy(rastrigin)

        cases = data["continuous_energy"]
        for case in cases
            params = Float64.(case["params"])
            expected_energy = case["energy"]

            computed = compute_energy(energy, params)
            @test isapprox(computed, expected_energy; atol=1e-10)
        end
    end

    #==========================================================================#
    # DiscreteEnergy: Hamming weight
    #==========================================================================#

    @testset "DiscreteEnergy (Hamming weight)" begin
        hamming_energy(state) = Float64(count_ones(state))
        energy = DiscreteEnergy(hamming_energy, 256)

        cases = data["discrete_energy"]
        for case in cases
            state = case["state"]
            expected_energy = case["energy"]

            computed = compute_energy(energy, state)
            @test isapprox(computed, expected_energy; atol=1e-10)
        end
    end

    #==========================================================================#
    # ClassifierEnergy: Bitcount classifier
    #==========================================================================#

    @testset "ClassifierEnergy (Bitcount)" begin
        classifier_data = data["classifier_energy"]
        n_qubits = classifier_data["n_qubits"]
        n_classes = classifier_data["n_classes"]
        class_energies = Float64.(classifier_data["class_energies"])

        bitcount_classifier(state) = count_ones(state) % n_classes
        energy = ClassifierEnergy(bitcount_classifier, class_energies, n_qubits)

        cases = classifier_data["cases"]
        for case in cases
            state = case["state"]
            expected_class = case["class"]
            expected_energy = case["energy"]

            # Verify classifier
            computed_class = bitcount_classifier(state)
            @test computed_class == expected_class

            # Verify energy
            computed_energy = compute_energy(energy, state)
            @test isapprox(computed_energy, expected_energy; atol=1e-10)
        end
    end

    #==========================================================================#
    # Bayesian Energy: Linear model
    #==========================================================================#

    @testset "Bayesian Energy (Linear model)" begin
        bayesian_data = data["bayesian_energy"]
        t = Float64.(bayesian_data["t"])
        y_obs = Float64.(bayesian_data["y_obs"])
        sigma_eps = bayesian_data["sigma_eps"]

        # Linear model: y = A*t + B
        forward_model(params) = params[1] .* t .+ params[2]

        energy = bayesian_energy(forward_model, y_obs, sigma_eps)

        cases = bayesian_data["cases"]
        for case in cases
            params = Float64.(case["params"])
            expected_energy = case["energy"]

            computed = compute_energy(energy, params)
            @test isapprox(computed, expected_energy; atol=1e-8)
        end
    end

    #==========================================================================#
    # Energy Vector with Encoder
    #==========================================================================#

    @testset "Energy Vector with Encoder" begin
        ev_data = data["energy_vector"]
        config = [
            Dict("name" => c["name"], "range" => Tuple(c["range"]), "bits" => c["bits"])
            for c in ev_data["config"]
        ]
        encoding_order = String.(ev_data["encoding_order"])

        encoder = ParameterEncoder(config, encoding_order; grid_alignment=:right)

        # Rastrigin function
        rastrigin(x) = 10*length(x) + sum(xi^2 - 10*cos(2π*xi) for xi in x)
        energy = ContinuousEnergy(rastrigin)

        # Build energy vector
        Ez = build_energy_vector(energy, encoder; show_progress=false)

        # Verify against golden data
        cases = ev_data["energy_vector"]
        for case in cases
            bitstring = case["bitstring"]
            expected_params = Float64.(case["params"])
            expected_energy = case["energy"]

            # Verify decode
            decoded_params = decode(encoder, bitstring)
            @test all(isapprox.(decoded_params, expected_params; atol=1e-10))

            # Verify energy (1-indexed array)
            @test isapprox(Ez[bitstring + 1], expected_energy; atol=1e-10)
        end
    end

end
