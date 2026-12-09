# test/test_exact_trotter_golden.jl
# Tests against Python-generated golden data for bit-exact compatibility

@testset "ExactTrotter Golden Data" begin
    golden_file = joinpath(@__DIR__, "..", "golden_data", "exact_trotter_gpu_golden.json")

    if !isfile(golden_file)
        @warn "Golden data file not found: $golden_file. Run generate_exact_trotter_golden.py first."
        @test_skip "Golden data not available"
        return
    end

    data = JSON.parsefile(golden_file)

    if !haskey(data, "trotter_cases")
        @warn "No trotter_cases in golden data. Regenerate with updated script."
        @test_skip "Trotter golden data not available"
        return
    end

    @testset "Trotter evolution" begin
        for case in data["trotter_cases"]
            n_qubits = case["n_qubits"]
            Ez = Float64.(case["Ez"])
            initial_state = case["initial_state"]
            gamma = case["gamma"]
            t_total = case["t_total"]
            trotter_steps = case["trotter_steps"]
            expected_probs = Float64.(case["probabilities"])
            expected_alpha = case["alpha"]

            # Create evolution with new API: dt = t_total / trotter_steps
            dt = t_total / trotter_steps
            te = ExactTrotterEvolution(n_qubits, Ez; gamma=gamma, dt=dt)

            # Verify alpha matches
            @test isapprox(te.alpha, expected_alpha; rtol=1e-6) ||
                  "Alpha mismatch for n=$n_qubits, init=$initial_state"

            # Evolve and compute probabilities
            state = zeros(ComplexF64, 2^n_qubits)
            state[initial_state + 1] = 1.0
            evolve!(state, te; steps=trotter_steps)
            probs = abs2.(state)

            # Verify probabilities sum to 1
            @test isapprox(sum(probs), 1.0; atol=1e-10) ||
                  "Probability sum != 1 for n=$n_qubits, init=$initial_state"

            # Verify probabilities match Python
            # Use slightly looser tolerance for numerical differences
            @test all(isapprox.(probs, expected_probs; atol=1e-8)) ||
                  "Probability mismatch for n=$n_qubits, init=$initial_state, gamma=$gamma"
        end
    end
end
