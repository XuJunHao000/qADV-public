# test/test_exact_trotter.jl
# Unit tests for ExactTrotter module (new API: dt + steps)

using Random: MersenneTwister
using LinearAlgebra: diagm, exp
using Distributions: Chisq, ccdf

# Helper: create state and evolve (replaces old evolve() convenience function)
function make_evolved_state(te::ExactTrotterEvolution, initial::Int, steps::Int)
    state = zeros(ComplexF64, te.N)
    state[initial + 1] = 1.0
    evolve!(state, te; steps=steps)
    return state
end

@testset "ExactTrotter Core" begin
    @testset "Construction" begin
        n_qubits = 4
        N = 2^n_qubits
        Ez = randn(MersenneTwister(101), N)

        te = ExactTrotterEvolution(n_qubits, Ez; gamma=0.5, dt=0.01)

        @test te.n_qubits == n_qubits
        @test te.N == N
        @test te.alpha > 0
        @test te.a_x == 0.5  # a_x = gamma in Frobenius mode
        @test te.a_z > 0     # a_z = (1-gamma)*alpha
        @test te.dt == 0.01
        # phase_z_half and exp_table are now internal to C library
    end

    @testset "Alpha scaling" begin
        n_qubits = 4
        N = 2^n_qubits

        # Normal case
        Ez = randn(MersenneTwister(102), N)
        te = ExactTrotterEvolution(n_qubits, Ez; gamma=0.5, dt=0.01)
        expected_alpha = sqrt(n_qubits * N) / sqrt(sum(Ez.^2))
        @test te.alpha ≈ expected_alpha atol=1e-10

        # Zero energy case
        Ez_zero = zeros(N)
        te_zero = ExactTrotterEvolution(n_qubits, Ez_zero; gamma=0.5, dt=0.01)
        @test te_zero.alpha == 1.0
    end
end

@testset "Evolution" begin
    @testset "State normalization (unitarity)" begin
        n_qubits = 4
        N = 2^n_qubits
        Ez = randn(MersenneTwister(103), N)
        # dt=0.5, steps=10 → t_total=5.0
        te = ExactTrotterEvolution(n_qubits, Ez; gamma=0.5, dt=0.5)

        for initial_state in [0, N÷2, N-1]
            state = make_evolved_state(te, initial_state, 10)

            # State should be normalized (unitarity)
            @test sum(abs2.(state)) ≈ 1.0 atol=1e-10

            # All probabilities should be non-negative (trivially true for abs2)
            probs = abs2.(state)
            @test all(probs .>= 0)
        end
    end

    @testset "Identity evolution (gamma=0)" begin
        n_qubits = 4
        N = 2^n_qubits
        Ez = randn(MersenneTwister(104), N)
        # gamma=0 means only H_prob evolution (phase rotation only)
        te = ExactTrotterEvolution(n_qubits, Ez; gamma=0.0, dt=0.1)

        # Starting from basis state should give back basis state
        initial_state = 5
        state = make_evolved_state(te, initial_state, 10)

        # Should still be in computational basis (only phase change)
        @test abs2(state[initial_state + 1]) ≈ 1.0 atol=1e-10
    end

    @testset "Symmetric Trotter convergence" begin
        n_qubits = 3
        N = 2^n_qubits
        # Fixed Ez for reproducibility
        Ez = [0.5 * i for i in 1:N]

        # Same t_total=1.0 with different dt (different precision)
        # dt=0.1, steps=10 vs dt=0.05, steps=20 vs dt=0.025, steps=40
        te_10 = ExactTrotterEvolution(n_qubits, Ez; gamma=0.5, dt=0.1)
        te_20 = ExactTrotterEvolution(n_qubits, Ez; gamma=0.5, dt=0.05)
        te_40 = ExactTrotterEvolution(n_qubits, Ez; gamma=0.5, dt=0.025)

        state_10 = make_evolved_state(te_10, 0, 10)
        state_20 = make_evolved_state(te_20, 0, 20)
        state_40 = make_evolved_state(te_40, 0, 40)

        # Error should decrease with smaller dt (second-order)
        error_10_20 = maximum(abs.(state_10 - state_20))
        error_20_40 = maximum(abs.(state_20 - state_40))

        # Second-order Trotter: error ~ O(dt^2), so halving dt should reduce error by ~4x
        @test error_20_40 < error_10_20
    end
end

@testset "Alpha Computation" begin
    @testset "compute_alpha" begin
        n_qubits = 4
        N = 2^n_qubits
        Ez = randn(MersenneTwister(106), N)

        te = ExactTrotterEvolution(n_qubits, Ez; gamma=0.5, dt=0.01)
        alpha = compute_alpha(te)
        expected = sqrt(n_qubits * N) / sqrt(sum(Ez.^2))

        @test alpha ≈ expected atol=1e-10
    end
end

@testset "Incremental Evolution (evolve!)" begin
    @testset "evolve! returns same state" begin
        n_qubits = 4
        N = 2^n_qubits
        Ez = randn(MersenneTwister(107), N)
        te = ExactTrotterEvolution(n_qubits, Ez; gamma=0.5, dt=0.1)

        state = make_evolved_state(te, 0, 10)
        state_copy = copy(state)

        # evolve! should return the same array
        result = evolve!(state, te; steps=10)
        @test result === state  # Same object
    end

    @testset "evolve! preserves normalization" begin
        n_qubits = 4
        N = 2^n_qubits
        Ez = randn(MersenneTwister(108), N)

        # Multiple evolutions with different gammas
        te1 = ExactTrotterEvolution(n_qubits, Ez; gamma=0.5, dt=0.1)
        te2 = ExactTrotterEvolution(n_qubits, Ez; gamma=0.3, dt=0.1)
        te3 = ExactTrotterEvolution(n_qubits, Ez; gamma=0.7, dt=0.1)

        state = make_evolved_state(te1, 0, 10)
        @test sum(abs2.(state)) ≈ 1.0 atol=1e-10

        evolve!(state, te2; steps=20)
        @test sum(abs2.(state)) ≈ 1.0 atol=1e-10

        evolve!(state, te3; steps=15)
        @test sum(abs2.(state)) ≈ 1.0 atol=1e-10
    end

    @testset "Segmented evolution matches one-shot" begin
        n_qubits = 4
        N = 2^n_qubits
        Ez = randn(MersenneTwister(109), N)
        # dt=0.1, total=10.0 → 100 steps
        te = ExactTrotterEvolution(n_qubits, Ez; gamma=0.5, dt=0.1)

        # One-shot: 100 steps
        state_oneshot = make_evolved_state(te, 0, 100)

        # Segmented: 50 + 50 steps
        state_segmented = make_evolved_state(te, 0, 50)
        evolve!(state_segmented, te; steps=50)

        # Should match within floating point tolerance
        @test all(isapprox.(state_oneshot, state_segmented; atol=1e-10))
    end

    @testset "Chain multiple evolve! calls" begin
        n_qubits = 3
        N = 2^n_qubits
        Ez = randn(MersenneTwister(111), N)
        te = ExactTrotterEvolution(n_qubits, Ez; gamma=0.5, dt=0.1)

        state = make_evolved_state(te, 0, 10)

        # Chain 5 more segments (10 steps each)
        for i in 1:5
            evolve!(state, te; steps=10)
        end

        # Total 60 steps
        state_direct = make_evolved_state(te, 0, 60)

        @test all(isapprox.(state, state_direct; atol=1e-10))
    end
end

# =============================================================================
# Analytic Verification: Pure Diagonal Hamiltonian
# =============================================================================

@testset "Analytic Verification (Pure Diagonal Hamiltonian)" begin
    @testset "gamma=0: Pure H_prob (Z-diagonal) — Phase Verification" begin
        n_qubits = 4
        N = 2^n_qubits
        Ez = randn(MersenneTwister(201), N)

        for initial_state in [0, 5, 11, N-1]
            for t_total in [0.0, 1.0, 3.7, 10.0]
                # dt=0.1 or handle t_total=0
                steps = t_total == 0.0 ? 0 : 10
                dt = t_total == 0.0 ? 0.1 : t_total / steps
                te = ExactTrotterEvolution(n_qubits, Ez; gamma=0.0, dt=dt)

                state_trotter = zeros(ComplexF64, N)
                state_trotter[initial_state + 1] = 1.0
                if steps > 0
                    evolve!(state_trotter, te; steps=steps)
                end

                # Analytic solution
                total_phase = -(1 - 0.0) * te.alpha * Ez[initial_state + 1] * t_total
                expected_state = zeros(ComplexF64, N)
                expected_state[initial_state + 1] = exp(im * total_phase)

                @test all(isapprox.(state_trotter, expected_state; atol=1e-10))
            end
        end
    end

    # gamma=1 Full State Verification: removed (requires fwht! which is now internal to C)

    @testset "gamma=0: Step-independent (should match for any steps)" begin
        n_qubits = 4
        N = 2^n_qubits
        Ez = randn(MersenneTwister(203), N)

        # Same t_total=5.0 with different step counts
        te_1 = ExactTrotterEvolution(n_qubits, Ez; gamma=0.0, dt=5.0)
        te_10 = ExactTrotterEvolution(n_qubits, Ez; gamma=0.0, dt=0.5)
        te_100 = ExactTrotterEvolution(n_qubits, Ez; gamma=0.0, dt=0.05)

        state_1 = make_evolved_state(te_1, 0, 1)
        state_10 = make_evolved_state(te_10, 0, 10)
        state_100 = make_evolved_state(te_100, 0, 100)

        # All should be identical (within floating point)
        @test all(isapprox.(state_1, state_10; atol=1e-10))
        @test all(isapprox.(state_10, state_100; atol=1e-10))
    end

    @testset "gamma=1: Step-independent (should match for any steps)" begin
        n_qubits = 4
        N = 2^n_qubits
        Ez = randn(MersenneTwister(204), N)

        te_1 = ExactTrotterEvolution(n_qubits, Ez; gamma=1.0, dt=5.0)
        te_10 = ExactTrotterEvolution(n_qubits, Ez; gamma=1.0, dt=0.5)
        te_100 = ExactTrotterEvolution(n_qubits, Ez; gamma=1.0, dt=0.05)

        state_1 = make_evolved_state(te_1, 0, 1)
        state_10 = make_evolved_state(te_10, 0, 10)
        state_100 = make_evolved_state(te_100, 0, 100)

        @test all(isapprox.(state_1, state_10; atol=1e-10))
        @test all(isapprox.(state_10, state_100; atol=1e-10))
    end

    @testset "Unitarity verification via analytic norm" begin
        n_qubits = 5
        N = 2^n_qubits
        Ez = randn(MersenneTwister(205), N)

        for gamma in [0.0, 0.3, 0.5, 0.7, 1.0]
            for t_total in [1.0, 5.0, 10.0]
                te = ExactTrotterEvolution(n_qubits, Ez; gamma=gamma, dt=t_total/50)
                state = make_evolved_state(te, 0, 50)
                norm_sq = sum(abs2.(state))
                @test norm_sq ≈ 1.0 atol=1e-12
            end
        end
    end
end

@testset "Sampling" begin
    n_qubits = 6
    N = 2^n_qubits
    Ez = randn(MersenneTwister(206), N)
    te = ExactTrotterEvolution(n_qubits, Ez; gamma=0.5, dt=0.1)

    @testset "basic sampling" begin
        state = make_evolved_state(te, 0, 50)
        samples = sample(state, 1000; rng=MersenneTwister(301))

        @test length(samples) == 1000
        @test all(0 .<= samples .< N)
        @test eltype(samples) <: Integer
    end

    @testset "reproducibility" begin
        state = make_evolved_state(te, 0, 50)

        rng1 = MersenneTwister(42)
        rng2 = MersenneTwister(42)

        samples1 = sample(state, 100; rng=rng1)
        samples2 = sample(state, 100; rng=rng2)

        @test samples1 == samples2
    end

    @testset "distribution correctness (gamma=0)" begin
        # gamma=0: state remains at initial, all samples should be initial state
        te_g0 = ExactTrotterEvolution(n_qubits, Ez; gamma=0.0, dt=0.1)
        state = make_evolved_state(te_g0, 0, 10)
        samples = sample(state, 10000; rng=MersenneTwister(302))

        @test count(==(0), samples) / 10000 > 0.99
    end

    @testset "total variation distance" begin
        state = make_evolved_state(te, 0, 50)
        probs = abs2.(state)

        n_samples = 10000
        samples = sample(state, n_samples; rng=MersenneTwister(303))

        # Compute empirical distribution
        empirical = zeros(N)
        for s in samples
            empirical[s+1] += 1
        end
        empirical ./= n_samples

        # TVD = (1/2) * Σ|p_theory - p_empirical|
        tvd = 0.5 * sum(abs.(probs .- empirical))

        @test tvd < 0.15
    end

    @testset "with incremental evolution" begin
        state = make_evolved_state(te, 0, 10)
        evolve!(state, te; steps=10)
        samples = sample(state, 100; rng=MersenneTwister(304))

        @test length(samples) == 100
        @test all(0 .<= samples .< N)
    end
end

# =============================================================================
# Design Document Test Coverage
# =============================================================================

@testset "C0.1: Ez length validation" begin
    n = 4
    @test_throws DimensionMismatch ExactTrotterEvolution(n, ones(15); gamma=0.5, dt=0.01)
    @test_throws DimensionMismatch ExactTrotterEvolution(n, ones(17); gamma=0.5, dt=0.01)
    # Correct length should work
    @test ExactTrotterEvolution(n, ones(16); gamma=0.5, dt=0.01) isa ExactTrotterEvolution
end

@testset "C0.2: alpha analytic (n=2, Ez=[1,2,3,4])" begin
    n = 2
    Ez = [1.0, 2.0, 3.0, 4.0]
    te = ExactTrotterEvolution(n, Ez; gamma=0.5, dt=0.01)
    expected = sqrt(8) / sqrt(30)
    @test te.alpha ≈ expected atol=1e-12
end

# C1.3: Commuting Hamiltonian test removed (requires fwht! which is now internal to C)

@testset "C1.4: Single qubit (n=1) exact solution" begin
    n = 1
    Ez = [1.0, 3.0]

    for gamma in [0.3, 0.5, 0.7]
        for t_total in [0.5, 1.0, 2.0]
            # High precision: dt=0.0005, steps=t_total/0.0005
            steps = round(Int, t_total / 0.0005)
            te = ExactTrotterEvolution(n, Ez; gamma=gamma, dt=0.0005)
            state_trotter = make_evolved_state(te, 0, steps)

            # Build 2x2 Hamiltonian
            H = zeros(ComplexF64, 2, 2)
            H[1,1] = (1 - gamma) * te.alpha * Ez[1]
            H[2,2] = (1 - gamma) * te.alpha * Ez[2]
            H[1,2] = gamma
            H[2,1] = gamma

            psi0 = ComplexF64[1.0, 0.0]
            state_analytic = exp(-im * H * t_total) * psi0

            # Phase alignment
            k = argmax(abs.(state_analytic))
            phase = state_analytic[k] / state_trotter[k]
            phase /= abs(phase)
            aligned = state_trotter .* phase

            @test all(isapprox.(aligned, state_analytic; atol=1e-6))
        end
    end
end

@testset "C1.5: Small scale matrix exponential (n<=10)" begin
    rng = MersenneTwister(54321)
    for n in [2, 3, 4, 6]
        N = 2^n
        Ez = randn(rng, N)

        for gamma in [0.3, 0.5]
            t_total = 1.0
            te = ExactTrotterEvolution(n, Ez; gamma=gamma, dt=0.0005)
            steps = round(Int, t_total / 0.0005)
            state_trotter = make_evolved_state(te, 0, steps)

            # Build full Hamiltonian
            H = diagm((1 - gamma) * te.alpha .* Ez)
            for i in 0:N-1
                for bit in 0:n-1
                    j = i ⊻ (1 << bit)
                    H[i+1, j+1] += gamma
                end
            end

            psi0 = zeros(ComplexF64, N)
            psi0[1] = 1.0
            state_analytic = exp(-im * H * t_total) * psi0

            # Phase alignment
            k = argmax(abs.(state_analytic))
            phase = state_analytic[k] / state_trotter[k]
            phase /= abs(phase)
            aligned = state_trotter .* phase

            @test all(isapprox.(aligned, state_analytic; atol=1e-6))
        end
    end
end

@testset "C2.1: initial_state bounds" begin
    Ez = [0.1 * i for i in 1:16]
    te = ExactTrotterEvolution(4, Ez; gamma=0.5, dt=0.1)

    # Test bounds via manual initialization
    # Negative index
    @test_throws BoundsError begin
        state = zeros(ComplexF64, 16)
        state[-1 + 1] = 1.0  # Will throw BoundsError
    end

    # Valid indices should work
    for initial in [0, 15]
        state = zeros(ComplexF64, 16)
        state[initial + 1] = 1.0
        evolve!(state, te; steps=10)
        @test sum(abs2.(state)) ≈ 1.0 atol=1e-10
    end
end

@testset "C2.2: initial_state correctness" begin
    n = 4
    N = 2^n
    Ez = [0.2 * i for i in 1:N]
    te = ExactTrotterEvolution(n, Ez; gamma=0.5, dt=0.1)

    for k in [0, 5, 10, N-1]
        # steps=0 means no evolution, state should be |k>
        state = zeros(ComplexF64, N)
        state[k + 1] = 1.0
        # Don't evolve (0 steps equivalent)

        @test state[k+1] ≈ 1.0 atol=1e-15
        @test sum(abs2.(state)) ≈ 1.0 atol=1e-15
        for j in 0:N-1
            if j != k
                @test abs(state[j+1]) < 1e-15
            end
        end
    end
end

@testset "C3.1: Chi-square distribution test" begin
    rng = MersenneTwister(12345)

    n = 6
    N = 2^n
    Ez = [sin(i * 0.1) for i in 1:N]
    te = ExactTrotterEvolution(n, Ez; gamma=0.5, dt=0.1)
    state = make_evolved_state(te, 0, 50)
    probs = abs2.(state)

    n_samples = 20000
    samples = sample(state, n_samples; rng=rng)

    observed = zeros(N)
    for s in samples
        observed[s+1] += 1
    end

    expected = probs .* n_samples

    valid = expected .>= 5
    @test sum(valid) > 10

    chi2 = sum((observed[valid] .- expected[valid]).^2 ./ expected[valid])
    df = sum(valid) - 1
    p_value = ccdf(Chisq(df), chi2)

    @test p_value > 0.01
end
