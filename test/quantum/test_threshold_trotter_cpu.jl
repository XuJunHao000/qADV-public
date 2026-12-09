# test_threshold_trotter_cpu.jl
# Rigorous tests for ThresholdTrotterEvolution (CPU binary energy mode).
#
# Verification strategy:
#   1. Construct explicit thresholded energy Ez_threshold (0 or gap)
#   2. Feed it to ExactTrotterEvolution (trusted, extensively tested)
#   3. Compare ThresholdTrotterEvolution output against it
#   Additionally, for small n, compare against exact matrix exponentiation.
#
# Run:
#   cd qADV && julia --project=. -e 'include("test/quantum/test_threshold_trotter_cpu.jl")'

using Test
using qADV
using LinearAlgebra
using Random: MersenneTwister
using Statistics: median, quantile

"""Build threshold energy vector on CPU: gap if E <= E0, else 0."""
function threshold_energy_cpu(Ez::Vector{Float64}, E0::Float64, gap::Float64)
    [e <= E0 ? gap : 0.0 for e in Ez]
end

"""Compute alpha from explicit Ez for cross-check."""
function compute_alpha_f64(Ez::Vector{Float64}, n_qubits::Int)
    N = 1 << n_qubits
    norm_prob = sqrt(sum(abs2, Ez))
    norm_mix = sqrt(Float64(n_qubits * N))
    norm_prob > 1e-9 ? norm_mix / norm_prob : 1.0
end

"""
Construct full Hamiltonian matrix for exact exponentiation.
H = (1-gamma) * alpha * diag(Ez) + gamma * H_mix
"""
function build_hamiltonian(n_qubits::Int, Ez::Vector{Float64}, alpha::Float64, gamma::Float64)
    N = 2^n_qubits
    H = zeros(ComplexF64, N, N)
    for i in 1:N
        H[i, i] = (1 - gamma) * alpha * Ez[i]
    end
    for i in 0:N-1
        for bit in 0:n_qubits-1
            j = xor(i, 1 << bit)
            H[i+1, j+1] += gamma
        end
    end
    H
end

"""TVD between two probability distributions."""
function tvd(p::AbstractVector, q::AbstractVector)
    0.5 * sum(abs.(p .- q))
end


@testset "ThresholdTrotterEvolution (CPU)" begin

    #======================================================================#
    # C1: Constructor correctness
    #======================================================================#
    @testset "C1: Constructor" begin
        n = 10
        N = 1 << n
        rng = MersenneTwister(42)
        Ez = randn(rng, Float64, N)
        E0 = median(Ez)
        gap = -1.0

        te = ThresholdTrotterEvolution(n, Ez; E0=E0, gamma=0.5, dt=0.1, gap=gap)

        @test te.n_qubits == n
        @test te.inner.N == N

        # Verify count_good matches CPU count
        count_cpu = count(e -> e <= E0, Ez)
        @test te.count_good == count_cpu

        # Verify a_z/a_x match Frobenius formula
        expected_alpha = compute_threshold_alpha(gap, count_cpu, n)
        expected_a_z = (1.0 - 0.5) * expected_alpha
        expected_a_x = 0.5
        @test isapprox(te.a_z, expected_a_z; rtol=1e-12)
        @test isapprox(te.a_x, expected_a_x; atol=1e-14)

        # Verify Ez is shared reference (not copied)
        @test te.Ez === Ez

        # Verify compute_alpha accessor
        @test isapprox(compute_alpha(te), expected_alpha; rtol=1e-12)
    end

    #======================================================================#
    # C2: Threshold vs Full-phase equivalence
    #======================================================================#
    @testset "C2: Threshold vs Full equivalence (n=$n)" for n in [8, 10, 12, 14]
        N = 1 << n
        rng = MersenneTwister(100 + n)
        Ez = randn(rng, Float64, N)
        gap = -1.0
        gamma = 0.4
        dt = 0.05

        for frac in [0.1, 0.3, 0.5, 0.7, 0.9]
            E0 = quantile(sort(Ez), frac)

            # Build explicit thresholded energy
            Ez_thresh = threshold_energy_cpu(Ez, E0, gap)
            alpha = compute_alpha_f64(Ez_thresh, n)

            # Full-phase reference: ExactTrotterEvolution with thresholded Ez
            te_full = ExactTrotterEvolution(n, Ez_thresh; gamma=gamma, dt=dt, alpha=alpha)

            # Threshold mode
            te_thr = ThresholdTrotterEvolution(n, Ez; E0=E0, gamma=gamma, dt=dt, gap=gap)

            # Compute_alpha should match Frobenius alpha
            @test isapprox(compute_alpha(te_thr), alpha; rtol=1e-12)

            # Evolve from multiple initial states
            for init_idx in [1, N÷4, N÷2, N]
                state_full = zeros(ComplexF64, N)
                state_full[init_idx] = 1.0
                state_thr = copy(state_full)

                evolve!(state_full, te_full; steps=50)
                evolve!(state_thr, te_thr; steps=50)

                probs_full = abs2.(state_full)
                probs_thr = abs2.(state_thr)

                # CPU Float64 → should be essentially exact
                d = tvd(probs_full, probs_thr)
                @test d < 1e-12

                # Normalization
                @test isapprox(sum(probs_thr), 1.0; atol=1e-12)
            end
        end
    end

    #======================================================================#
    # C3: Exact matrix exponentiation reference (small n)
    #======================================================================#
    @testset "C3: Exact exponentiation (n=$n)" for n in [6, 8, 10]
        N = 1 << n
        rng = MersenneTwister(200 + n)
        Ez = randn(rng, Float64, N)
        gap = -1.0
        gamma = 0.3
        dt = 0.05
        steps = 20
        t_total = steps * dt

        E0 = median(Ez)
        Ez_thresh = threshold_energy_cpu(Ez, E0, gap)
        alpha = compute_alpha_f64(Ez_thresh, n)

        # Exact: exp(-iHt) |init>
        H = build_hamiltonian(n, Ez_thresh, alpha, gamma)
        U = exp(-im * H * t_total)

        te_thr = ThresholdTrotterEvolution(n, Ez; E0=E0, gamma=gamma, dt=dt, gap=gap)

        for init_idx in [1, N÷3, N]
            # Exact evolution
            psi_exact = zeros(ComplexF64, N)
            psi_exact[init_idx] = 1.0
            psi_exact = U * psi_exact
            probs_exact = abs2.(psi_exact)

            # Threshold Trotter
            state_thr = zeros(ComplexF64, N)
            state_thr[init_idx] = 1.0
            evolve!(state_thr, te_thr; steps=steps)
            probs_thr = abs2.(state_thr)

            d = tvd(probs_thr, probs_exact)
            # Trotter error with dt=0.05, 20 steps
            @test d < 0.02
        end
    end

    #======================================================================#
    # C4: update_threshold
    #======================================================================#
    @testset "C4: update_threshold" begin
        n = 12
        N = 1 << n
        rng = MersenneTwister(300)
        Ez = randn(rng, Float64, N)

        te1 = ThresholdTrotterEvolution(n, Ez; E0=0.0, gamma=0.5, dt=0.1)
        te2 = update_threshold(te1, -1.0)

        # Shared Ez reference
        @test te2.Ez === te1.Ez

        # Different count_good → different a_z
        @test te2.count_good != te1.count_good
        @test te2.a_z != te1.a_z

        # Both produce valid evolution with different distributions
        state1 = zeros(ComplexF64, N)
        state1[1] = 1.0
        state2 = copy(state1)

        evolve!(state1, te1; steps=10)
        evolve!(state2, te2; steps=10)

        @test isapprox(sum(abs2.(state1)), 1.0; atol=1e-12)
        @test isapprox(sum(abs2.(state2)), 1.0; atol=1e-12)

        # Different E0 → different distributions
        @test tvd(abs2.(state1), abs2.(state2)) > 0.01
    end

    #======================================================================#
    # C5: Edge cases
    #======================================================================#
    @testset "C5: Edge cases" begin
        n = 10
        N = 1 << n
        rng = MersenneTwister(400)
        Ez = randn(rng, Float64, N)

        @testset "All states good (E0 = max)" begin
            E0 = maximum(Ez) + 1.0
            te = ThresholdTrotterEvolution(n, Ez; E0=E0, gamma=0.5, dt=0.1)
            @test te.count_good == N
            state = zeros(ComplexF64, N)
            state[1] = 1.0
            evolve!(state, te; steps=20)
            @test isapprox(sum(abs2.(state)), 1.0; atol=1e-12)
        end

        @testset "All states bad (E0 = min - 1)" begin
            E0 = minimum(Ez) - 1.0
            te = ThresholdTrotterEvolution(n, Ez; E0=E0, gamma=0.5, dt=0.1)
            @test te.count_good == 0
            state = zeros(ComplexF64, N)
            state[1] = 1.0
            evolve!(state, te; steps=20)
            @test isapprox(sum(abs2.(state)), 1.0; atol=1e-12)
        end

        @testset "Single good state" begin
            E0 = minimum(Ez)
            te = ThresholdTrotterEvolution(n, Ez; E0=E0, gamma=0.5, dt=0.1)
            @test te.count_good >= 1
            state = zeros(ComplexF64, N)
            state[1] = 1.0
            evolve!(state, te; steps=20)
            @test isapprox(sum(abs2.(state)), 1.0; atol=1e-12)
        end

        @testset "Dimension mismatch" begin
            @test_throws DimensionMismatch ThresholdTrotterEvolution(n, Float64[]; E0=0.0)
        end

        @testset "Trotter convergence" begin
            gamma = 0.4
            t_total = 2.0

            # Coarse: dt=0.2, 10 steps
            te_coarse = ThresholdTrotterEvolution(n, Ez; E0=0.0, gamma=gamma, dt=0.2)
            state_coarse = zeros(ComplexF64, N); state_coarse[1] = 1.0
            evolve!(state_coarse, te_coarse; steps=10)

            # Fine: dt=0.02, 100 steps
            te_fine = ThresholdTrotterEvolution(n, Ez; E0=0.0, gamma=gamma, dt=0.02)
            state_fine = zeros(ComplexF64, N); state_fine[1] = 1.0
            evolve!(state_fine, te_fine; steps=100)

            # Very fine: dt=0.002, 1000 steps
            te_vfine = ThresholdTrotterEvolution(n, Ez; E0=0.0, gamma=gamma, dt=0.002)
            state_vfine = zeros(ComplexF64, N); state_vfine[1] = 1.0
            evolve!(state_vfine, te_vfine; steps=1000)

            probs_coarse = abs2.(state_coarse)
            probs_fine = abs2.(state_fine)
            probs_vfine = abs2.(state_vfine)

            tvd_coarse_fine = tvd(probs_coarse, probs_fine)
            tvd_fine_vfine = tvd(probs_fine, probs_vfine)

            # Trotter convergence: finer dt → smaller error
            @test tvd_fine_vfine < tvd_coarse_fine
        end
    end

end

println("\nAll ThresholdTrotterEvolution (CPU) tests passed!")
