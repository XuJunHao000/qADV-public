# test_threshold_trotter_gpu.jl
# Rigorous tests for GPUThresholdTrotterEvolution (binary energy mode).
#
# Verification strategy:
#   1. Construct the exact post-processed energy Ez_threshold (0 or gap)
#   2. Feed it to the existing GPUExactTrotterEvolution (trusted, 70000+ tests pass)
#   3. Compare GPUThresholdTrotterEvolution output against it
#   This tests the threshold kernel against the established full-phase kernel.
#
#   Additionally, for small n, compare both against exact matrix exponentiation.
#
# Run:
#   cd qADV && julia --project=. -e 'using CUDA; include("test/quantum/test_threshold_trotter_gpu.jl")'

using Test
using CUDA
using qADV
using LinearAlgebra
using Random: MersenneTwister
using Statistics: median, quantile

const CUDAExt = Base.get_extension(qADV, :qADVCUDAExt)
const GPUTrotter = CUDAExt.GPUExactTrotterEvolution
const GPUThresholdTrotter = CUDAExt.GPUThresholdTrotterEvolution
const update_threshold = CUDAExt.update_threshold

"""Compute alpha in Float64 on CPU for reproducible results."""
function compute_alpha_f64(Ez::AbstractVector, n_qubits::Int)
    N = 1 << n_qubits
    norm_prob = sqrt(sum(abs2, Float64.(Ez)))
    norm_mix = sqrt(Float64(n_qubits * N))
    norm_prob > 1e-9 ? norm_mix / norm_prob : 1.0
end

"""Build threshold energy vector on CPU: gap if E <= E0, else 0."""
function threshold_energy_cpu(Ez::Vector{Float64}, E0::Float64, gap::Float64)
    [e <= E0 ? gap : 0.0 for e in Ez]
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


@testset "GPUThresholdTrotterEvolution" begin

    #======================================================================#
    # T1: Constructor correctness
    #======================================================================#
    @testset "T1: Constructor" begin
        n = 10
        N = 1 << n
        rng = MersenneTwister(42)
        Ez = randn(rng, Float64, N)
        Ez_gpu = CuArray(Float32.(Ez))
        E0 = median(Ez)  # ~50% good states
        gap = -1.0

        te = GPUThresholdTrotter(n, Ez_gpu; E0=E0, gamma=0.5, dt=0.1, gap=gap)

        @test te.n_qubits == n
        @test te.N == N

        # Verify count_good matches CPU count
        count_cpu = count(e -> e <= E0, Ez)
        @test te.count_good == count_cpu

        # Verify a_z (= (1-gamma)*alpha in Frobenius mode)
        norm_mix = sqrt(Float64(n * N))
        norm_prob = abs(gap) * sqrt(Float64(count_cpu))
        expected_alpha = norm_mix / norm_prob
        expected_a_z = (1.0 - 0.5) * expected_alpha
        @test isapprox(Float64(te.a_z), expected_a_z; rtol=1e-5)

        # Verify phase_good_half
        z_arg = -expected_a_z * gap * 0.1 / 2.0
        expected_phase = Complex{Float32}(cos(Float32(z_arg)), sin(Float32(z_arg)))
        @test isapprox(te.phase_good_half, expected_phase; atol=1e-6)

        # Verify phase_good_full = phase_good_half^2
        @test isapprox(te.phase_good_full, te.phase_good_half * te.phase_good_half; atol=1e-12)

        # Ez_gpu is shared reference, not copied
        @test te.Ez_gpu === Ez_gpu
    end

    #======================================================================#
    # T2: Threshold vs Full-phase equivalence (the core correctness test)
    #======================================================================#
    @testset "T2: Threshold vs Full-phase equivalence (n=$n)" for n in [8, 10, 12, 14]
        N = 1 << n
        rng = MersenneTwister(100 + n)
        Ez = randn(rng, Float64, N)
        gap = -1.0
        gamma = 0.4
        dt = 0.05

        # Test multiple E0 values (different fractions of good states)
        for frac in [0.1, 0.3, 0.5, 0.7, 0.9]
            E0 = quantile(sort(Ez), frac)

            # Build explicit threshold energy vector
            Ez_thresh = threshold_energy_cpu(Ez, E0, gap)
            alpha = compute_alpha_f64(Ez_thresh, n)

            # Full-phase reference: use existing trusted GPUExactTrotterEvolution
            te_full = GPUTrotter(n, Ez_thresh; gamma=gamma, dt=dt, alpha=alpha)

            # Threshold mode
            Ez_gpu = CuArray(Float32.(Ez))
            te_thr = GPUThresholdTrotter(n, Ez_gpu; E0=E0, gamma=gamma, dt=dt, gap=gap)

            # a_z should match: (1-gamma)*alpha
            expected_a_z = (1.0 - gamma) * alpha
            @test isapprox(Float64(te_thr.a_z), expected_a_z; rtol=1e-5)

            # Evolve from multiple initial states
            for init_idx in [0, N÷4, N÷2, N-1]
                state_full = qADV.evolve(te_full, init_idx; trotter_steps=50)
                state_thr = qADV.evolve(te_thr, init_idx; trotter_steps=50)

                probs_full = abs2.(Array(state_full))
                probs_thr = abs2.(Array(state_thr))

                # TVD should be very small (only Float32 rounding differences)
                d = tvd(probs_full, probs_thr)
                @test d < 1e-4

                # Normalization preserved
                @test isapprox(sum(probs_thr), 1.0; atol=1e-4)
            end
        end
    end

    #======================================================================#
    # T3: Exact matrix exponentiation reference (small n)
    #======================================================================#
    @testset "T3: Exact exponentiation reference (n=$n)" for n in [6, 8, 10]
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

        Ez_gpu = CuArray(Float32.(Ez))
        te_thr = GPUThresholdTrotter(n, Ez_gpu; E0=E0, gamma=gamma, dt=dt, gap=gap)

        for init_idx in [0, N÷3, N-1]
            # Exact evolution
            psi_exact = zeros(ComplexF64, N)
            psi_exact[init_idx + 1] = 1.0
            psi_exact = U * psi_exact
            probs_exact = abs2.(psi_exact)

            # Threshold Trotter
            state_thr = qADV.evolve(te_thr, init_idx; trotter_steps=steps)
            probs_thr = abs2.(Array(state_thr))

            d = tvd(Float64.(probs_thr), probs_exact)
            # Trotter error + Float32 error; dt=0.05 with 20 steps is moderate
            @test d < 0.02
        end
    end

    #======================================================================#
    # T4: update_threshold shares Ez_gpu, changes alpha
    #======================================================================#
    @testset "T4: update_threshold" begin
        n = 12
        N = 1 << n
        rng = MersenneTwister(300)
        Ez = randn(rng, Float64, N)
        Ez_gpu = CuArray(Float32.(Ez))

        te1 = GPUThresholdTrotter(n, Ez_gpu; E0=0.0, gamma=0.5, dt=0.1)
        te2 = update_threshold(te1, -1.0)

        # Shared Ez_gpu reference
        @test te2.Ez_gpu === te1.Ez_gpu

        # Different count_good → different a_z
        @test te2.count_good != te1.count_good
        @test te2.a_z != te1.a_z

        # Different phase
        @test te2.phase_good_half != te1.phase_good_half

        # Both produce valid evolution
        state1 = qADV.evolve(te1, 0; trotter_steps=10)
        state2 = qADV.evolve(te2, 0; trotter_steps=10)
        @test isapprox(sum(abs2.(Array(state1))), 1.0; atol=1e-5)
        @test isapprox(sum(abs2.(Array(state2))), 1.0; atol=1e-5)

        # Different E0 → different probability distributions
        @test tvd(abs2.(Array(state1)), abs2.(Array(state2))) > 0.01
    end

    #======================================================================#
    # T5: Edge cases
    #======================================================================#
    @testset "T5: Edge cases" begin
        n = 10
        N = 1 << n
        rng = MersenneTwister(400)
        Ez = randn(rng, Float64, N)
        Ez_gpu = CuArray(Float32.(Ez))

        @testset "All states good (E0 = max)" begin
            E0 = maximum(Ez) + 1.0
            te = GPUThresholdTrotter(n, Ez_gpu; E0=E0, gamma=0.5, dt=0.1)
            @test te.count_good == N
            state = qADV.evolve(te, 0; trotter_steps=20)
            @test isapprox(sum(abs2.(Array(state))), 1.0; atol=1e-5)
        end

        @testset "All states bad (E0 = min - 1)" begin
            E0 = minimum(Ez) - 1.0
            te = GPUThresholdTrotter(n, Ez_gpu; E0=E0, gamma=0.5, dt=0.1)
            @test te.count_good == 0
            # With no good states, H_prob = 0, alpha defaults to 1.0
            # Evolution is pure H_mix (free diffusion)
            state = qADV.evolve(te, 0; trotter_steps=20)
            @test isapprox(sum(abs2.(Array(state))), 1.0; atol=1e-5)
        end

        @testset "Single good state" begin
            E0 = minimum(Ez)  # Only the minimum energy state is "good"
            te = GPUThresholdTrotter(n, Ez_gpu; E0=E0, gamma=0.5, dt=0.1)
            @test te.count_good >= 1  # At least the minimum
            state = qADV.evolve(te, 0; trotter_steps=20)
            @test isapprox(sum(abs2.(Array(state))), 1.0; atol=1e-5)
        end

        @testset "Zero evolution time" begin
            te = GPUThresholdTrotter(n, Ez_gpu; E0=0.0, gamma=0.5, dt=0.1)
            state = qADV.evolve(te, 42; trotter_steps=0)
            probs = abs2.(Array(state))
            @test probs[43] ≈ 1.0  atol=1e-10  # Still at initial state
        end
    end

    #======================================================================#
    # T6: VRAM savings (threshold has no phase_z_half array)
    #======================================================================#
    @testset "T6: VRAM comparison" begin
        n = 14
        N = 1 << n
        Ez = randn(Float64, N)
        Ez_gpu = CuArray(Float32.(Ez))

        te_full = GPUTrotter(n, Ez; gamma=0.5, dt=0.1)
        te_thr = GPUThresholdTrotter(n, Ez_gpu; E0=0.0, gamma=0.5, dt=0.1)

        # Full mode stores phase_z_half: N complex values
        phase_mem = sizeof(te_full.phase_z_half)  # N * sizeof(ComplexF32) = N * 8
        @test phase_mem == N * 8

        # Threshold mode: no phase array, just 2 complex scalars
        @test !hasproperty(te_thr, :phase_z_half)
        # Ez_gpu is shared, not additional cost of threshold mode
    end

    #======================================================================#
    # T7: Unitarity preservation over many steps
    #======================================================================#
    @testset "T7: Unitarity over many steps" begin
        n = 12
        N = 1 << n
        rng = MersenneTwister(500)
        Ez = randn(rng, Float64, N)
        Ez_gpu = CuArray(Float32.(Ez))

        te = GPUThresholdTrotter(n, Ez_gpu; E0=0.0, gamma=0.5, dt=0.1)
        state = CUDA.zeros(ComplexF32, N)
        CUDA.@allowscalar state[1] = ComplexF32(1.0)

        # Evolve in chunks and check norm at each checkpoint
        for chunk in 1:10
            qADV.evolve!(state, te; trotter_steps=100)
            norm_sq = Float64(sum(abs2, state))
            @test isapprox(norm_sq, 1.0; atol=1e-4)
        end
    end

    #======================================================================#
    # T8: Sampling from threshold state
    #======================================================================#
    @testset "T8: Sampling" begin
        n = 12
        N = 1 << n
        rng = MersenneTwister(600)
        Ez = randn(rng, Float64, N)
        Ez_gpu = CuArray(Float32.(Ez))

        te = GPUThresholdTrotter(n, Ez_gpu; E0=0.0, gamma=0.5, dt=0.1)
        state = qADV.evolve(te, 0; trotter_steps=50)

        # Sampling should work with the existing GPU sample function
        samples = qADV.sample(state, 1000; rng=MersenneTwister(42))
        @test length(samples) == 1000
        @test all(0 .<= samples .< N)

        # Samples should have reasonable entropy (not all the same)
        unique_count = length(unique(samples))
        @test unique_count > 10
    end

    #======================================================================#
    # T9: Consistency across dt refinement (Trotter convergence)
    #======================================================================#
    @testset "T9: Trotter convergence" begin
        n = 8
        N = 1 << n
        rng = MersenneTwister(700)
        Ez = randn(rng, Float64, N)
        Ez_gpu = CuArray(Float32.(Ez))
        E0 = 0.0
        gamma = 0.4
        t_total = 2.0

        # Coarse: dt=0.2, 10 steps
        te_coarse = GPUThresholdTrotter(n, Ez_gpu; E0=E0, gamma=gamma, dt=0.2)
        state_coarse = qADV.evolve(te_coarse, 0; trotter_steps=10)

        # Fine: dt=0.02, 100 steps
        te_fine = GPUThresholdTrotter(n, Ez_gpu; E0=E0, gamma=gamma, dt=0.02)
        state_fine = qADV.evolve(te_fine, 0; trotter_steps=100)

        # Very fine: dt=0.002, 1000 steps
        te_vfine = GPUThresholdTrotter(n, Ez_gpu; E0=E0, gamma=gamma, dt=0.002)
        state_vfine = qADV.evolve(te_vfine, 0; trotter_steps=1000)

        probs_coarse = abs2.(Array(state_coarse))
        probs_fine = abs2.(Array(state_fine))
        probs_vfine = abs2.(Array(state_vfine))

        tvd_coarse_fine = tvd(probs_coarse, probs_fine)
        tvd_fine_vfine = tvd(probs_fine, probs_vfine)

        # Trotter convergence: finer dt → closer to exact, so error should decrease
        @test tvd_fine_vfine < tvd_coarse_fine
    end

end

println("\nAll GPUThresholdTrotterEvolution tests passed!")
