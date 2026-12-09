#!/usr/bin/env julia
# test_hamming_shell_probability_gpu.jl
# Comprehensive GPU tests for HammingShellProbability.
#
# Test strategy:
#   1. GPU vs CPU consistency: random states, multiple n, multiple z0
#   2. Absolute correctness: hand-calculable states (not just "matches CPU")
#   3. Precision stress test: n=20 and n=24 with Float64 CPU as ground truth
#   4. Sanity checks: normalization, shell sizes, mathematical invariants
#   5. Complex phases
#   6. Integration with GPU Trotter evolution
#   7. Error handling

using Test
using CUDA
using qADV

@testset "HammingShellProbability GPU" begin

    # ------------------------------------------------------------------ #
    # 1. GPU vs CPU consistency
    # ------------------------------------------------------------------ #

    @testset "GPU vs CPU — basis state, n=6" begin
        n = 6; N = 1 << n
        state_cpu = zeros(ComplexF64, N)
        state_cpu[1] = 1.0
        state_gpu = CuVector{ComplexF32}(state_cpu)

        P_cpu = hamming_shell_probabilities(state_cpu, 0)
        P_gpu = hamming_shell_probabilities(state_gpu, 0)

        @test length(P_gpu) == n + 1
        for d in 0:n
            @test P_gpu[d+1] ≈ P_cpu[d+1] atol=1e-5
        end
    end

    @testset "GPU vs CPU — uniform superposition, n=8" begin
        n = 8; N = 1 << n
        state_cpu = fill(ComplexF64(1.0 / sqrt(N)), N)
        state_gpu = CuVector{ComplexF32}(state_cpu)

        P_cpu = hamming_shell_probabilities(state_cpu, 0)
        P_gpu = hamming_shell_probabilities(state_gpu, 0)

        for d in 0:n
            @test P_gpu[d+1] ≈ P_cpu[d+1] atol=1e-5
        end
        @test sum(P_gpu) ≈ 1.0 atol=1e-4
    end

    @testset "GPU vs CPU — random state, n=10, multiple z0" begin
        n = 10; N = 1 << n
        state_cpu = randn(ComplexF64, N)
        state_cpu ./= sqrt(sum(abs2, state_cpu))
        state_gpu = CuVector{ComplexF32}(state_cpu)

        for z0 in [0, 17, N÷2, N-1]
            P_cpu = hamming_shell_probabilities(state_cpu, z0)
            P_gpu = hamming_shell_probabilities(state_gpu, z0)

            for d in 0:n
                @test P_gpu[d+1] ≈ P_cpu[d+1] atol=1e-4
            end
            @test sum(P_gpu) ≈ 1.0 atol=1e-3
        end
    end

    @testset "GPU vs CPU — single shell function, n=8" begin
        n = 8; N = 1 << n
        state_cpu = randn(ComplexF64, N)
        state_cpu ./= sqrt(sum(abs2, state_cpu))
        state_gpu = CuVector{ComplexF32}(state_cpu)

        z0 = 42
        for d in [0, 1, 3, n÷2, n]
            p_cpu = hamming_shell_probability(state_cpu, z0, d)
            p_gpu = hamming_shell_probability(state_gpu, z0, d)
            @test p_gpu ≈ p_cpu atol=1e-4
        end
    end

    @testset "GPU vs CPU — marked_transfer_probability" begin
        n = 8; N = 1 << n
        state_cpu = randn(ComplexF64, N)
        state_cpu ./= sqrt(sum(abs2, state_cpu))
        state_gpu = CuVector{ComplexF32}(state_cpu)

        marked = [3, 15, 100, 200]
        p_cpu = marked_transfer_probability(state_cpu, marked)
        p_gpu = marked_transfer_probability(state_gpu, marked)
        @test p_gpu ≈ p_cpu atol=1e-5

        @test marked_transfer_probability(state_gpu, Int[]) ≈ 0.0
    end

    @testset "GPU vs CPU — survival_probability" begin
        n = 8; N = 1 << n
        state_cpu = randn(ComplexF64, N)
        state_cpu ./= sqrt(sum(abs2, state_cpu))
        state_gpu = CuVector{ComplexF32}(state_cpu)

        for z0 in [0, 1, 127, 255]
            p_cpu = survival_probability(state_cpu, z0)
            p_gpu = survival_probability(state_gpu, z0)
            @test p_gpu ≈ p_cpu atol=1e-5
        end
    end

    # ------------------------------------------------------------------ #
    # 2. Absolute correctness (not just "matches CPU")
    # ------------------------------------------------------------------ #

    @testset "absolute — basis state probabilities" begin
        n = 6; N = 1 << n
        z_state = 0b101010
        state_gpu = CUDA.zeros(ComplexF32, N)
        # Set one element on GPU
        state_cpu_temp = zeros(ComplexF32, N)
        state_cpu_temp[z_state + 1] = 1.0f0
        state_gpu = CuVector(state_cpu_temp)

        # From z0=0: d = popcount(0b101010) = 3
        @test hamming_shell_probability(state_gpu, 0, 3) ≈ 1.0 atol=1e-6
        @test hamming_shell_probability(state_gpu, 0, 0) ≈ 0.0 atol=1e-6

        # From z0=0b101010 (same): d=0
        @test hamming_shell_probability(state_gpu, z_state, 0) ≈ 1.0 atol=1e-6
    end

    @testset "absolute — uniform superposition exact values" begin
        n = 6; N = 1 << n
        state_cpu = fill(ComplexF64(1.0 / sqrt(N)), N)
        state_gpu = CuVector{ComplexF32}(state_cpu)

        P = hamming_shell_probabilities(state_gpu, 0)
        for d in 0:n
            expected = binomial(n, d) / N
            @test P[d+1] ≈ expected atol=1e-5
        end
    end

    @testset "absolute — complex phase state" begin
        n = 4; N = 1 << n
        state_cpu = zeros(ComplexF64, N)
        state_cpu[1] = 1.0 / sqrt(3)
        state_cpu[2] = im / sqrt(3)              # d=1 from z0=0
        state_cpu[3] = exp(im * π/3) / sqrt(3)   # d=1 from z0=0

        state_gpu = CuVector{ComplexF32}(state_cpu)

        @test hamming_shell_probability(state_gpu, 0, 0) ≈ 1/3 atol=1e-5
        @test hamming_shell_probability(state_gpu, 0, 1) ≈ 2/3 atol=1e-5
        @test hamming_shell_probability(state_gpu, 0, 2) ≈ 0.0 atol=1e-5
    end

    # ------------------------------------------------------------------ #
    # 3. Precision stress tests (large n)
    # ------------------------------------------------------------------ #

    @testset "precision — n=14, GPU Float64 accumulation vs CPU Float64" begin
        n = 14; N = 1 << n
        state_cpu = randn(ComplexF64, N)
        state_cpu ./= sqrt(sum(abs2, state_cpu))
        state_gpu = CuVector{ComplexF32}(state_cpu)

        z0 = 1000
        P_cpu = hamming_shell_probabilities(state_cpu, z0)
        P_gpu = hamming_shell_probabilities(state_gpu, z0)

        # Normalization: GPU uses Float64 bins, should be very accurate
        @test sum(P_gpu) ≈ 1.0 atol=1e-4
        # Per-bin accuracy (limited by ComplexF32 input, not accumulation)
        for d in 0:n
            @test P_gpu[d+1] ≈ P_cpu[d+1] atol=1e-3
        end
    end

    @testset "precision — n=20, normalization and per-bin accuracy" begin
        n = 20; N = 1 << n  # 1M states
        state_cpu = randn(ComplexF64, N)
        state_cpu ./= sqrt(sum(abs2, state_cpu))
        state_gpu = CuVector{ComplexF32}(state_cpu)

        z0 = 54321
        P_cpu = hamming_shell_probabilities(state_cpu, z0)
        P_gpu = hamming_shell_probabilities(state_gpu, z0)

        # Normalization: our Float64 per-block accumulation should maintain precision
        @test sum(P_gpu) ≈ 1.0 atol=1e-3

        # Per-bin: check the largest bins (d ≈ n/2) where most states accumulate
        for d in [0, 1, n÷4, n÷2, 3n÷4, n-1, n]
            # Float32 input means individual abs2 values have ~1e-7 relative error
            # With ~C(20,10) ≈ 184756 terms in the d=10 bin, accumulated error ~ √184756 × 1e-7 ≈ 4e-5
            @test P_gpu[d+1] ≈ P_cpu[d+1] atol=max(1e-5, P_cpu[d+1] * 1e-2)
        end
    end

    @testset "precision — n=20 uniform superposition exact bins" begin
        n = 20; N = 1 << n
        state_cpu = fill(ComplexF64(1.0 / sqrt(N)), N)
        state_gpu = CuVector{ComplexF32}(state_cpu)

        P_gpu = hamming_shell_probabilities(state_gpu, 0)

        # Each bin should be C(n,d)/2^n
        for d in [0, 1, 5, 10, 15, 19, 20]
            expected = binomial(n, d) / N
            @test P_gpu[d+1] ≈ expected atol=max(1e-6, expected * 0.01)
        end
        @test sum(P_gpu) ≈ 1.0 atol=1e-4
    end

    # ------------------------------------------------------------------ #
    # 4. Sanity checks: mathematical invariants
    # ------------------------------------------------------------------ #

    @testset "sanity — shell sizes via uniform state" begin
        n = 8; N = 1 << n
        state_gpu = CUDA.fill(ComplexF32(1.0f0 / sqrt(Float32(N))), N)

        P = hamming_shell_probabilities(state_gpu, 0)
        for d in 0:n
            @test P[d+1] ≈ binomial(n, d) / N atol=1e-5
        end
    end

    @testset "sanity — d=0 equals survival, d=n equals complement" begin
        n = 8; N = 1 << n
        state_cpu = randn(ComplexF64, N)
        state_cpu ./= sqrt(sum(abs2, state_cpu))
        state_gpu = CuVector{ComplexF32}(state_cpu)

        z0 = 42
        P = hamming_shell_probabilities(state_gpu, z0)
        @test P[1] ≈ survival_probability(state_gpu, z0) atol=1e-5
        # d=n shell: only the complement state
        complement = z0 ⊻ (N - 1)
        p_complement = Float64(abs2(Array(state_gpu[complement+1:complement+1])[1]))
        @test P[n+1] ≈ p_complement atol=1e-5
    end

    @testset "sanity — marked at known d equals shell probability" begin
        n = 6; N = 1 << n
        state_cpu = randn(ComplexF64, N)
        state_cpu ./= sqrt(sum(abs2, state_cpu))
        state_gpu = CuVector{ComplexF32}(state_cpu)

        z0 = 0
        for d in [1, 2, 3]
            shell_states = [z for z in 0:N-1 if count_ones(z ⊻ z0) == d]
            p_shell = hamming_shell_probability(state_gpu, z0, d)
            p_marked = marked_transfer_probability(state_gpu, shell_states)
            @test p_shell ≈ p_marked atol=1e-4
        end
    end

    @testset "sanity — P_survive + P_transfer(all others) = 1" begin
        n = 8; N = 1 << n
        state_cpu = randn(ComplexF64, N)
        state_cpu ./= sqrt(sum(abs2, state_cpu))
        state_gpu = CuVector{ComplexF32}(state_cpu)

        z0 = 100
        p_survive = survival_probability(state_gpu, z0)
        all_others = [z for z in 0:N-1 if z != z0]
        p_others = marked_transfer_probability(state_gpu, all_others)
        @test p_survive + p_others ≈ 1.0 atol=1e-3
    end

    # ------------------------------------------------------------------ #
    # 5. Integration with GPU Trotter evolution
    # ------------------------------------------------------------------ #

    @testset "integration — GPU Trotter evolve then measure" begin
        n = 10; N = 1 << n

        # Threshold oracle: 2 marked states
        Ez_cpu = zeros(Float64, N)
        Ez_cpu[1] = -1.0     # z0 = 0
        Ez_cpu[2] = -1.0     # z_target = 1 (d=1)

        Ez_gpu = CuVector{Float32}(Ez_cpu)

        c = 2.0; dt = 0.01
        B_perp = c / sqrt(n)

        # Build GPU evolution engine
        CUDAExt = Base.get_extension(qADV, :qADVCUDAExt)
        GPUThresholdTrotter = CUDAExt.GPUThresholdTrotterEvolution

        te_gpu = GPUThresholdTrotter(n, Ez_gpu; E0=-0.5, c=c, dt=dt)

        # Evolve from |z0=0⟩
        state_gpu = CUDA.zeros(ComplexF32, N)
        state_cpu_init = zeros(ComplexF32, N)
        state_cpu_init[1] = 1.0f0
        copyto!(state_gpu, state_cpu_init)

        evolve!(state_gpu, te_gpu; trotter_steps=300)

        # Measure
        P = hamming_shell_probabilities(state_gpu, 0)
        @test sum(P) ≈ 1.0 atol=1e-2  # Float32 Trotter + measurement
        @test all(p -> p >= -1e-5, P)

        # Some probability should have transferred
        p_survive = survival_probability(state_gpu, 0)
        @test p_survive < 1.0
        @test p_survive > 0.0

        p_target = marked_transfer_probability(state_gpu, [1])
        @test p_target >= 0.0
        @test p_target <= 1.0
    end

    # ------------------------------------------------------------------ #
    # 6. Error handling
    # ------------------------------------------------------------------ #

    @testset "GPU error handling" begin
        state_gpu = CUDA.zeros(ComplexF32, 16)

        @test_throws ArgumentError hamming_shell_probability(state_gpu, 0, 5)  # d > n
        @test_throws ArgumentError hamming_shell_probability(state_gpu, 16, 0) # z0 too large
        @test_throws ArgumentError hamming_shell_probabilities(state_gpu, 16)
        @test_throws ArgumentError survival_probability(state_gpu, 16)
        @test_throws ArgumentError marked_transfer_probability(state_gpu, [16])
    end

end
