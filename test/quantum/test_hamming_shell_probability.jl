#!/usr/bin/env julia
# test_hamming_shell_probability.jl
# Comprehensive tests for HammingShellProbability module (CPU).
#
# Test strategy:
#   1. Absolute correctness: hand-calculable states with known exact answers
#   2. Consistency: all-at-once vs one-by-one, normalization invariants
#   3. Complex phases: verify abs2 handles complex amplitudes correctly
#   4. Multithreaded path: n=18 to trigger nthreads()>1 && N>=2^16 branch
#   5. Edge cases and error handling
#   6. Integration with Trotter evolution: evolve then measure

using Test
using qADV

@testset "HammingShellProbability CPU" begin

    # ------------------------------------------------------------------ #
    # 1. hamming_shell_probability: single shell, absolute correctness
    # ------------------------------------------------------------------ #

    @testset "single shell — basis state |0...0⟩" begin
        n = 4; N = 1 << n
        state = zeros(ComplexF64, N)
        state[1] = 1.0  # |0000⟩

        # From z0=0: all probability at d=0
        @test hamming_shell_probability(state, 0, 0) ≈ 1.0
        for d in 1:n
            @test hamming_shell_probability(state, 0, d) ≈ 0.0
        end

        # From z0=15 (|1111⟩): |0000⟩ is at d=4
        @test hamming_shell_probability(state, 15, 4) ≈ 1.0
        @test hamming_shell_probability(state, 15, 0) ≈ 0.0

        # From z0=3 (|0011⟩): |0000⟩ is at d=2
        @test hamming_shell_probability(state, 3, 2) ≈ 1.0
        @test hamming_shell_probability(state, 3, 0) ≈ 0.0
    end

    @testset "single shell — basis state |1010...⟩ with large z0" begin
        # Test XOR correctness for non-trivial z0 values
        n = 8; N = 1 << n
        z_state = 0b10101010  # alternating bits
        state = zeros(ComplexF64, N)
        state[z_state + 1] = 1.0

        # From z0 = 0b10101010 (same): d=0
        @test hamming_shell_probability(state, z_state, 0) ≈ 1.0

        # From z0 = 0b01010101 (complement): d=8
        @test hamming_shell_probability(state, 0b01010101, 8) ≈ 1.0

        # From z0 = 0b10101011 (1 bit different): d=1
        @test hamming_shell_probability(state, 0b10101011, 1) ≈ 1.0

        # From z0 = 0b00000000: popcount(0b10101010) = 4
        @test hamming_shell_probability(state, 0, 4) ≈ 1.0

        # z0 = max value 255
        z0_max = N - 1
        d_expected = count_ones(z_state ⊻ z0_max)
        @test hamming_shell_probability(state, z0_max, d_expected) ≈ 1.0
    end

    @testset "single shell — uniform superposition" begin
        # |ψ⟩ = (1/√N) Σ|z⟩: P_d = C(n,d) / 2^n for any z0
        n = 4; N = 1 << n
        state = fill(ComplexF64(1.0 / sqrt(N)), N)

        for d in 0:n
            expected = binomial(n, d) / N
            @test hamming_shell_probability(state, 0, d) ≈ expected atol=1e-14
            @test hamming_shell_probability(state, 7, d) ≈ expected atol=1e-14
            @test hamming_shell_probability(state, N-1, d) ≈ expected atol=1e-14
        end
    end

    @testset "single shell — two-state superposition (real)" begin
        n = 4; N = 1 << n
        state = zeros(ComplexF64, N)
        state[1] = 1/sqrt(2)    # |0000⟩ = 0
        state[4] = 1/sqrt(2)    # |0011⟩ = 3

        # From z0=0: |0000⟩ at d=0, |0011⟩ at d=2
        @test hamming_shell_probability(state, 0, 0) ≈ 0.5
        @test hamming_shell_probability(state, 0, 1) ≈ 0.0
        @test hamming_shell_probability(state, 0, 2) ≈ 0.5
        @test hamming_shell_probability(state, 0, 3) ≈ 0.0
        @test hamming_shell_probability(state, 0, 4) ≈ 0.0
    end

    @testset "single shell — complex amplitudes" begin
        # Verify abs2 handles complex phases correctly
        # |ψ⟩ = (1 + i·|0001⟩ + e^{iπ/3}·|0010⟩) / √3
        n = 4; N = 1 << n
        state = zeros(ComplexF64, N)
        state[1] = 1.0 / sqrt(3)                      # |0000⟩, d=0 from z0=0
        state[2] = im / sqrt(3)                        # |0001⟩, d=1 from z0=0
        state[3] = exp(im * π/3) / sqrt(3)             # |0010⟩, d=1 from z0=0

        # d=0: |1/√3|² = 1/3
        @test hamming_shell_probability(state, 0, 0) ≈ 1/3 atol=1e-14

        # d=1: |i/√3|² + |e^{iπ/3}/√3|² = 1/3 + 1/3 = 2/3
        @test hamming_shell_probability(state, 0, 1) ≈ 2/3 atol=1e-14

        # d=2,3,4: no probability
        @test hamming_shell_probability(state, 0, 2) ≈ 0.0
        @test hamming_shell_probability(state, 0, 3) ≈ 0.0
        @test hamming_shell_probability(state, 0, 4) ≈ 0.0
    end

    @testset "single shell — complex phases do not affect abs2" begin
        # Two states with same |amplitude| but different phases should give same P_d
        n = 6; N = 1 << n
        state_real = zeros(ComplexF64, N)
        state_complex = zeros(ComplexF64, N)

        # Scatter 5 amplitudes at known distances with different phases
        indices = [0, 1, 3, 7, 15]  # d from z0=0: 0, 1, 2, 3, 4
        for (k, z) in enumerate(indices)
            state_real[z+1] = 1.0 / sqrt(5)
            state_complex[z+1] = exp(im * 2π * k / 7) / sqrt(5)  # random phases
        end

        for d in 0:n
            @test hamming_shell_probability(state_real, 0, d) ≈
                  hamming_shell_probability(state_complex, 0, d) atol=1e-14
        end
    end

    # ------------------------------------------------------------------ #
    # 2. hamming_shell_probabilities: all shells at once
    # ------------------------------------------------------------------ #

    @testset "all shells — basis state" begin
        n = 4; N = 1 << n
        state = zeros(ComplexF64, N)
        state[1] = 1.0

        P = hamming_shell_probabilities(state, 0)
        @test length(P) == n + 1
        @test P[1] ≈ 1.0
        @test all(P[2:end] .≈ 0.0)
        @test sum(P) ≈ 1.0
    end

    @testset "all shells — uniform superposition, multiple n" begin
        for n in [4, 6, 8]
            N = 1 << n
            state = fill(ComplexF64(1.0 / sqrt(N)), N)

            P = hamming_shell_probabilities(state, 0)
            for d in 0:n
                @test P[d+1] ≈ binomial(n, d) / N atol=1e-13
            end
            @test sum(P) ≈ 1.0 atol=1e-13
        end
    end

    @testset "all shells — consistency with single shell" begin
        # Random state: all-at-once must match one-by-one exactly
        n = 6; N = 1 << n
        state = randn(ComplexF64, N)
        state ./= sqrt(sum(abs2, state))

        for z0 in [0, 13, N-1]
            P = hamming_shell_probabilities(state, z0)
            for d in 0:n
                @test P[d+1] ≈ hamming_shell_probability(state, z0, d) atol=1e-13
            end
            @test sum(P) ≈ 1.0 atol=1e-12
        end
    end

    @testset "all shells — normalization and non-negativity" begin
        for n in [4, 8, 10, 12]
            N = 1 << n
            state = randn(ComplexF64, N)
            state ./= sqrt(sum(abs2, state))

            for z0 in [0, N÷3, N-1]
                P = hamming_shell_probabilities(state, z0)
                @test sum(P) ≈ 1.0 atol=1e-11
                @test all(p -> p >= -1e-15, P)  # non-negative (allow tiny FP noise)
                @test length(P) == n + 1
            end
        end
    end

    @testset "all shells — z0 invariance of distribution shape for uniform state" begin
        # For uniform state, P_d should be independent of z0
        n = 6; N = 1 << n
        state = fill(ComplexF64(1.0 / sqrt(N)), N)

        P0 = hamming_shell_probabilities(state, 0)
        P17 = hamming_shell_probabilities(state, 17)
        P63 = hamming_shell_probabilities(state, N-1)

        for d in 0:n
            @test P0[d+1] ≈ P17[d+1] atol=1e-14
            @test P0[d+1] ≈ P63[d+1] atol=1e-14
        end
    end

    # ------------------------------------------------------------------ #
    # 3. Multithreaded path (n≥16 triggers threaded branch)
    # ------------------------------------------------------------------ #

    @testset "multithreaded — n=18 correctness" begin
        # n=18: N=262144 > 2^16=65536, triggers threaded branch if nthreads()>1
        n = 18; N = 1 << n
        state = randn(ComplexF64, N)
        state ./= sqrt(sum(abs2, state))

        z0 = 12345
        P = hamming_shell_probabilities(state, z0)

        # Verify normalization
        @test sum(P) ≈ 1.0 atol=1e-10
        @test all(p -> p >= -1e-15, P)

        # Cross-check: single-shell for a few d values
        for d in [0, 1, 5, 9, n÷2, n]
            @test P[d+1] ≈ hamming_shell_probability(state, z0, d) atol=1e-12
        end
    end

    @testset "multithreaded — n=18 uniform superposition exact" begin
        n = 18; N = 1 << n
        state = fill(ComplexF64(1.0 / sqrt(N)), N)

        P = hamming_shell_probabilities(state, 0)
        # Check several d values against exact binomial
        for d in [0, 1, 2, 9, n÷2, n-1, n]
            expected = binomial(n, d) / N
            @test P[d+1] ≈ expected atol=1e-12
        end
        @test sum(P) ≈ 1.0 atol=1e-12
    end

    # ------------------------------------------------------------------ #
    # 4. marked_transfer_probability
    # ------------------------------------------------------------------ #

    @testset "marked transfer — known state" begin
        n = 4; N = 1 << n
        state = zeros(ComplexF64, N)
        state[1] = 1/sqrt(3)   # |0000⟩ = 0
        state[4] = 1/sqrt(3)   # |0011⟩ = 3
        state[16] = 1/sqrt(3)  # |1111⟩ = 15

        @test marked_transfer_probability(state, [3]) ≈ 1/3 atol=1e-14
        @test marked_transfer_probability(state, [3, 15]) ≈ 2/3 atol=1e-14
        @test marked_transfer_probability(state, [0, 3, 15]) ≈ 1.0 atol=1e-14
        @test marked_transfer_probability(state, Int[]) ≈ 0.0
    end

    @testset "marked transfer — complex amplitudes" begin
        n = 4; N = 1 << n
        state = zeros(ComplexF64, N)
        state[1] = (1 + im) / 2        # |0.5|² = 0.5
        state[6] = (1 - im) / 2        # |0.5|² = 0.5

        @test marked_transfer_probability(state, [0]) ≈ 0.5 atol=1e-14
        @test marked_transfer_probability(state, [5]) ≈ 0.5 atol=1e-14
        @test marked_transfer_probability(state, [0, 5]) ≈ 1.0 atol=1e-14
    end

    @testset "marked transfer — unmarked states give zero" begin
        n = 6; N = 1 << n
        state = zeros(ComplexF64, N)
        state[1] = 1.0  # only |000000⟩

        @test marked_transfer_probability(state, [1, 2, 3, 10, 63]) ≈ 0.0
    end

    # ------------------------------------------------------------------ #
    # 5. survival_probability
    # ------------------------------------------------------------------ #

    @testset "survival — real amplitudes" begin
        n = 4; N = 1 << n
        state = zeros(ComplexF64, N)
        state[1] = 0.8 + 0.0im
        state[4] = 0.6 + 0.0im

        @test survival_probability(state, 0) ≈ 0.64
        @test survival_probability(state, 3) ≈ 0.36
        @test survival_probability(state, 5) ≈ 0.0
    end

    @testset "survival — complex amplitudes" begin
        n = 4; N = 1 << n
        state = zeros(ComplexF64, N)
        state[1] = (0.6 + 0.8im)   # |0.6+0.8i|² = 0.36+0.64 = 1.0

        @test survival_probability(state, 0) ≈ 1.0 atol=1e-14
    end

    @testset "survival — consistency with shell d=0" begin
        n = 8; N = 1 << n
        state = randn(ComplexF64, N)
        state ./= sqrt(sum(abs2, state))

        for z0 in [0, 42, N-1]
            @test survival_probability(state, z0) ≈ hamming_shell_probability(state, z0, 0) atol=1e-14
        end
    end

    # ------------------------------------------------------------------ #
    # 6. n=2 exhaustive (hand-calculable, every state verified)
    # ------------------------------------------------------------------ #

    @testset "n=2 exhaustive" begin
        # States: |00⟩=0, |01⟩=1, |10⟩=2, |11⟩=3
        # Hamming distances from z0=0: d=0:{0}, d=1:{1,2}, d=2:{3}

        state = ComplexF64[1, im, 1, im] ./ 2.0

        P = hamming_shell_probabilities(state, 0)
        @test P[1] ≈ 0.25   # d=0: |1/2|² = 0.25
        @test P[2] ≈ 0.50   # d=1: |i/2|² + |1/2|² = 0.25 + 0.25
        @test P[3] ≈ 0.25   # d=2: |i/2|² = 0.25

        # From z0=3 (|11⟩): Hamming distances reversed for this state
        # d=0 from 3: {3} → |i/2|² = 0.25
        # d=1 from 3: {1,2} → |i/2|² + |1/2|² = 0.50
        # d=2 from 3: {0} → |1/2|² = 0.25
        P3 = hamming_shell_probabilities(state, 3)
        @test P3[1] ≈ 0.25
        @test P3[2] ≈ 0.50
        @test P3[3] ≈ 0.25

        # From z0=1: d=0:{1}, d=1:{0,3}, d=2:{2}
        # d=0: |i/2|² = 0.25
        # d=1: |1/2|² + |i/2|² = 0.25 + 0.25 = 0.50
        # d=2: |1/2|² = 0.25
        P1 = hamming_shell_probabilities(state, 1)
        @test P1[1] ≈ 0.25
        @test P1[2] ≈ 0.50
        @test P1[3] ≈ 0.25
    end

    # ------------------------------------------------------------------ #
    # 7. Integration test: Trotter evolution + measurement
    # ------------------------------------------------------------------ #

    @testset "integration — evolve then measure" begin
        # Construct threshold oracle: 2 marked states at Hamming distance 1
        n = 8; N = 1 << n
        z0 = 0
        z_target = 1  # d=1 from z0

        # Energy: marked states have -1, rest have 0
        Ez = zeros(Float64, N)
        Ez[z0 + 1] = -1.0
        Ez[z_target + 1] = -1.0

        c = 2.0
        dt = 0.01

        # Create evolution engine
        te = ExactTrotterEvolution(n, Ez; c=c, dt=dt)

        # Initial state |z0⟩
        state = zeros(ComplexF64, N)
        state[z0 + 1] = 1.0

        # Evolve for some time
        evolve!(state, te; steps=200)  # t = 2.0

        # Measure: state should still be normalized
        P = hamming_shell_probabilities(state, z0)
        @test sum(P) ≈ 1.0 atol=1e-10
        @test all(p -> p >= -1e-15, P)

        # Some probability should have left z0 (横场 causes spreading)
        @test survival_probability(state, z0) < 1.0

        # Transfer probability to target
        p_target = marked_transfer_probability(state, [z_target])
        @test p_target >= 0.0
        @test p_target <= 1.0

        # Consistency: P_survive + P_transfer + P_rest ≈ 1
        p_survive = survival_probability(state, z0)
        p_rest = 1.0 - p_survive - p_target
        @test p_rest >= -1e-10  # non-negative (FP tolerance)

        # Shell probability at d=1 should include z_target's probability
        @test P[2] >= p_target  # P[2] = P_{d=1} ≥ P(z_target) since z_target ∈ d=1 shell
    end

    @testset "integration — evolve preserves normalization over many steps" begin
        n = 10; N = 1 << n
        Ez = zeros(Float64, N)
        Ez[1] = -1.0  # single marked state

        te = ExactTrotterEvolution(n, Ez; c=1.5, dt=0.01)
        state = zeros(ComplexF64, N)
        state[1] = 1.0

        # Evolve 1000 steps (t=10.0) and check normalization at each checkpoint
        for _ in 1:10
            evolve!(state, te; steps=100)
            P = hamming_shell_probabilities(state, 0)
            @test sum(P) ≈ 1.0 atol=1e-9
        end
    end

    # ------------------------------------------------------------------ #
    # 8. Sanity checks: mathematical invariants from definitions
    # ------------------------------------------------------------------ #

    @testset "sanity — shell sizes sum to 2^n" begin
        # Σ_d C(n,d) = 2^n: the number of states in all shells equals total states
        # Verified by: basis state at each z → P_d = delta(d, 0) → one state per shell query
        # But more directly: for uniform state, P_d = C(n,d)/2^n, so Σ P_d = 1
        for n in [2, 4, 6, 8, 10]
            N = 1 << n
            state = fill(ComplexF64(1.0 / sqrt(N)), N)
            P = hamming_shell_probabilities(state, 0)

            # Each P_d should be exactly C(n,d)/2^n
            for d in 0:n
                @test P[d+1] ≈ binomial(n, d) / N atol=1e-13
            end

            # This implicitly verifies that each shell contains exactly C(n,d) states
            # because P_d = C(n,d) × (1/N) when all amplitudes are equal
        end
    end

    @testset "sanity — XOR commutativity: P(z0→d) uses z⊻z0 correctly" begin
        # popcount(a ⊻ b) = popcount(b ⊻ a): Hamming distance is symmetric
        # Test: measuring from z0=A with state at B should give same d
        # as measuring from z0=B with state at A
        n = 8; N = 1 << n

        a = 0b11001010
        b = 0b00110101
        d_ab = count_ones(a ⊻ b)  # = 8 (all bits different? let me check: 11001010 ⊻ 00110101 = 11111111 = 8)

        state_at_a = zeros(ComplexF64, N)
        state_at_a[a + 1] = 1.0

        state_at_b = zeros(ComplexF64, N)
        state_at_b[b + 1] = 1.0

        # State at A, measure from z0=B: should find probability at d=d_ab
        @test hamming_shell_probability(state_at_a, b, d_ab) ≈ 1.0
        # State at B, measure from z0=A: same d
        @test hamming_shell_probability(state_at_b, a, d_ab) ≈ 1.0
    end

    @testset "sanity — P_survive + P_transfer = P_d=0 + Σ_{d>0} P_d = 1" begin
        # For any state: survival + transfer to all non-z0 states = 1
        n = 8; N = 1 << n
        state = randn(ComplexF64, N)
        state ./= sqrt(sum(abs2, state))

        z0 = 42
        p_survive = survival_probability(state, z0)
        all_others = [z for z in 0:N-1 if z != z0]
        p_others = marked_transfer_probability(state, all_others)

        @test p_survive + p_others ≈ 1.0 atol=1e-12
    end

    @testset "sanity — marked_transfer at known d equals shell probability" begin
        # If all marked states are at distance d, marked_transfer = shell probability
        n = 6; N = 1 << n
        state = randn(ComplexF64, N)
        state ./= sqrt(sum(abs2, state))

        z0 = 0
        for d in [1, 2, 3]
            # All states at Hamming distance d from z0=0
            shell_states = [z for z in 0:N-1 if count_ones(z ⊻ z0) == d]
            @test length(shell_states) == binomial(n, d)  # sanity: shell size = C(n,d)

            p_shell = hamming_shell_probability(state, z0, d)
            p_marked = marked_transfer_probability(state, shell_states)
            @test p_shell ≈ p_marked atol=1e-13
        end
    end

    @testset "sanity — d=n shell has exactly 1 state (bit complement)" begin
        for n in [4, 6, 8, 10]
            N = 1 << n
            z0 = 0
            complement = N - 1  # all 1s

            state = zeros(ComplexF64, N)
            state[complement + 1] = 1.0

            # Only d=n should have probability
            P = hamming_shell_probabilities(state, z0)
            @test P[n + 1] ≈ 1.0
            for d in 0:n-1
                @test P[d+1] ≈ 0.0
            end

            # The complement of any z0 is z0 ⊻ (2^n - 1)
            z0_other = 37 % N
            complement_other = z0_other ⊻ (N - 1)
            state2 = zeros(ComplexF64, N)
            state2[complement_other + 1] = 1.0
            @test hamming_shell_probability(state2, z0_other, n) ≈ 1.0
        end
    end

    @testset "sanity — unnormalized state gives unnormalized probability" begin
        # Function should NOT assume state is normalized — just sum abs2
        n = 4; N = 1 << n
        state = fill(ComplexF64(2.0), N)  # norm = 4*16 = 64

        P = hamming_shell_probabilities(state, 0)
        @test sum(P) ≈ 4.0 * N  atol=1e-10  # = |2|² × 16 = 64
        @test P[1] ≈ 4.0  # d=0: 1 state × |2|² = 4
        @test P[2] ≈ 4.0 * binomial(n, 1)  # d=1: 4 states × 4 = 16
    end

    # ------------------------------------------------------------------ #
    # 9. Edge cases and error handling
    # ------------------------------------------------------------------ #

    @testset "error handling — argument validation" begin
        state = zeros(ComplexF64, 16)
        state[1] = 1.0

        # d out of range
        @test_throws ArgumentError hamming_shell_probability(state, 0, -1)
        @test_throws ArgumentError hamming_shell_probability(state, 0, 5)

        # z0 out of range
        @test_throws ArgumentError hamming_shell_probability(state, 16, 0)
        @test_throws ArgumentError hamming_shell_probability(state, -1, 0)
        @test_throws ArgumentError hamming_shell_probabilities(state, 16)
        @test_throws ArgumentError hamming_shell_probabilities(state, -1)
        @test_throws ArgumentError survival_probability(state, 16)
        @test_throws ArgumentError survival_probability(state, -1)

        # marked index out of range
        @test_throws ArgumentError marked_transfer_probability(state, [16])
        @test_throws ArgumentError marked_transfer_probability(state, [-1])

        # Non-power-of-2 state length
        @test_throws ArgumentError hamming_shell_probability(ones(ComplexF64, 15), 0, 0)
        @test_throws ArgumentError hamming_shell_probabilities(ones(ComplexF64, 15), 0)
    end

    @testset "edge case — n=1 (2 states)" begin
        state = ComplexF64[1/sqrt(2), 1/sqrt(2)]
        P = hamming_shell_probabilities(state, 0)
        @test length(P) == 2
        @test P[1] ≈ 0.5
        @test P[2] ≈ 0.5
    end

    @testset "edge case — d=0 equals survival, d=n equals complement" begin
        n = 6; N = 1 << n
        state = randn(ComplexF64, N)
        state ./= sqrt(sum(abs2, state))

        z0 = 21
        @test hamming_shell_probability(state, z0, 0) ≈ survival_probability(state, z0) atol=1e-14
        @test hamming_shell_probability(state, z0, n) ≈ abs2(state[(z0 ⊻ (N-1)) + 1]) atol=1e-14
    end

end
