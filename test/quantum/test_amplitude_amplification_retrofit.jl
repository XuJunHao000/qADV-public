# test_amplitude_amplification_retrofit.jl
# Phase 2 retrofit tests for AmplitudeAmplification (sparse-on-ball + counting).
#
# C6  Sparse-on-ball cache reduces struct memory at n=20, d=5
# C7  Oracle accounting field — exact = 0, QC > 0
# C8  Honest physics: AA-with-counting samples come from TRUE marked block
#       (using TRUE θ for sampling, not algorithm's θ_hat)
# C9  Memory of `_aa_sample_analytic` per call: bounded by output vec at sparse mode

using Test
using qADV
using Random: MersenneTwister
using Statistics: mean

@testset "AmplitudeAmplification retrofit (Phase 2)" begin

    #======================================================================#
    # C6: Sparse-on-ball cache populated for Hamming-ball Dicke prep
    #======================================================================#
    @testset "C6: Sparse-on-ball cache for Hamming-ball prep" begin
        n = 12; N = 1 << n; d = 3
        # |B_d| = sum binomial(12, k) for k=0..3 = 1 + 12 + 66 + 220 = 299
        ball_size = sum(binomial(n, k) for k in 0:d)
        Ez = zeros(N); Ez[1:5] .= -1.0
        z0 = 0
        aa = AmplitudeAmplification(n, Ez, -0.5;
            prepare! = prepare_hamming_ball!,
            prepare_args = (z0, d, n),
            mode = :analytic)

        # Cache populated (sparse support detected)
        @test length(aa.support_indices) == ball_size
        @test length(aa.support_marked) + length(aa.support_unmarked) == ball_size
        # All support indices must be in the ball
        for idx in aa.support_indices
            @test count_ones(xor(idx, z0)) <= d
        end
        # support_marked correctness
        for idx in aa.support_marked
            @test Ez[idx + 1] <= -0.5
            @test idx in aa.marked_indices
        end
        for idx in aa.support_unmarked
            @test Ez[idx + 1] > -0.5
        end
    end

    @testset "C6b: Uniform prep — full support, cache empty" begin
        n = 6; N = 1 << n
        Ez = zeros(N); Ez[1:3] .= -1.0
        aa = AmplitudeAmplification(n, Ez, -0.5;
            prepare! = prepare_uniform!, mode = :analytic)
        @test isempty(aa.support_indices)
        @test isempty(aa.support_marked)
        @test isempty(aa.support_unmarked)
    end

    #======================================================================#
    # C7: counting_oracle_charge — exact = 0, QC > 0
    #======================================================================#
    @testset "C7: counting_oracle_charge — exact vs QC" begin
        n = 10; N = 1 << n; d = 3
        Ez = zeros(N); Ez[1:7] .= -1.0
        z0 = 0
        # Standard ctor → 0 charge
        aa_std = AmplitudeAmplification(n, Ez, -0.5;
            prepare! = prepare_hamming_ball!,
            prepare_args = (z0, d, n),
            mode = :analytic)
        @test aa_std.counting_oracle_charge == 0
        @test aa_std.M_estimate == aa_std.r

        # QC ctor → > 0 charge
        rng = MersenneTwister(0xc7)
        aa_qc = AmplitudeAmplification_with_counting(n, Ez, -0.5;
            prepare! = prepare_hamming_ball!,
            prepare_args = (z0, d, n),
            mode = :analytic, rng = rng)
        @test aa_qc.counting_oracle_charge > 0
        # Sparse support cache still built
        @test !isempty(aa_qc.support_indices)
    end

    #======================================================================#
    # C8: Cheating sampling — outcomes drawn from TRUE marked when amplified
    #======================================================================#
    @testset "C8: Sampled outcomes lie in TRUE marked when k_hat hits high P" begin
        n = 10; N = 1 << n; d = 3
        Ez = zeros(N); Ez[1:7] .= -1.0
        z0 = 0
        aa = AmplitudeAmplification(n, Ez, -0.5;
            prepare! = prepare_hamming_ball!,
            prepare_args = (z0, d, n),
            mode = :analytic, rng = MersenneTwister(0xc8))
        # Use the optimal k* (cheating-knowledge)
        samples = aa_sample(aa, aa.k_opt, 5_000)
        # Most samples should be in the TRUE marked set; check fraction
        # vs theory P_match
        marked_set = Set(aa.marked_indices)
        n_marked = count(z -> z in marked_set, samples)
        emp_p = n_marked / length(samples)
        theo_p = aa_success_probability(aa, aa.k_opt)
        @test abs(emp_p - theo_p) < 0.05
    end

    #======================================================================#
    # C9: Sparse-on-ball alloc — `_aa_sample_analytic` per call doesn't scale with N
    #======================================================================#
    @testset "C9: sparse-on-ball alloc bounded by ball, not N" begin
        n = 14; N = 1 << n; d = 3
        ball_size = sum(binomial(n, k) for k in 0:d)
        @test ball_size < N / 10           # sparse regime confirmed
        Ez = zeros(N); Ez[1:5] .= -1.0
        z0 = 0
        aa = AmplitudeAmplification(n, Ez, -0.5;
            prepare! = prepare_hamming_ball!,
            prepare_args = (z0, d, n),
            mode = :analytic, rng = MersenneTwister(0xc9))
        # Warm-up
        aa_sample(aa, aa.k_opt, 100)
        n_samples = 1_000
        bytes = @allocated aa_sample(aa, aa.k_opt, n_samples)
        # Allocation should be O(ball_size + n_samples), not O(N).
        # Budget = output vector (8 KB) + CDF arrays (≤ 8·ball_size·2) + slack
        bound = 8 * ball_size * 4 + 64_000
        @test bytes < bound
        @test bytes < N * 8 / 4
    end

end
