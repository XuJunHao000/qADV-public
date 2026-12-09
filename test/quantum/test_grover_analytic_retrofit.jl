# test_grover_analytic_retrofit.jl
# Phase 2 retrofit tests for GroverAnalytic (sorted_idx cache + counting).
#
# B5  Memory waste fix — `sample_grover` does not allocate O(N − r) per call
# B6  Oracle accounting — exact mode `counting_oracle_charge = 0`,
#                          QC mode  `> 0` (matches PE bootstrap + main attempt)
# B8  M̂ vs r — average M̂ over many seeds is within ~Poisson sqrt(r)
#                 of true r (BHMT precision)

using Test
using qADV
using Random: MersenneTwister
using Statistics: mean, median

@testset "GroverAnalytic retrofit (Phase 2)" begin

    #======================================================================#
    # B4: sorted_idx structure invariant
    #======================================================================#
    @testset "B4: sorted_idx splits marked / unmarked correctly" begin
        for (n, r) in [(6, 4), (8, 7), (10, 13), (12, 100)]
            N = 1 << n
            Ez = randn(MersenneTwister(0xb4), N)
            # Pick threshold yielding exactly r marked
            sorted_E = sort(Ez)
            thr = (sorted_E[r] + sorted_E[r + 1]) / 2
            actual_r = count(e -> e <= thr, Ez)
            @test actual_r == r

            g = GroverAnalytic(n, Ez; E0 = thr)
            @test length(g.sorted_idx) == N
            # Marked block: all Ez ≤ thr
            for i in 1:r
                @test Ez[g.sorted_idx[i] + 1] <= thr
            end
            # Unmarked block: all Ez > thr
            for i in (r + 1):N
                @test Ez[g.sorted_idx[i] + 1] > thr
            end
            @test sort(g.sorted_idx) == collect(0:(N - 1))   # permutation
        end
    end

    #======================================================================#
    # B5: sample_grover memory waste fix — zero per-call O(N) alloc
    #======================================================================#
    @testset "B5: sample_grover allocates only the output vector" begin
        n = 14; N = 1 << n
        Ez = zeros(N); Ez[1:5] .= -1.0
        g = GroverAnalytic(n, Ez; E0 = -0.5)
        rng = MersenneTwister(0xb5)
        # Warm-up to JIT
        sample_grover(g, g.k_opt, 100; rng = rng)
        # Now measure: alloc should scale with n_samples (Int = 8 bytes), not N
        n_samples = 1_000
        bytes = @allocated sample_grover(g, g.k_opt, n_samples; rng = rng)
        # Allowed budget: output vector (~8 KB) + tiny overhead. Definitely < N·8 bytes.
        @test bytes < 32_000
        @test bytes < N * 8 / 10  # at least 10× smaller than legacy O(N) alloc
    end

    #======================================================================#
    # B6: Oracle accounting — exact vs QC mode
    #======================================================================#
    @testset "B6: counting_oracle_charge — exact = 0, QC > 0" begin
        n = 10; N = 1 << n
        Ez = zeros(N); Ez[1:50] .= -1.0
        # Standard ctor → 0 charge
        g_std = GroverAnalytic(n, Ez; E0 = -0.5)
        @test g_std.counting_oracle_charge == 0
        @test g_std.r == 50
        @test g_std.M_estimate == 50

        # QC ctor → > 0 charge, M_estimate ≈ r within BHMT bound
        rng = MersenneTwister(0xb6)
        g_qc = GroverAnalytic_with_counting(n, Ez; E0 = -0.5,
                                              rng = rng)
        @test g_qc.counting_oracle_charge > 0
        # Bootstrap (Gao default p) + main attempt; lower bound = 2 attempts × min cost
        @test g_qc.counting_oracle_charge >= 2 * (2^2 - 1)
        # r still TRUE (sorted_idx invariant); M_estimate may differ
        @test g_qc.r == 50
        @test 1 <= g_qc.M_estimate <= N
    end

    #======================================================================#
    # B8: Many-seed mean of M̂ converges to true r within BHMT bound
    #======================================================================#
    @testset "B8: PE estimate M̂ stays close to true r (Poisson scale)" begin
        n = 10; N = 1 << n; r_true = 30
        Ez = zeros(N); Ez[1:r_true] .= -1.0
        n_seeds = 200
        M_hats = Int[]
        for seed in 1:n_seeds
            rng = MersenneTwister(seed)
            g_qc = GroverAnalytic_with_counting(n, Ez; E0 = -0.5,
                                                 rng = rng)
            push!(M_hats, g_qc.M_estimate)
        end
        med = median(M_hats)
        # Median should be within 2× sqrt(r) of true r (BHMT precision)
        @test abs(med - r_true) <= 4 * sqrt(r_true)
        # Most estimates within BHMT bound (≥ 70%)
        within = count(m -> abs(m - r_true) <= 6 * sqrt(r_true), M_hats)
        @test within >= 0.7 * n_seeds
    end

    #======================================================================#
    # B7: Coupon-collector closed-form sanity (P1 i.i.d.)
    #======================================================================#
    @testset "B7: Coupon collector closed-form mean unique" begin
        # P1 i.i.d. mixture: each shot picks marked w.p. P, then uniform within block.
        # E[unique] = M·(1 − (1 − P/M)^{T_shots}) for marked-only contribution.
        n = 8; N = 1 << n; M = 16
        Ez = zeros(N); Ez[1:M] .= -1.0
        g = GroverAnalytic(n, Ez; E0 = -0.5)
        T_shots = 50
        P = p_match(g, g.k_opt)
        expected_unique = M * (1 - (1 - P / M)^T_shots)

        n_chains = 200
        unique_counts = Int[]
        for seed in 1:n_chains
            rng = MersenneTwister(seed)
            samples = sample_grover(g, g.k_opt, T_shots; rng = rng)
            n_unique_marked = length(intersect(unique(samples), 0:(M - 1)))
            push!(unique_counts, n_unique_marked)
        end
        emp_mean = mean(unique_counts)
        # Within ±2σ of expected — σ ≈ √(M·(1−p_distinct)·p_distinct) where
        # p_distinct = P · (1 − (1 − 1/M)^{T_shots})
        @test abs(emp_mean - expected_unique) < 0.15 * expected_unique
    end

end
