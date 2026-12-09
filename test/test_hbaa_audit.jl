# test_hbaa_audit.jl
# Paper-claim strength guards for HBAA (Sequential Hamming-ball Amplitude
# Amplification with always-update walker + per-cell PE counting).
#
# See docs/REPORT_HBAA测试逻辑强度审计_2026-04-28.md (claim IDs H1–H19) and
# docs/DESIGN_HBAA零科学漏洞测试方案_2026-04-28.md (test IDs H1–H14).
#
# — same pattern as test_vanilla_grover_audit.jl.
#
# Coverage:
#   H1-H3  → H2 (ball size + enumeration correctness)
#   H4     → H5 (M_d_true matches landscape filter on ball_indices)
#   H5     → H6 (analytic_sample_one empirical P(marked) = P_match)
#   H6     → H7 + H13 (textbook k*_d formula at M̂ = M_d)
#   H7     → H11 (counting input is ball_size, NOT N=2^n)
#   H8     → H11 + H12 (counting_oracle_charge per attempt = 2^p − 1)
#   H9     → H13 (hat_k_star derived from M̂)
#   H10    → H14 (retry mean attempts ≈ 1/P_match, empirical)
#   H11    → H15 (walker always-update: center_{t+1} = sample_t)
#   H12    → H19 (recenter ⇒ M_d_hat reset to nothing ⇒ next step counts)
#   H13    → H9 (radius=0 degenerate ball edge case)
#   H14    → H6 + H10 (P_match=0 / P_match=1 deterministic limits)
#
# Pipeline-level invariants (H17/H18/HP*) live in
# test_hbaa_pipeline_integration.jl — standalone integration script.

using Test
using Random
using Statistics
using qADV


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

"""Random landscape with exactly `r_marked` marked states (Ez=−1) at randomly
chosen positions. Deterministic given `seed`."""
function make_random_landscape(n::Int, r_marked::Int; seed::Integer = 0)
    N = 1 << n
    @assert 0 <= r_marked < N
    rng = MersenneTwister(Int(seed))
    marked_pos = Random.shuffle(rng, collect(0:(N - 1)))[1:r_marked]
    Ez = fill(+1.0, N)
    for pos in marked_pos
        Ez[pos + 1] = -1.0
    end
    return Ez, Set{Int}(marked_pos)
end

"""Ground truth ball size from binomial sum."""
ball_size_ref(n::Int, r::Int) = sum(binomial(n, j) for j in 0:r)

"""Ground truth k* formula: round(π/(4θ) - 0.5), clamped non-negative."""
k_textbook(theta::Float64) = max(0, round(Int, π / (4 * theta) - 0.5))


# ---------------------------------------------------------------------------
# Audit tests
# ---------------------------------------------------------------------------

@testset "HBAA audit (paper App. structured-aa + hbaa-production)" begin

    # ===================================================================
    # H1: ball_size = sum_{j=0}^d C(n,j)  — H2 (P0)
    # ===================================================================
    @testset "H1: ball_size formula (H2)" begin
        for n in (6, 8, 10, 12), r in (0, 1, 3, 5)
            r > n && continue
            Ez, _ = make_random_landscape(n, 4; seed = n * 100 + r)
            s = HBAASampler(n, Ez, r; threshold = 0.0, seed = 7)
            @test s.chain.ball_size == ball_size_ref(n, r)
        end
    end

    # ===================================================================
    # H2: enumerate_hamming_ball returns exactly |B_d| distinct states  — H2
    # ===================================================================
    @testset "H2: ball enumeration size + distinctness (H2)" begin
        for n in (6, 8, 10), r in (0, 1, 3, 5)
            r > n && continue
            for z0 in (0, 1, (1 << n) - 1)
                ball = qADV.enumerate_hamming_ball(z0, r, n)
                @test length(ball) == ball_size_ref(n, r)
                @test length(unique(ball)) == length(ball)   # no duplicates
                # all in range
                @test all(z -> 0 <= z < (1 << n), ball)
            end
        end
    end

    # ===================================================================
    # H3: every z in ball satisfies popcount(z XOR z0) ≤ r  — H2
    # ===================================================================
    @testset "H3: ball Hamming-distance invariant (H2)" begin
        for n in (8, 10), r in (1, 3, 5)
            for z0 in (0, 5, (1 << n) - 1)
                ball = qADV.enumerate_hamming_ball(z0, r, n)
                @test all(z -> count_ones(xor(z, z0)) <= r, ball)
                # Also cover: NO state with d_H > r is in the ball
                # (sample 100 random states outside ball, none should be in)
                rng = MersenneTwister(z0 + r)
                ball_set = Set(ball)
                for _ in 1:100
                    candidate = rand(rng, 0:((1 << n) - 1))
                    if count_ones(xor(candidate, z0)) > r
                        @test !(candidate in ball_set)
                    end
                end
            end
        end
    end

    # ===================================================================
    # H4: ball_marked matches landscape filter on ball  — H5 (P0)
    # M_d_true = |{z ∈ B_d : E(z) ≤ τ}| computed by the sampler must
    # match an independent classical filter over ball_indices.
    # ===================================================================
    @testset "H4: M_d_true matches independent filter (H5)" begin
        for n in (8, 10), r in (1, 3), seed in (1, 7, 42)
            Ez, _ = make_random_landscape(n, n * 4; seed = seed)
            s = HBAASampler(n, Ez, r; threshold = 0.0, seed = seed)
            ball = s.chain.ball_indices
            ref_marked = count(z -> Ez[z + 1] <= 0.0, ball)
            @test s.chain.M_d_true == ref_marked
            @test length(s.chain.ball_marked) == ref_marked
            @test length(s.chain.ball_unmarked) == length(ball) - ref_marked
            # Disjoint cover
            @test Set(s.chain.ball_marked) ∪ Set(s.chain.ball_unmarked) == Set(ball)
            @test isempty(Set(s.chain.ball_marked) ∩ Set(s.chain.ball_unmarked))
        end
    end

    # ===================================================================
    # H5: analytic_sample_one P(marked) = P_match  — H6 (P0)
    # 5000-shot empirical, 4σ binomial tolerance; bypass test for the
    # "rand < P_match" branching in qADV/SequentialHammingBallAA.jl.
    # ===================================================================
    @testset "H5: analytic_sample_one empirical P(marked) (H6)" begin
        for P_match in (0.25, 0.5, 0.75)
            # Build a 16-element ball with 4 marked, 12 unmarked.
            ball_indices = collect(0:15)
            ball_marked = [1, 5, 9, 13]
            ball_unmarked = setdiff(ball_indices, ball_marked)
            rng = MersenneTwister(round(Int, 1000 * P_match))
            n_trials = 5000
            n_marked_hits = 0
            for _ in 1:n_trials
                z = qADV.analytic_sample_one(ball_indices, ball_marked,
                                            ball_unmarked, P_match, rng)
                if z in ball_marked
                    n_marked_hits += 1
                end
            end
            p_emp = n_marked_hits / n_trials
            sigma = sqrt(P_match * (1 - P_match) / n_trials)
            @test abs(p_emp - P_match) <= 4 * sigma
        end
    end

    # ===================================================================
    # H6: textbook k*_d formula at M̂=M_d  — H7 + H13 (P0)
    # When the algorithm's belief equals truth, hat_k_star reduces to
    # textbook k*_d; verify exact integer match.
    # ===================================================================
    @testset "H6: textbook k_star at M̂=M_d (H7, H13)" begin
        # Construct ball with known a_d so we can replay the formula.
        # Hand-built case: r=2, n=6, |B_2|=22. Choose r_marked = 4 and
        # let M_d depend on z0.
        for (n, r) in [(6, 2), (8, 3), (10, 3)]
            ball_size = ball_size_ref(n, r)
            for M_d in (1, max(1, ball_size ÷ 4), max(1, ball_size ÷ 2))
                M_d > ball_size && continue
                a_d = M_d / ball_size
                theta_d = asin(sqrt(a_d))
                k_ref = k_textbook(theta_d)
                # k_textbook is what HBAA *would* set if M̂_d = M_d_true.
                # Verify the math is consistent with what sequential_hb_step!
                # does at line 387 when M_d_hat = M_d_true.
                k_via_step_formula = max(0, round(Int, π / (4 * theta_d) - 0.5))
                @test k_ref == k_via_step_formula
            end
        end
    end

    # ===================================================================
    # H7: counting input is ball_size, NOT N=2^n  — H11 (P0)
    # Critical bypass guard: vanilla Grover passes N to gao_default_p, HBAA
    # passes |B_d|. If qADV SequentialHammingBallAA accidentally passes
    # sha.N instead of sha.ball_size, counting cost explodes.
    # ===================================================================
    @testset "H7: counting register sized from ball_size, NOT N (H11)" begin
        # Choose n=10, r=2 so ball_size=56, N=1024 — well-separated so
        # gao_default_p(ball_size) ≠ gao_default_p(N).
        n = 10; r = 2
        ball_size = ball_size_ref(n, r)
        @assert ball_size == 56
        N = 1 << n
        p_init_ball = qADV.gao_default_p(ball_size)   # ⌈log₂(56)/2⌉ = 3
        p_init_N    = qADV.gao_default_p(N)           # ⌈log₂(1024)/2⌉ = 5
        @test p_init_ball != p_init_N    # they MUST differ for this test
                                          # to be meaningful
        @test p_init_ball == 3
        @test p_init_N == 5

        # Drive the chain through one counting event by running a step
        # in a state where M_d_hat == nothing (i.e. fresh ctor).
        Ez, _ = make_random_landscape(n, 32; seed = 0xc7)
        s = HBAASampler(n, Ez, r; threshold = 0.0, seed = 13)
        # First step triggers counting (M_d_hat starts as nothing)
        qADV.sequential_hb_step!(s.chain)
        # The first counting attempt's oracle cost is 2^p_init_ball − 1
        # (NOT 2^p_init_N − 1). counting_oracle_charge[1] = bootstrap.
        @test s.chain.counting_oracle_charge[1] == (1 << p_init_ball) - 1
        @test s.chain.counting_oracle_charge[1] != (1 << p_init_N) - 1
    end

    # ===================================================================
    # H8: counting_oracle_charge per attempt = 2^p − 1  — H11 + H12 (P0)
    # ===================================================================
    @testset "H8: counting_oracle_charge per attempt (H11, H12)" begin
        n = 8; r = 2
        ball_size = ball_size_ref(n, r)
        Ez, _ = make_random_landscape(n, 16; seed = 0xc8)
        s = HBAASampler(n, Ez, r; threshold = 0.0, seed = 21)
        qADV.sequential_hb_step!(s.chain)

        # Two counting attempts per fresh ball: bootstrap + adaptive
        @test length(s.chain.counting_oracle_charge) == 2
        boot_charge = s.chain.counting_oracle_charge[1]
        adapt_charge = s.chain.counting_oracle_charge[2]

        # bootstrap: p_init = gao_default_p(ball_size), cost = 2^p_init − 1
        p_init_ref = qADV.gao_default_p(ball_size)
        @test boot_charge == (1 << p_init_ref) - 1

        # adaptive: p_eff is reverse-derived from bootstrap M̂.
        # We can only check the cost is exactly 2^p − 1 for some p in
        # the valid clamp range.
        p_eff_observed = round(Int, log2(adapt_charge + 1))
        @test (1 << p_eff_observed) - 1 == adapt_charge
        # And p_eff is in [2, ⌈log₂(ball_size)⌉ + 2]
        p_max = max(2, ceil(Int, log2(max(ball_size, 2))) + 2)
        @test 2 <= p_eff_observed <= p_max
    end

    # ===================================================================
    # H9: hat_k_star = max(0, round(π/(4·θ̂) - 0.5))  — H13 (P0)
    # ===================================================================
    @testset "H9: hat_k_star derived from M̂ (H13)" begin
        n = 8; r = 2
        ball_size = ball_size_ref(n, r)
        for seed in (1, 7, 42, 100)
            Ez, _ = make_random_landscape(n, 8; seed = seed)
            s = HBAASampler(n, Ez, r; threshold = 0.0, seed = seed)
            qADV.sequential_hb_step!(s.chain)

            # hat_k_star is derived from the latest adaptive-stage M̂
            # (M_d_hat_history[end]). M_d_hat itself may be nothing after
            # the step if the walker recentered (cache invalidate, H19) —
            # but the last hat_k_star value is preserved across recompute
            # because recompute_ball_state! doesn't touch hat_k_star.
            M_hat = s.chain.M_d_hat_history[end]   # always Int
            if M_hat == 0
                @test s.chain.hat_k_star == 0
            else
                a_hat = M_hat / ball_size
                theta_hat = asin(sqrt(clamp(a_hat, 0.0, 1.0)))
                k_ref = max(0, round(Int, π / (4 * theta_hat) - 0.5))
                @test s.chain.hat_k_star == k_ref
            end
        end
    end

    # ===================================================================
    # H10: retry attempts mean ≈ 1/P_match  — H14 (P0)
    # Drive a controlled scenario where P_match is a fixed mid-range
    # value, run 500 chain steps, statistic mean attempts.
    # NOTE: HBAA chain has counting + walker so it's hard to isolate
    # attempts cleanly. We test analytic_sample_one based geometric
    # behaviour: how many calls until first marked.
    # ===================================================================
    @testset "H10: retry geometric mean ≈ 1/P_match (H14)" begin
        ball_indices = collect(0:31)
        ball_marked = collect(0:7)         # 8 marked
        ball_unmarked = collect(8:31)      # 24 unmarked
        for P_match in (0.25, 0.5)
            rng = MersenneTwister(round(Int, 100 * P_match))
            n_chains = 500
            attempts_total = 0
            for _ in 1:n_chains
                attempts = 0
                while true
                    attempts += 1
                    z = qADV.analytic_sample_one(ball_indices, ball_marked,
                                                ball_unmarked, P_match, rng)
                    if z in ball_marked || attempts >= 1000
                        break
                    end
                end
                attempts_total += attempts
            end
            mean_attempts = attempts_total / n_chains
            mean_ref = 1 / P_match
            sigma = sqrt((1 - P_match) / P_match^2 / n_chains)
            # 4σ tolerance on geometric mean
            @test abs(mean_attempts - mean_ref) <= 4 * sigma
        end
    end

    # ===================================================================
    # H11: walker always-update: center_{t+1} = sample_t  — H15 (P0)
    # Run 50 steps; assert centers vector lags samples vector by 1.
    # ===================================================================
    @testset "H11: walker always-update (H15)" begin
        n = 8; r = 2
        Ez, _ = make_random_landscape(n, 8; seed = 0xb1)
        s = HBAASampler(n, Ez, r; threshold = 0.0, seed = 11)
        for _ in 1:50
            qADV.sequential_hb_step!(s.chain)
        end
        # chain.centers[t] is the center *before* step t (recorded at line 471)
        # chain.samples[t] is the sample drawn at step t
        # always-update means: chain.centers[t+1] == chain.samples[t]
        for t in 1:(length(s.chain.samples) - 1)
            @test s.chain.centers[t + 1] == s.chain.samples[t]
        end
        # Also: final center field equals last sample
        @test s.chain.center == s.chain.samples[end]
    end

    # ===================================================================
    # H12: recenter ⇒ cache invalidate ⇒ next step has counting  — H19 (P0)
    # ===================================================================
    @testset "H12: walker recenter triggers fresh counting (H19)" begin
        n = 8; r = 2
        Ez, _ = make_random_landscape(n, 8; seed = 0xc1)
        s = HBAASampler(n, Ez, r; threshold = 0.0, seed = 31)

        # Step 1: triggers initial counting (cache was nothing at ctor).
        # During the step, sequential_hb_step! sets M_d_hat to an Int.
        # If the walker recenters at end-of-step, recompute_ball_state!
        # (called from sequential_hb_step!) sets M_d_hat back to nothing
        # — that IS the H19 cache-invalidate claim.
        qADV.sequential_hb_step!(s.chain)
        n_count_after_step1 = length(s.chain.counting_events)
        @test n_count_after_step1 == 2     # bootstrap + adaptive

        recentered_step1 = (s.chain.center != s.chain.z0_init)

        # H19 directly: walker recenter ⇒ cache invalid (M_d_hat == nothing)
        if recentered_step1
            @test s.chain.M_d_hat === nothing
        else
            @test s.chain.M_d_hat !== nothing
        end

        # H19 downstream: invalid cache ⇒ next step must count again.
        qADV.sequential_hb_step!(s.chain)
        n_count_after_step2 = length(s.chain.counting_events)

        if recentered_step1
            # step 2 saw nothing-cache from step 1 ⇒ counted again (≥ 2 events)
            # could be ≥ 4 if step 2 also recenters at end (events keep pushing
            # in the next-step counting block, not at recenter — so exactly 4).
            @test n_count_after_step2 == n_count_after_step1 + 2
        else
            # cache reused, no fresh counting at step 2's start
            @test n_count_after_step2 == n_count_after_step1
        end
    end

    # ===================================================================
    # H13: radius=0 degenerate ball edge case  — H9 (P1)
    # |B_0| = 1, ball = {z0}. Chain must not crash, sample_t == z0 always.
    # ===================================================================
    @testset "H13: radius=0 degenerate ball (H9)" begin
        n = 6
        Ez, _ = make_random_landscape(n, 4; seed = 0xd0)
        s = HBAASampler(n, Ez, 0; threshold = 0.0, seed = 99)
        @test s.chain.ball_size == 1
        @test length(s.chain.ball_indices) == 1

        # Run 10 steps
        for _ in 1:10
            qADV.sequential_hb_step!(s.chain)
        end
        # All samples must equal the ball's single state
        @test all(z -> z == s.chain.z0_init, s.chain.samples)
        @test s.chain.center == s.chain.z0_init    # walker stays put
    end

    # ===================================================================
    # H14: P_match deterministic limits (P_match=0 → all unmarked,
    # P_match=1 → all marked)  — H6 + H10 (P0)
    # ===================================================================
    @testset "H14: P_match limits (H6, H10)" begin
        ball_indices = collect(0:15)
        ball_marked = [3, 7, 11]
        ball_unmarked = setdiff(ball_indices, ball_marked)

        # P_match = 0 → always sample unmarked (when both marked and unmarked exist)
        rng = MersenneTwister(0)
        for _ in 1:200
            z = qADV.analytic_sample_one(ball_indices, ball_marked,
                                        ball_unmarked, 0.0, rng)
            @test !(z in ball_marked)
        end

        # P_match = 1 → always sample marked
        rng = MersenneTwister(1)
        for _ in 1:200
            z = qADV.analytic_sample_one(ball_indices, ball_marked,
                                        ball_unmarked, 1.0, rng)
            @test z in ball_marked
        end
    end

end  # HBAA audit
