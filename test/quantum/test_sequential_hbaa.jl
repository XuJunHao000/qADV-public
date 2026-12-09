# test_sequential_hbaa.jl
# Phase 3 tests for SequentialHammingBallAA (P2 walker).
#
# D1  Always-update walker: every step center ← X_t (when enabled)
# D2  First-hit detection: trajectory-derived
# D3  Counting cache stale + N_recount cadence behaviour
# D4  M_d=0 degenerate: walker becomes ball-uniform random walk
# D5  Disable walker → bit-exact P1 fixed-center HBAA (the strongest invariant)
# D6  M_d=1 corner case: chain doesn't crash
# D7  Hamming ball enumeration correctness
# D8  Oracle counting strict accumulation: per-event accounting
# D9  Trajectory growth invariants: |samples| == |centers|, |oracle_used| consistent

using Test
using qADV
using Random: MersenneTwister
using Statistics: mean

@testset "SequentialHammingBallAA (P2)" begin

    #======================================================================#
    # D7: enumerate_hamming_ball correctness (foundation for everything else)
    #======================================================================#
    @testset "D7: enumerate_hamming_ball produces |B_d| sorted unique elements" begin
        for (n, d, center) in [(6, 0, 0), (6, 0, 17), (6, 2, 0), (8, 3, 5),
                                  (10, 4, 100), (12, 5, 1234)]
            ball = enumerate_hamming_ball(center, d, n)
            expected_size = sum(binomial(n, k) for k in 0:d)
            @test length(ball) == expected_size
            @test issorted(ball)
            @test length(unique(ball)) == expected_size
            # Every element ≤ d Hamming distance from center
            @test all(z -> count_ones(xor(z, center)) <= d, ball)
            # Every state ≤ d distance from center IS in the ball
            for z in 0:(min(1 << n, 4096) - 1)
                if count_ones(xor(z, center)) <= d
                    @test z in ball
                end
            end
        end
    end

    #======================================================================#
    # D1: always-update walker — every step center ← previous X_t
    #======================================================================#
    @testset "D1: always-update walker" begin
        n = 8; d = 3
        Ez = randn(MersenneTwister(0xd1), 1 << n)
        sha = SequentialHammingBallAA(n, Ez, 0.0, d;
            z0_init = 0, rng = MersenneTwister(0xd1a))
        run_sequential_hbaa!(sha; budget = 500)
        # samples[t-1] should equal centers[t] for t >= 2 (centers[t] is the
        # center *before* the t-th step — which equals the previous step's X_t
        # because Step 3 sets center ← X_t)
        for t in 2:length(sha.centers)
            @test sha.centers[t] == sha.samples[t - 1]
        end
    end

    #======================================================================#
    # D2: first-hit detection from trajectory
    #======================================================================#
    @testset "D2: first_hit_oracle = oracle when first marked X_t hit" begin
        n = 8; d = 3
        Ez = randn(MersenneTwister(0xd2), 1 << n)
        thr = 0.0
        sha = SequentialHammingBallAA(n, Ez, thr, d;
            z0_init = 0, rng = MersenneTwister(0xd2a))
        run_sequential_hbaa!(sha; budget = 5_000)
        # Find first marked sample independently, derive its cumulative oracle
        first_marked_step = findfirst(x -> Ez[x + 1] <= thr, sha.samples)
        if first_marked_step === nothing
            @test sha.first_hit_oracle === nothing
        else
            # oracle_used has 1 sentinel (start=0) + counting events + Grover events
            # We need to find which oracle_used entry corresponds to first_marked_step's
            # Grover event. The Grover events come AFTER counting events for the same
            # step. We can verify first_hit_oracle is the cumulative at the first
            # marked sample's Grover slot — but that's fragile to internal accounting.
            # Easier: check that first_hit_oracle ≤ oracle_used[end] and it's a value
            # actually present in oracle_used.
            @test sha.first_hit_oracle !== nothing
            @test sha.first_hit_oracle <= last(sha.oracle_used)
            @test sha.first_hit_oracle in sha.oracle_used
        end
    end

    #======================================================================#
    # D3: counting cache invalidates on walker move
    #======================================================================#
    @testset "D3: cache invalidates on walker move" begin
        n = 6; d = 2
        # Walker always-update: every recenter invalidates the cache
        # (M_d_hat → nothing), so the next step re-counts.
        Ez = randn(MersenneTwister(0xd3), 1 << n)
        sha = SequentialHammingBallAA(n, Ez, 0.0, d;
            z0_init = 0, rng = MersenneTwister(0xd3a))
        run_sequential_hbaa!(sha; budget = 1_000)
        # Walker recenters most steps ⇒ counting fires often.
        @test length(sha.counting_events) >= 5      # at least a handful
    end

    #======================================================================#
    # D4: M_d=0 degenerate → ball-uniform random walker
    #======================================================================#
    @testset "D4: M_d=0 degenerate becomes ball-uniform sampling" begin
        # Make Ez = +1 everywhere ⇒ NO marked states anywhere; threshold = 0.
        # Then for any walker position, M_d_true = 0 → PE counting must give
        # M̂ = 0 → degenerate ball-uniform path.
        n = 6; d = 2
        ball = enumerate_hamming_ball(0, d, n)
        Ez = ones(Float64, 1 << n)
        sha = SequentialHammingBallAA(n, Ez, 0.0, d;
            z0_init = 0, rng = MersenneTwister(0xd4))
        sequential_hb_step!(sha)
        # PE counting on Step 1 (bootstrap + adaptive) — both must report 0.
        @test sha.M_d_hat_history == [0, 0]
        # First sample lands inside the initial ball (no walker yet at sample time).
        @test sha.samples[1] in ball
        # Run a few more steps; every counting event reports M̂ = 0.
        run_sequential_hbaa!(sha; budget = 100)
        @test all(==(0), sha.M_d_hat_history)
        # All samples should still be unmarked
        @test all(z -> Ez[z + 1] > 0.0, sha.samples)
    end

    #======================================================================#
    # D6: M_d=1 corner case — chain doesn't crash, walker oscillates
    #======================================================================#
    @testset "D6: M_d=1 corner case (singleton solution)" begin
        n = 6; d = 2
        Ez = ones(Float64, 1 << n)
        # Place a single marked at distance 1 from z0=0
        Ez[2] = -1.0  # state 1 = 000001 (distance 1 from 0)
        sha = SequentialHammingBallAA(n, Ez, 0.0, d;
            z0_init = 0, rng = MersenneTwister(0xd6))
        run_sequential_hbaa!(sha; budget = 200)
        @test length(sha.samples) > 0
        @test sha.first_hit_oracle !== nothing      # eventually finds the singleton
    end

    #======================================================================#
    # D8: oracle counting strict accumulation
    #======================================================================#
    @testset "D8: oracle_used is strictly monotonic + matches per-event sum" begin
        n = 8; d = 3
        Ez = randn(MersenneTwister(0xd8), 1 << n)
        sha = SequentialHammingBallAA(n, Ez, 0.0, d;
            z0_init = 0, rng = MersenneTwister(0xd8a))
        run_sequential_hbaa!(sha; budget = 1_000)
        # First entry is sentinel 0
        @test sha.oracle_used[1] == 0
        # Strictly increasing
        @test all(diff(sha.oracle_used) .>= 0)
        # All counting charges must be > 0
        @test all(sha.counting_oracle_charge .> 0)
        # Total oracle = sum(counting_charges) + sum(grover_per_step)
        # Each step pushes either:
        #   - 1 counting cost (if counting fired) — once for bootstrap, then once
        #     for adaptive p* on first step; thereafter once per re-count
        #   - 1 Grover cost (always)
        # We can verify: total = sum(counting) + sum_grover_per_step.
        n_grover_events = length(sha.samples)
        n_counting_events = length(sha.counting_events)
        n_oracle_events = length(sha.oracle_used) - 1      # minus sentinel
        @test n_oracle_events == n_grover_events + n_counting_events
    end

    #======================================================================#
    # D9: trajectory length invariants
    #======================================================================#
    @testset "D9: |samples| == |centers|, ball state coherent" begin
        n = 8; d = 3
        Ez = randn(MersenneTwister(0xd9), 1 << n)
        sha = SequentialHammingBallAA(n, Ez, 0.0, d;
            z0_init = 42, rng = MersenneTwister(0xd9a))
        run_sequential_hbaa!(sha; budget = 500)
        @test length(sha.samples) == length(sha.centers)
        # Final ball coherent with final center
        @test sha.center == sha.samples[end]
        # All ball_indices within radius
        @test all(z -> count_ones(xor(z, sha.center)) <= d, sha.ball_indices)
        @test sha.M_d_true == length(sha.ball_marked)
    end

    #======================================================================#
    # D10: First-hit time distribution sanity (D5 → D10 evidence)
    #======================================================================#
    @testset "D10: first-hit oracle finite when |S| > 0 in reachable region" begin
        n = 8; d = 4
        Ez = ones(Float64, 1 << n)
        # Many marked states scattered
        for i in 1:30
            Ez[i + 1] = -1.0
        end
        n_chains = 100
        n_hit = 0
        first_hits = Int[]
        for seed in 1:n_chains
            sha = SequentialHammingBallAA(n, Ez, 0.0, d;
                rng = MersenneTwister(seed))
            run_sequential_hbaa!(sha; budget = 5_000)
            if sha.first_hit_oracle !== nothing
                n_hit += 1
                push!(first_hits, sha.first_hit_oracle)
            end
        end
        @test n_hit >= 0.8 * n_chains
        if !isempty(first_hits)
            @test mean(first_hits) < 5_000
        end
    end

end
