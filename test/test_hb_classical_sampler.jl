# test_hb_classical_sampler.jl
# Tests for HBClassicalSampler.
#
# E1  Always-update walker
# E2  Per-shot oracle = 1 (strict)
# E5  Reachability: walker can leave initial ball over many steps

using Test
using qADV
using Random: MersenneTwister
using Statistics: mean

@testset "HBClassicalSampler" begin

    #======================================================================#
    # E1: always-update walker — center == previous sample
    #======================================================================#
    @testset "E1: always-update walker (center ← X_t)" begin
        n = 6; d = 2
        Ez = randn(MersenneTwister(0xe1), 1 << n)
        sampler = HBClassicalSampler(n, Ez, d;
            z0_init = 0, threshold = 0.0, seed = 0xe1a)
        run_hb_classical!(sampler; budget = 200)
        for t in 2:length(sampler.centers)
            @test sampler.centers[t] == sampler.samples[t - 1]
        end
    end

    #======================================================================#
    # E2: per-shot oracle = 1 strictly
    #======================================================================#
    @testset "E2: cum_oracle[end] == n_steps" begin
        n = 6; d = 2
        Ez = randn(MersenneTwister(0xe2), 1 << n)
        sampler = HBClassicalSampler(n, Ez, d;
            z0_init = 0, seed = 0xe2a)
        run_hb_classical!(sampler; budget = 100)
        n_steps = length(sampler.samples)
        @test last(sampler.oracle_used) == n_steps
        # Strictly +1 per step
        @test all(diff(sampler.oracle_used) .== 1)
    end

    #======================================================================#
    # E5: walker can leave initial ball after enough steps
    #======================================================================#
    @testset "E5: walker reaches outside initial ball" begin
        n = 8; d = 2
        Ez = randn(MersenneTwister(0xe5), 1 << n)
        sampler = HBClassicalSampler(n, Ez, d;
            z0_init = 0, seed = 0xe5a)
        run_hb_classical!(sampler; budget = 500)
        # Some samples should be at distance > d from z0 (walker drift)
        max_dist = maximum(z -> count_ones(xor(z, 0)), sampler.samples)
        @test max_dist > d   # walker has moved beyond initial ball
    end

end
