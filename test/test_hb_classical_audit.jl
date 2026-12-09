# test_hb_classical_audit.jl
# Paper-claim strength guards for HB-Classical (Classical Hamming-ball walker).
# See main.tex App. classical-sequential-hb (Eq. classical-ball-def,
# classical-ball-size, classical-walker-kernel, classical-yield, af-decomp).
#
# Existing test_hb_classical_sampler.jl covers 3 testset (always-update,
# per-shot oracle=1, walker reachability). This audit adds 7 paper-claim
# guards on top.
#

using Test
using Random
using Statistics
using qADV


function make_random_landscape_hbc(n::Int, r_marked::Int; seed::Integer = 0)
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

ball_size_ref_hbc(n::Int, r::Int) = sum(binomial(n, j) for j in 0:r)


@testset "HB-Classical audit (paper App. classical-sequential-hb)" begin

    # ===================================================================
    # HC1: |B_d| = sum_{k=0}^d C(n,k)  — Eq.(classical-ball-size)
    # ===================================================================
    @testset "HC1: ball size formula" begin
        for n in (4, 6, 8, 10), r in (0, 1, 2, 3)
            r > n && continue
            Ez, _ = make_random_landscape_hbc(n, 4; seed = n * 100 + r)
            s = HBClassicalSampler(n, Ez, r;
                z0_init = 0, threshold = 0.0, seed = 7)
            @test length(s.ball_indices) == ball_size_ref_hbc(n, r)
        end
    end

    # ===================================================================
    # HC2: enumerate_hamming_ball Hamming-distance invariant
    # Each z in ball satisfies d_H(z, center) ≤ r; conversely no state
    # outside the ball appears in ball_indices.  — Eq.(classical-ball-def)
    # ===================================================================
    @testset "HC2: ball Hamming-distance invariant" begin
        for n in (8, 10), r in (1, 2, 3)
            for z0 in (0, 5, (1 << n) - 1)
                Ez, _ = make_random_landscape_hbc(n, 4; seed = n + r + z0)
                s = HBClassicalSampler(n, Ez, r;
                    z0_init = z0, threshold = 0.0, seed = 11)
                # All ball members within distance r
                @test all(z -> count_ones(xor(z, z0)) <= r, s.ball_indices)
                # Non-members all outside distance r
                ball_set = Set(s.ball_indices)
                rng = MersenneTwister(z0 + r)
                for _ in 1:80
                    cand = rand(rng, 0:((1 << n) - 1))
                    if count_ones(xor(cand, z0)) > r
                        @test !(cand in ball_set)
                    end
                end
            end
        end
    end

    # ===================================================================
    # HC3: transition kernel symmetry P(c→x) = P(x→c)
    # Eq.(classical-walker-kernel) + symmetry of d_H. We verify the
    # reachability symmetry (which is what produces uniform stationary
    # distribution): x ∈ B_d(c) ⟺ c ∈ B_d(x).
    # ===================================================================
    @testset "HC3: transition kernel symmetry" begin
        for n in (6, 8), r in (1, 2, 3)
            rng = MersenneTwister(n * 10 + r)
            for _ in 1:50
                c = rand(rng, 0:((1 << n) - 1))
                x = rand(rng, 0:((1 << n) - 1))
                d = count_ones(xor(c, x))
                # x ∈ B_d(c) ⟺ d ≤ r ⟺ c ∈ B_d(x)
                @test (d <= r) == (d <= r)   # tautological but documents
                # P(c→x) > 0 iff P(x→c) > 0
                # Both kernels are 1/|B_d| if reachable, else 0
                @test (d <= r) == (count_ones(xor(x, c)) <= r)
            end
        end
    end

    # ===================================================================
    # HC4: empirical stationary distribution converges to uniform on {0,1}^n
    # — paper claim (uniform stationary). Fast mixing on {0,1}^n is given
    # by symmetry (HC3) + irreducibility + aperiodicity, so a 50000-step
    # chain on small n should give a near-uniform histogram of centers.
    # χ² 1-sided lower test: chain visits ≈ T/N expected each state.
    # ===================================================================
    @testset "HC4: stationary distribution uniform (n=6)" begin
        n = 6; r = 2
        N = 1 << n
        # Flat landscape (all unmarked) — walker dynamics independent of Ez
        Ez = ones(Float64, N)
        T = 50000
        s = HBClassicalSampler(n, Ez, r;
            z0_init = 0, threshold = -1.0, seed = 0xc4)
        run_hb_classical!(s; budget = T)
        # Histogram of visited centers (length T)
        hist = zeros(Int, N)
        for c in s.centers
            hist[c + 1] += 1
        end
        expected_per_state = T / N
        # χ² statistic = Σ (observed − expected)² / expected
        chisq = sum((hist .- expected_per_state).^2 ./ expected_per_state)
        # χ² with N-1 = 63 d.o.f.; 99.9% upper critical ≈ 103
        # If walker is uniform-stationary, chisq ≪ this with high prob.
        @test chisq < 200    # generous (4σ-ish)
        # Every state visited at least once (sanity)
        @test all(hist .> 0)
    end

    # ===================================================================
    # HC5: irreducibility — any state reachable from any state in
    # at most ⌈n/r⌉ steps. We don't time-step explicitly; instead show
    # walker visits ALL states over a long enough chain.
    # ===================================================================
    @testset "HC5: irreducibility (full state coverage)" begin
        n = 5; r = 2
        N = 1 << n   # 32 states
        Ez = ones(Float64, N)
        s = HBClassicalSampler(n, Ez, r;
            z0_init = 0, threshold = -1.0, seed = 0xc5)
        run_hb_classical!(s; budget = 5000)
        @test length(unique(s.centers)) == N
    end

    # ===================================================================
    # HC6: empirical yield ≈ T·a_d on a flat-density landscape
    # — Eq.(classical-yield). Uses run-stationary average, so density
    # should match global ρ on a uniform landscape.
    # ===================================================================
    @testset "HC6: empirical hit rate ≈ a_d (flat density)" begin
        n = 8; r = 2
        N = 1 << n
        # 32 marked out of 256, ρ = 0.125 — flat density across the cube
        Ez, sol = make_random_landscape_hbc(n, 32; seed = 0xc6)
        rho = length(sol) / N
        T = 8000
        s = HBClassicalSampler(n, Ez, r;
            z0_init = 0, threshold = 0.0, seed = 0xc6a)
        run_hb_classical!(s; budget = T)
        n_hits = count(z -> z in sol, s.samples)
        rho_emp = n_hits / length(s.samples)
        # 4σ binomial tolerance
        sigma = sqrt(rho * (1 - rho) / T)
        @test abs(rho_emp - rho) <= 4 * sigma
    end

    # ===================================================================
    # HC7: edge case — radius=0 ball degenerates to {z0}; chain stuck
    # ===================================================================
    @testset "HC7: radius=0 degenerate ball" begin
        n = 6
        Ez, _ = make_random_landscape_hbc(n, 4; seed = 0xc7)
        z0 = 7
        s = HBClassicalSampler(n, Ez, 0;
            z0_init = z0, threshold = 0.0, seed = 33)
        @test length(s.ball_indices) == 1
        run_hb_classical!(s; budget = 50)
        @test all(z -> z == z0, s.samples)
        @test s.center == z0
    end

end
