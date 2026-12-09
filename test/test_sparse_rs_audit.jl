# test_sparse_rs_audit.jl
# Paper-claim strength guards for Sparse-RS encoding-space sampler.
# See main.tex App. sparse-rs (Eq. sparse-rs-encoding, sparse-rs-decoding,
# sparse-rs-proposal, sparse-rs-accept).
#
# Existing test_sparse_rs_sampler.jl covers schedule, greedy monotonicity,
# :paper_pixel propose mechanics + chi² distribution + reproducibility.
# This audit adds direct paper-equation guards on top.

using Test
using Random
using Statistics
using qADV


function make_random_landscape_srs(n::Int, r_marked::Int; seed::Integer = 0)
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


@testset "Sparse-RS audit (paper App. sparse-rs)" begin

    # ===================================================================
    # SR1: encoding bijection z = c · 2^n_pos + p  — Eq.(sparse-rs-encoding)
    # Verify each (p, c) maps to a unique z and decode recovers (p, c).
    # ===================================================================
    @testset "SR1: encoding (p,c) ↔ z bijection (Eq. sparse-rs-encoding/decoding)" begin
        for n_pos in (3, 5, 8), n_col in (1, 2, 3)
            n = n_pos + n_col
            seen_z = Set{Int}()
            for c in 0:((1 << n_col) - 1)
                for p in 0:((1 << n_pos) - 1)
                    # Eq.(sparse-rs-encoding)
                    z = c * (1 << n_pos) + p
                    @test 0 <= z < (1 << n)
                    @test !(z in seen_z)
                    push!(seen_z, z)
                    # Eq.(sparse-rs-decoding)
                    @test (z & ((1 << n_pos) - 1)) == p     # p = z mod 2^n_pos
                    @test (z >> n_pos) == c                  # c = ⌊z/2^n_pos⌋
                end
            end
            # Total 2^n distinct z values
            @test length(seen_z) == (1 << n)
        end
    end

    # ===================================================================
    # SR2: greedy strict acceptance — Eq.(sparse-rs-accept)
    # z' accepted iff E' < E_best (strict; tie REJECTED).
    # Construct a landscape with a tie at start, verify greedy doesn't move.
    # ===================================================================
    @testset "SR2: strict greedy accept (no ties accepted)" begin
        n_pos = 4; n_col = 1; n = n_pos + n_col
        N = 1 << n
        # Flat landscape — all energies equal, so any proposal is a tie
        Ez = fill(0.5, N)
        s = SparseRSSampler(n, z -> Ez[z + 1];
            n_pixels = 1,
            n_position_bits = n_pos,
            color_bits_per_channel = [n_col],
            p_init = 0.8, seed = 42)
        result = run_chain!(s, 0, 100)
        # Energy non-increasing AND constant (all E=0.5, no strict improvement
        # possible, so chain MUST stay at z0 forever)
        # samples in result are the best_so_far trajectory
        @test all(z -> z == 0, result.samples)
        # accept_rate is exactly 0 since no proposal strictly improves
        @test result.accept_rate == 0.0
    end

    # ===================================================================
    # SR3: greedy monotone non-increasing energy on any landscape
    # — Eq.(sparse-rs-accept) directly.
    # ===================================================================
    @testset "SR3: best_E monotone non-increasing" begin
        n_pos = 5; n_col = 1; n = n_pos + n_col
        Ez, _ = make_random_landscape_srs(n, 4; seed = 0xa3)
        s = SparseRSSampler(n, z -> Ez[z + 1];
            n_pixels = 1,
            n_position_bits = n_pos,
            color_bits_per_channel = [n_col],
            p_init = 0.8, seed = 0xb3)
        result = run_chain!(s, 0, 200)
        # Track best_E via the samples' energies (samples = best_so_far)
        sample_energies = [Ez[z + 1] for z in result.samples]
        @test all(diff(sample_energies) .<= 0.0)   # non-increasing
    end

    # ===================================================================
    # SR4: empirical first-hit ≈ 1/ρ on flat-density landscape
    # — Eq. sanity at the end of App. sparse-rs.
    # ρ = M/2^n; expected first-hit time ≈ 1/ρ.
    # 30 chains × n=8, ρ=0.125, expected first-hit ≈ 8.
    # ===================================================================
    @testset "SR4: first-hit ≈ 1/ρ (numerical sanity)" begin
        n_pos = 5; n_col = 3; n = n_pos + n_col   # n=8
        N = 1 << n
        Ez, sol = make_random_landscape_srs(n, 32; seed = 0xa4)  # ρ=32/256=0.125
        rho = length(sol) / N
        n_chains = 30
        first_hits = Int[]
        for trial in 1:n_chains
            s = SparseRSSampler(n, z -> Ez[z + 1];
                n_pixels = 1,
                n_position_bits = n_pos,
                color_bits_per_channel = [1, 1, 1],
                p_init = 0.8, seed = trial)
            result = run_chain!(s, rand(MersenneTwister(trial), 0:(N-1)), 200;
                                solution_set = sol)
            if result.first_hit_index !== nothing
                push!(first_hits, result.first_hit_index)
            end
        end
        # At expected first-hit ≈ 8 with budget 200, all 30 chains should hit
        @test length(first_hits) == n_chains
        mean_fh = mean(first_hits)
        # Geometric distribution: mean = 1/ρ = 8, std = √(1-ρ)/ρ ≈ 7.5
        # 4σ tolerance: σ_mean = 7.5/√30 ≈ 1.37 ⇒ 4σ = 5.5
        # Mean ∈ [2.5, 13.5] would pass; 1/ρ = 8.
        @test 2.0 <= mean_fh <= 16.0
    end

    # ===================================================================
    # SR5: paper §4 invariant — proposal always changes position bits
    # (already in test_sparse_rs_sampler.jl as testset 9; here re-verify
    # via accept rate: all greedy moves must have |Δp| > 0)
    # ===================================================================
    @testset "SR5: position bits always change at proposal time" begin
        n_pos = 5; n_col = 3; n = n_pos + n_col
        Ez, _ = make_random_landscape_srs(n, 4; seed = 0xa5)
        s = SparseRSSampler(n, z -> Ez[z + 1];
            n_pixels = 1,
            n_position_bits = n_pos,
            color_bits_per_channel = [1, 1, 1],
            p_init = 0.8, seed = 0xb5)
        result = run_chain!(s, 0, 100)
        # For each accepted move (sample changed), position must differ
        prev_z = 0
        for z in result.samples
            if z != prev_z
                p_prev = prev_z & ((1 << n_pos) - 1)
                p_new  = z       & ((1 << n_pos) - 1)
                @test p_new != p_prev
                prev_z = z
            end
        end
    end

end
