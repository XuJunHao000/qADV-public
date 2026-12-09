"""
Tests for `VanillaGroverSampler`.

Covers:
  1. vanilla Grover k* is in the QPE-counting envelope around the textbook
     √(N/r) rule for small n.
  2. vanilla Grover with retry-until-marked: every sampled state is marked,
     accept_rate is exactly 1.0.
  3. vanilla Grover samples are i.i.d. — different seeds produce different
     sequences (k* itself is seed-dependent through the QPE counting).
  4. SamplerResult fields (samples, accept_rate ∈ [0,1], proposals,
     first_hit_index) are well-formed.
"""

using Test
using Random
using Statistics
using qADV


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

"""Random landscape with exactly `r` marked states (E=-1) and (N-r) non-marked (E=+1).
Deterministic given `seed`; returns (Ez, solution_set)."""
function make_barrier_landscape(n::Int, r::Int; seed::Int = 0)
    N = 1 << n
    @assert 1 <= r < N
    rng = MersenneTwister(seed)
    marked_pos = Random.shuffle(rng, collect(0:(N - 1)))[1:r]
    Ez = fill(+1.0, N)
    for pos in marked_pos
        Ez[pos + 1] = -1.0
    end
    return Ez, Set{Int}(marked_pos)
end


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

@testset "VanillaGroverSampler" begin

    # ----------------------------------------------------------------
    # 1. k* is in the QPE-counting envelope around the textbook value.
    # ----------------------------------------------------------------
    # VanillaGroverSampler always derives k* from a two-stage QPE-counted M̂,
    # never from the true M, so k* is a random variable around the textbook
    # k_textbook = round((π/4)√(N/r)). BHMT 2002 single-attempt counting
    # success ≥ 81% gives a relative envelope on M̂ that, after the round,
    # widens to roughly a factor-2 envelope on k*. We assert that envelope.
    @testset "k* in QPE counting envelope of textbook value" begin
        n = 10; N = 1 << n
        for r in (1, 4, 16, 64)
            Ez, _ = make_barrier_landscape(n, r; seed = r)
            s = VanillaGroverSampler(n, Ez; threshold = 0.0, seed = 123)
            k_textbook = max(1, round(Int, (pi / 4) * sqrt(N / r)))
            @test 1 <= s.k_star <= max(2, 2 * k_textbook)
        end
    end

    # ----------------------------------------------------------------
    # 2. Retry-until-marked: every sample is a marked state
    # ----------------------------------------------------------------
    @testset "retry-until-marked invariant" begin
        n = 10
        Ez, sol = make_barrier_landscape(n, 4; seed = 7)
        s = VanillaGroverSampler(n, Ez; threshold = 0.0, seed = 7)
        result = run_chain!(s, 0, 500; solution_set = sol)

        # Retry-until-marked guarantees every sample is in the solution set.
        @test all(z -> z in sol, result.samples)
        @test result.accept_rate == 1.0
        @test result.first_hit_index == 1   # first sample is marked by construction
    end

    # ----------------------------------------------------------------
    # 3. Samples are i.i.d. — different seeds produce different sequences
    # ----------------------------------------------------------------
    @testset "vanilla Grover i.i.d." begin
        n = 8; r = 8; N = 1 << n
        Ez, sol = make_barrier_landscape(n, r; seed = 11)
        s1 = VanillaGroverSampler(n, Ez; threshold = 0.0, seed = 1)
        s2 = VanillaGroverSampler(n, Ez; threshold = 0.0, seed = 2)
        r1 = run_chain!(s1, 0, 200; solution_set = sol)
        r2 = run_chain!(s2, 0, 200; solution_set = sol)
        @test r1.samples != r2.samples
        # k* is derived from the seed-dependent QPE-counted M̂, NOT from true M
        # (BHMT 2002 single-attempt counting is stochastic: 81% landing on the
        # nearest-discrete bin, the remaining 19% spread over neighbours). So
        # s1.k_star == s2.k_star does NOT hold across seeds. We only require
        # both fall in the QPE envelope around the textbook value.
        k_textbook = max(1, round(Int, (pi / 4) * sqrt(N / r)))
        @test 1 <= s1.k_star <= max(2, 2 * k_textbook)
        @test 1 <= s2.k_star <= max(2, 2 * k_textbook)
        # accept_rate is 1.0 by retry-until-marked construction, seed-invariant
        @test r1.accept_rate ≈ r2.accept_rate
    end

    # ----------------------------------------------------------------
    # 4. SamplerResult well-formedness
    # ----------------------------------------------------------------
    @testset "SamplerResult shape" begin
        n = 8
        Ez, sol = make_barrier_landscape(n, 4; seed = 3)

        sg = VanillaGroverSampler(n, Ez; threshold = 0.0, seed = 3)
        r_g = run_chain!(sg, 0, 30; solution_set = sol)
        @test length(r_g.samples) == 30
        @test 0.0 <= r_g.accept_rate <= 1.0
        @test length(r_g.proposals) == 30
    end

end
