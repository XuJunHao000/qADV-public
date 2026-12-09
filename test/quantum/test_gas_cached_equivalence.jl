# Numerical equivalence test: cached vs lazy sample_grover produce identical
# z values for identical RNG state. This proves the GAS-BBHT performance fix
# (caching marked-first permutation in GroverAdaptiveSearch) does not change
# any chain trajectory — only its wall-clock + allocation cost.
#
# The cached and lazy paths in `sample_grover` (qADV/GroverAnalytic.jl) both
# consume 2 rand calls per sample in the same order:
#   r1 = rand(rng) < p     (marked-vs-unmarked decision)
#   r2 = rand(rng, 1:r) or rand(rng, (r+1):N)   (uniform within block)
# Lazy path stores marked first, then unmarked (`marked_indices ++ unmarked_indices`,
# both ascending Ez index). Cached path stores the same permutation (`sorted_idx`).
# So the two paths return the same z for the same RNG state.
#
# Run:
#   cd qADV && julia --project=. /tmp/test_gas_cached_equivalence.jl

using Test
using qADV
using Random
using Random: MersenneTwister
using Statistics: median
using qADV: GroverAnalytic, sample_grover

@testset "cached vs lazy sample_grover bit-exact equivalence" begin
    for (n, seed_ez, seed_rng, k) in [
            (8, 1, 100, 0),    # tiny landscape, k=0 (uniform)
            (8, 1, 100, 1),    # tiny, k=1
            (8, 2, 200, 3),    # different seed
            (12, 42, 7, 0),    # n=12
            (12, 42, 7, 5),    # n=12, k=5
            (14, 99, 13, 2),   # n=14
            (16, 11, 21, 1),   # n=16
        ]
        Random.seed!(seed_ez)
        Ez = randn(MersenneTwister(seed_ez), 1 << n)
        threshold = 0.0
        r = count(e -> e <= threshold, Ez)
        r > 0 || continue
        r < (1 << n) || continue

        # Cached path: sorted_idx pre-built by GroverAnalytic constructor with cache_sorted_idx=true
        g_cached = GroverAnalytic(n, Ez; E0=threshold, cache_sorted_idx=true)
        rng_a = MersenneTwister(seed_rng)

        # Lazy path: empty sorted_idx, supply marked_indices kwarg
        marked_indices = findall(e -> e <= threshold, Ez) .- 1
        theta = asin(sqrt(r / (1 << n)))
        k_opt = round(Int, max(0, π / (4 * theta) - 0.5))
        g_lazy = GroverAnalytic(n, 1 << n, r, theta, k_opt, r, Int[], 0)
        rng_b = MersenneTwister(seed_rng)

        # Many samples each, verify byte-for-byte agreement
        for _ in 1:200
            z_cached = sample_grover(g_cached, k, 1; rng=rng_a)[1]
            z_lazy = sample_grover(g_lazy, k, 1; marked_indices=marked_indices, rng=rng_b)[1]
            @test z_cached == z_lazy
        end
    end
end

# ---------------------------------------------------------------------------
# Higher-level test: full step_gas! trajectory is reproducible across cache
# rebuild boundaries.
# ---------------------------------------------------------------------------

@testset "step_gas! deterministic trajectory across cache rebuilds" begin
    # Construct a small landscape where threshold descends — forces multiple
    # cache rebuilds (one per threshold change).
    n = 10; N = 1 << n
    Random.seed!(7)
    Ez = randn(MersenneTwister(7), N)
    Ez_min = minimum(Ez)

    function run_traj(seed)
        gas = GroverAdaptiveSearch(n, Ez; E_init=median(Ez), rng=MersenneTwister(seed))
        traj = []
        for _ in 1:50
            res = step_gas!(gas)
            push!(traj, (gas.schedule.m_current, gas.cumulative_queries,
                         gas.current_threshold, res.z_out, res.improved, res.exhausted))
            res.exhausted && break
        end
        traj
    end

    # Two independent runs with the same seed must produce identical trajectories.
    # This confirms cache rebuild + reuse is deterministic (no global state leak).
    @test run_traj(2026) == run_traj(2026)
    @test run_traj(31415) == run_traj(31415)
    @test run_traj(2026) != run_traj(31415)  # but different seeds differ
end

println("\n[OK] Cached / lazy sample_grover equivalence tests passed.")
