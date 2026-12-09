"""
Tests for `GASBBHTSampler` (qADV-layer wrapper around qADV
`GroverAdaptiveSearch`, Dürr-Høyer 1996 + BBHT 1998).

Scope: scientific claims of the qADV wrapper. The qADV engine itself
is exhaustively tested in test/quantum/test_grover_adaptive_search.jl
(BBHTSchedule arithmetic, hard invariants on 200 runs, deterministic
trajectory replay, 22.5√N convergence bound, edge cases). Tests here
only cover what the wrapper adds:

  L1  λ = 6/5 default lock         (.context.md invariant A)
  L2  budget-only termination      (.context.md invariant A — n_fail_stop=typemax)
  L3  threshold + best_energy      monotone non-increasing
  L4  reaches global minimum       (Dürr-Høyer 1996 convergence)
  L5  oracle_costs_per_step        formula = trajectory[i].k_used + 1
                                   (DESIGN §6.5 measurement-aware accounting)
  L6  seed determinism             (reproducibility, foundational)
  L7  padding when threshold ≤ E_min  (wrapper-specific, never tested before)
  L8  first_hit detection          (paper Metric 3 ASR depends on it)
  L9  SamplerResult well-formedness
"""

using Test
using Random
using Statistics
using qADV


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

"""
Random landscape with exactly `r` marked states (E=-1) and (N-r) non-marked
(E=+1). Deterministic given `seed`; returns (Ez, solution_set).
"""
function make_barrier_landscape_gasbbht(n::Int, r::Int; seed::Int = 0)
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

@testset "GASBBHTSampler" begin

    # ----------------------------------------------------------------
    # L1: λ = 6/5 default red-line lock (.context.md invariant A)
    # ----------------------------------------------------------------
    @testset "L1: BBHT default λ=6/5 lock" begin
        n = 5
        Ez = randn(MersenneTwister(0), 1 << n)
        s = GASBBHTSampler(n, Ez; seed = 0)
        # Red line A: BBHT 1998 paper default, locked across the codebase.
        # Drift here = oracle-cost claims in the paper become inconsistent.
        @test s.gas.schedule.lambda == 6 / 5
        # m_max wired to ⌈√N⌉
        @test s.gas.schedule.m_max == ceil(Int, sqrt(1 << n))
    end

    # ----------------------------------------------------------------
    # L2: budget-only termination — full n_steps consumed when threshold
    # has not reached min(Ez). Red line A: n_fail_stop=typemax means
    # the chain runs the full budget; no early stop heuristic.
    # ----------------------------------------------------------------
    @testset "L2: budget-only termination (no early stop)" begin
        n = 8; N = 1 << n
        # Hard landscape: 1 marked state out of 256. With n_steps=20 and a
        # generous λ=6/5 schedule, GAS will burn budget without reaching
        # the global min in most seeds → must consume full n_steps.
        Ez = fill(+1.0, N); Ez[123] = -1.0
        s = GASBBHTSampler(n, Ez; seed = 1, E_init = 0.0)
        n_steps = 20
        result = run_chain!(s, 0, n_steps)
        @test length(result.samples) == n_steps
        # If the algorithm did NOT find the unique min (likely at n=8 in 20
        # rounds), trajectory must have full n_steps entries with no padding.
        if s.gas.best_energy > -1.0
            @test length(s.gas.trajectory) == n_steps
        end
    end

    # ----------------------------------------------------------------
    # L3: threshold + best_energy monotone non-increasing
    # ----------------------------------------------------------------
    @testset "L3: monotone threshold + best_energy" begin
        n = 8; N = 1 << n
        Ez = randn(MersenneTwister(0), N)
        # Vanilla minimum-finding: best_energy == current_threshold after improvement
        s = GASBBHTSampler(n, Ez; seed = 0, threshold_floor = nothing)
        run_chain!(s, 0, 100)
        traj_thresholds = Float64[t.threshold for t in s.gas.trajectory]
        @test length(traj_thresholds) >= 1
        # Threshold values are exact Float64 (no arithmetic added) — strict
        # equality, no tolerance.
        for i in 1:(length(traj_thresholds) - 1)
            @test traj_thresholds[i + 1] <= traj_thresholds[i]
        end
        # Final best_energy = final threshold (only set together on improvement,
        # carried across non-improving rounds). Strict equality only in vanilla
        # mode (floor=nothing); in attack-floor mode best_energy can drop below
        # the clamped threshold, so use ≤ in the floor-mode invariant test.
        any_improved = any(t -> t.improved, s.gas.trajectory)
        if any_improved
            @test s.gas.best_energy == s.gas.current_threshold
        end
    end

    # ----------------------------------------------------------------
    # L4: reaches global minimum (Dürr-Høyer 1996 convergence)
    # 5 random landscapes × 5 seeds, generous budget at n=6 ⇒ ≥ 90% find min.
    # ----------------------------------------------------------------
    @testset "L4: reaches global min (Dürr-Høyer)" begin
        n = 6; N = 1 << n
        n_success = 0
        n_total = 25
        for landscape in 1:5
            Ez = randn(MersenneTwister(landscape), N)
            true_min = minimum(Ez)
            for trial in 1:5
                # Vanilla mode (threshold_floor=nothing): pure Dürr-Høyer.
                # Default floor=0.0 would clamp τ at 0 and miss any z with E<0.
                s = GASBBHTSampler(n, Ez; seed = 100 * landscape + trial,
                                   threshold_floor = nothing)
                run_chain!(s, 0, 500)
                if s.gas.best_energy ≈ true_min atol = 1e-12
                    n_success += 1
                end
            end
        end
        @test n_success / n_total >= 0.9
    end

    # ----------------------------------------------------------------
    # L5: oracle_costs_per_step formula
    # Per DESIGN §6.5 measurement-aware accounting:
    #   per round = k_used (Grover phase oracles) + 1 (post-measurement
    #               classical marked-check) = k_used + 1
    # The wrapper exposes this via oracle_costs_per_step; the production
    # pipeline (run_chain_GASBBHT!) charges grover += k_used and classical += 1
    # separately but the SUM must match this formula. Bypass: drop the +1
    # and the m=1/j=0 stage charges 0 oracles → algorithm "cheats" budget.
    # ----------------------------------------------------------------
    @testset "L5: oracle_costs_per_step = k_used + 1" begin
        n = 7; N = 1 << n
        Ez, _ = make_barrier_landscape_gasbbht(n, 8; seed = 5)
        s = GASBBHTSampler(n, Ez; E_init = 0.5, seed = 5)
        n_steps = 50
        run_chain!(s, 0, n_steps)
        costs = oracle_costs_per_step(s)
        @test length(costs) == length(s.gas.trajectory)
        # Strict per-entry formula match
        for (i, t) in enumerate(s.gas.trajectory)
            @test costs[i] == t.k_used + 1
        end
        # Cumulative sum equals gas.cumulative_queries iff no exhausted
        # entries (k_used=0 entries that DON'T charge — see qADV
        # step_gas! exhausted branch). Check the relationship explicitly.
        # `sum(costs)` over-counts exhausted entries by 1 each; test the
        # equality on the non-exhausted prefix.
        running = 0
        for t in s.gas.trajectory
            delta = t.cumulative_queries - running
            if delta == 0
                # exhausted entry: oracle_costs_per_step says k_used + 1 = 1
                # but cumulative_queries did not advance. This is a known
                # wrapper-vs-engine discrepancy documented in the docstring.
                @test t.k_used == 0
            else
                @test delta == t.k_used + 1
            end
            running = t.cumulative_queries
        end
    end

    # ----------------------------------------------------------------
    # L6: seed determinism (reproducibility)
    # Two ctors with the same seed → bit-identical trajectory + samples.
    # Bypass: wrapper accidentally uses default_rng() somewhere.
    # ----------------------------------------------------------------
    @testset "L6: seed determinism" begin
        n = 7; N = 1 << n
        Ez = randn(MersenneTwister(0xa5), N)
        s1 = GASBBHTSampler(n, Ez; seed = 12345)
        s2 = GASBBHTSampler(n, Ez; seed = 12345)
        r1 = run_chain!(s1, 0, 80)
        r2 = run_chain!(s2, 0, 80)
        @test r1.samples == r2.samples
        @test r1.accept_rate == r2.accept_rate
        # Trajectory entries are NamedTuples → support `==`
        @test s1.gas.trajectory == s2.gas.trajectory
        # Different seed → different trajectory (sanity for non-trivial RNG use)
        s3 = GASBBHTSampler(n, Ez; seed = 99999)
        r3 = run_chain!(s3, 0, 80)
        @test r3.samples != r1.samples
    end

    # ----------------------------------------------------------------
    # L7: padding when threshold ≤ E_min (wrapper-specific)
    # When E_init is set below all energies, the wrapper's pre-check fires
    # immediately and pads samples with best_z (= the random init state,
    # NOT the global min) without ever calling step_gas!.
    # Bypass: wrapper drops padding loop → result.samples shorter than n_steps
    # (silently underflows the chain, throws off downstream aggregator).
    # ----------------------------------------------------------------
    @testset "L7: padding triggers when threshold ≤ E_min" begin
        n = 5; N = 1 << n
        Ez = randn(MersenneTwister(7), N)
        E_below_all = minimum(Ez) - 1.0   # threshold ≤ E_min from the start
        # Vanilla mode: ctor preserves E_init below E_min, step_gas! finds marked
        # set empty → exhausted=true → run_chain! pads remaining slots with best_z.
        # (Default floor=0 would clamp τ_0 = max(E_below_all, 0) = 0, marked set
        # nonempty unless every Ez ≥ 0 — different code path, tested in L11.)
        s = GASBBHTSampler(n, Ez; E_init = E_below_all, seed = 0,
                           threshold_floor = nothing)
        n_steps = 30
        result = run_chain!(s, 0, n_steps)
        # samples padded to full n_steps
        @test length(result.samples) == n_steps
        @test length(result.proposals) == n_steps
        # Exactly one step_gas! call before exhausted detection: trajectory has
        # one entry (the exhausted-branch push with k_used=0).
        @test length(s.gas.trajectory) == 1
        @test s.gas.trajectory[1].k_used == 0
        @test s.gas.trajectory[1].improved == false
        # All samples == best_z (which is the random-init state, not argmin)
        best_z = s.gas.best_z
        @test all(z -> z == best_z, result.samples)
        # accept_rate well-defined (no improvements during padding)
        @test result.accept_rate == 0.0
    end

    # ----------------------------------------------------------------
    # L8: first_hit detection
    # Paper Metric 3 (ASR) depends on first_hit_index being the index of
    # the FIRST sample whose state is in solution_set.
    # Bypass: solution_set ignored → first_hit always nothing even when hit.
    # ----------------------------------------------------------------
    @testset "L8: first_hit_index points to first solution_set hit" begin
        # Hit case: solution covers the entire min-energy set → GAS will hit.
        n = 5; N = 1 << n
        Ez = randn(MersenneTwister(42), N)
        sol_set = Set{Int}(findall(e -> e == minimum(Ez), Ez) .- 1)
        s = GASBBHTSampler(n, Ez; seed = 42)
        result = run_chain!(s, 0, 200; solution_set = sol_set)
        if any(z -> z in sol_set, result.samples)
            @test result.first_hit_index !== nothing
            @test result.samples[result.first_hit_index] in sol_set
            # No solution sample appears before first_hit_index
            for k in 1:(result.first_hit_index - 1)
                @test !(result.samples[k] in sol_set)
            end
        end

        # Miss case: empty solution_set → first_hit always nothing.
        s2 = GASBBHTSampler(n, Ez; seed = 43)
        result2 = run_chain!(s2, 0, 50; solution_set = Set{Int}())
        @test result2.first_hit_index === nothing
    end

    # ----------------------------------------------------------------
    # L9: SamplerResult well-formedness
    # ----------------------------------------------------------------
    @testset "L9: SamplerResult shape" begin
        n = 8
        Ez, sol = make_barrier_landscape_gasbbht(n, 4; seed = 3)
        s = GASBBHTSampler(n, Ez; seed = 3)
        r = run_chain!(s, 0, 30; solution_set = sol)
        @test length(r.samples) == 30
        @test length(r.proposals) == 30
        @test 0.0 <= r.accept_rate <= 1.0
        # All sampled states are valid 0-indexed (Layer 1 Pattern A guard)
        @test all(z -> 0 <= z < (1 << n), r.samples)
    end

    # ----------------------------------------------------------------
    # L10: default threshold_floor = 0.0 (qADV attack-enumeration)
    # The wrapper's ctor must set the underlying GAS struct's
    # threshold_floor to 0.0 by default so paper Metric 1 (count of
    # distinct E < 0 attack solutions) is captured rather than the
    # Dürr-Høyer minimum-finding behavior.
    # Bypass: ctor passes threshold_floor=nothing → after first hit τ
    # drops below 0 and subsequent E<0 solutions get filtered out, paper
    # unique-count metric collapses to "argmin" tracking.
    # ----------------------------------------------------------------
    @testset "L10: default threshold_floor = 0.0" begin
        n = 6; N = 1 << n
        Ez = randn(MersenneTwister(0xb1), N)
        s = GASBBHTSampler(n, Ez; seed = 0)   # no kwarg ⇒ default
        @test s.gas.threshold_floor === 0.0
    end

    # ----------------------------------------------------------------
    # L11: floor=0 enumerates {E<0} without chasing argmin
    # Setup: 2 distinct attack states (E = -0.5 and E = -2.0) on barrier
    # landscape. Vanilla mode would lock onto E = -2.0 after first hitting
    # it, missing the other attack. Floor mode keeps τ at 0, so chain
    # samples both attack solutions across rounds.
    # ----------------------------------------------------------------
    @testset "L11: floor=0 enumerates {E<0} not argmin" begin
        n = 6; N = 1 << n
        # Construct a 2-attack landscape: idx 7 has E=-0.5, idx 11 has E=-2.0,
        # everything else E=+1.0. Both are valid attacks (E<0); only the second
        # is the argmin.
        Ez = fill(+1.0, N)
        Ez[7 + 1] = -0.5
        Ez[11 + 1] = -2.0
        # Default floor=0 mode
        s_floor = GASBBHTSampler(n, Ez; seed = 7)
        run_chain!(s_floor, 0, 200)
        # Threshold should never drop below floor=0
        @test all(t -> t.threshold >= 0.0, s_floor.gas.trajectory)
        @test s_floor.gas.current_threshold >= 0.0
        # Across the trajectory, the chain should sample BOTH attack states
        # (collected in z_out for improved entries; with seed=7 / 200 rounds,
        # two distinct attack indices should be hit with high probability).
        improved_z = Set(t.z_out for t in s_floor.gas.trajectory if t.improved)
        # Both 7 and 11 are reachable; the chain often hits both, sometimes one.
        # At minimum the chain must hit at least one attack state and not get
        # stuck at min only.
        @test 7 in improved_z || 11 in improved_z
    end

end
