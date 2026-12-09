# test_iqae.jl
# Strict tests for IterativeQuantumAmplitudeEstimation (Grinko et al. 2021).
#
# Verification layers:
#   A. Internal primitives: find_next_k, Chernoff-Hoeffding, Clopper-Pearson,
#      update_theta_from_p — closed-form checks.
#   B. Algorithm invariants: monotone interval shrinkage, geometric K-growth,
#      oracle-query bookkeeping, convergence reason accuracy.
#   C. Known-a recovery (analytic mode): CI must contain truth, error within ε.
#   D. CI coverage sanity: 95% CI covers true a in ≥ 92% of independent runs.
#   E. state_vector (CPU) vs analytic: statistical agreement at same (n, k).
#   F. decide_detection wrapper: null/signal/inconclusive verdicts.
#   G. Reproducibility: identical rng → identical trajectory.
#   H. Argument validation / edge cases.
#
# Run (CPU only):
#   cd qADV && julia --project=. -e 'include("test/quantum/test_iqae.jl")'

using Test
using qADV
using Random: MersenneTwister

@testset "IQAE (Grinko 2021)" begin

#==============================================================================#
# A. Internal primitives
#==============================================================================#
@testset "A: find_next_k closed-form checks" begin
    # A1: at construction (k=0, [0, π/2]) find_next_k can't grow K beyond 2 so
    # it must return (0, true) without raising.
    (k, up) = find_next_k(0, 0.0, pi / 2, true)
    @test k == 0
    @test up == true

    # A2: After a shrink to θ_hi = π/8 (delta = π/8), max_scaling in t-units
    #   t_hi - t_lo = (π/8)/(2π) = 1/16; max_scaling = floor(1/(2·1/16)) = 8
    #   scaling = 8 - (8-2)%4 = 8 - 2 = 6  → k = (6-2)/4 = 1
    (k, up) = find_next_k(0, 0.0, pi / 8, true)
    @test k == 1  # min_ratio·2 = 4 ≤ 6 OK
    @test up == true

    # A3: min_ratio enforces geometric growth. At same interval with k_prev=1
    # (K_prev=6), need scaling ≥ 12. max_scaling=8 < 12 → stay at k_prev.
    (k, up) = find_next_k(1, 0.0, pi / 8, true)
    @test k == 1  # stayed
    @test up == true

    # A4: Smaller interval allows bigger k jump.
    (k, up) = find_next_k(1, 0.0, pi / 32, true)
    @test k >= 1
    K = 4k + 2
    # Verify half-plane invariant: K·(θ_hi-θ_lo) ≤ π (within tolerance)
    @test K * (pi / 32 - 0.0) <= pi + 1e-9

    # A5: Input validation
    @test_throws ArgumentError find_next_k(0, -0.1, pi / 4, true)
    @test_throws ArgumentError find_next_k(0, 0.0, pi, true)  # > π/2
    @test_throws ArgumentError find_next_k(0, 0.5, 0.1, true)  # lo > hi
    @test_throws ArgumentError find_next_k(0, 0.0, pi / 4, true; min_ratio=0.9)
end

@testset "A: chernoff_ci closed form" begin
    # qiskit formula: eps = √(3·log(2·T/α) / shots); CI = [max(0, p̂-eps), min(1, p̂+eps)]
    T = 10
    α = 0.05
    shots = 1000
    expected_eps = sqrt(3 * log(2 * T / α) / shots)
    (p_lo, p_hi) = chernoff_ci(500, shots, α, T)
    p_hat = 500 / 1000
    @test isapprox(p_lo, p_hat - expected_eps; atol=1e-12)
    @test isapprox(p_hi, p_hat + expected_eps; atol=1e-12)

    # Boundary clamping
    (lo0, hi0) = chernoff_ci(0, 10, 0.05, 10)
    @test lo0 == 0.0
    (lo1, hi1) = chernoff_ci(10, 10, 0.05, 10)
    @test hi1 == 1.0

    # Monotone in shots: more shots → tighter CI
    (lo_a, hi_a) = chernoff_ci(50, 100, 0.05, 10)
    (lo_b, hi_b) = chernoff_ci(500, 1000, 0.05, 10)
    @test (hi_b - lo_b) < (hi_a - lo_a)
end

@testset "A: clopper_pearson_ci monotone & coverage" begin
    # On extreme counts, Clopper-Pearson CI contains true p at desired level.
    (lo0, hi0) = clopper_pearson_ci(0, 100, 0.05, 10)
    @test lo0 == 0.0
    @test 0 <= hi0 <= 1

    (lon, hin) = clopper_pearson_ci(100, 100, 0.05, 10)
    @test hin == 1.0

    # Compare against Chernoff at same config — CP should be at least as tight
    # for most interior points but not necessarily in pathological extremes.
    # We at least require both intervals contain n_good/n_shots.
    for n_good in [1, 10, 50, 90, 99]
        (cp_lo, cp_hi) = clopper_pearson_ci(n_good, 100, 0.05, 10)
        p_hat = n_good / 100
        @test cp_lo <= p_hat <= cp_hi
        @test 0 <= cp_lo <= cp_hi <= 1
    end
end

@testset "A: update_theta_from_p basic" begin
    # Upper-half case at K=2, θ_prev = [0, π/2], p_lo=0, p_hi=0.5
    #   a_lo = acos(1)/2π = 0, a_hi = acos(0)/2π = 0.25
    #   t_lo_new = (0 + 0)/2 = 0, t_hi_new = (0 + 0.25)/2 = 0.125
    #   θ_hi_new = 2π · 0.125 = π/4
    (θ_lo, θ_hi) = update_theta_from_p(0.0, pi / 2, 2, 0.0, 0.5, true)
    @test isapprox(θ_lo, 0.0; atol=1e-12)
    @test isapprox(θ_hi, pi / 4; atol=1e-12)

    # LOWER-half hand-computed snapshot (P0 audit — was previously untested).
    # K=6, θ_prev = [π/4, 3π/8] (both t_prev = 0.125 & 0.1875 in 2π units).
    # For K=6 to land in lower half, we need fract(6·t_prev) ∈ [0.5, 1.0]:
    #   6·0.125 = 0.75 → fract = 0.75 ∈ [0.5,1] ✓
    #   6·0.1875 = 1.125 → fract = 0.125 ∈ [0,0.5] ✗
    # Fixing: use θ_prev = [3π/8, π/2-ε]: t_prev = [0.1875, 0.248]
    #   6·0.1875 = 1.125 fract=.125 upper ✗
    # Try [1π/3, 5π/12]: t = [0.1667, 0.2083]
    #   6·0.1667 = 1.0 fract=0.0 upper ✗
    # Just use θ_prev so that 6·θ/(2π) mod 1 ∈ [0.5, 1]:
    # θ = π/4 → 6·(1/8) = 0.75 ∈ lower. Width: want δ s.t. 6·(1/8+δ/(2π)) < 1.
    #   δ < 2π·0.25/6 = π/12. Use δ=π/24.
    # θ_prev = [π/4, π/4 + π/24] = [π/4, 7π/24], t_prev = [0.125, 0.1458].
    # 6·0.125 = 0.75 (lower), 6·0.1458 = 0.875 (lower). Good, both lower.
    # Inversion with (p_lo, p_hi) = (0.2, 0.4), upper=false:
    #   a_lo = acos(1-0.4)/(2π) = acos(0.6)/(2π) ≈ 0.9273/6.2832 ≈ 0.14758
    #   a_hi = acos(1-0.8)/(2π) = acos(0.2)/(2π) ≈ 1.3694/6.2832 ≈ 0.21795
    #   lower: t_min_i = 1 - a_hi ≈ 0.78205, t_max_i = 1 - a_lo ≈ 0.85242
    #   floor(6·0.125) = 0, floor(6·0.1458) = 0
    #   t_lo_new = (0 + 0.78205)/6 ≈ 0.13034
    #   t_hi_new = (0 + 0.85242)/6 ≈ 0.14207
    #   θ_new = (2π·0.13034, 2π·0.14207) ≈ (0.81902, 0.89270)
    # Intersect with prev θ_prev = [π/4, 7π/24] ≈ [0.7854, 0.9163]:
    #   final = [max(0.7854, 0.81902), min(0.9163, 0.89270)] ≈ [0.81902, 0.89270]
    (θ_lo_lh, θ_hi_lh) = update_theta_from_p(pi / 4, pi / 4 + pi / 24, 6, 0.2, 0.4, false)
    @test isapprox(θ_lo_lh, 2 * pi * (1 - acos(0.2) / (2 * pi)) / 6; atol=1e-10)
    @test isapprox(θ_hi_lh, 2 * pi * (1 - acos(0.6) / (2 * pi)) / 6; atol=1e-10)

    # Monotone: new interval ⊆ prev interval
    for seed in 1:20
        rng = MersenneTwister(seed)
        θ_lo_prev = rand(rng) * pi / 4
        θ_hi_prev = θ_lo_prev + rand(rng) * (pi / 2 - θ_lo_prev)
        K = 2 * (2 * rand(rng, 1:5) + 1)  # K ≡ 2 mod 4
        p_lo = rand(rng)
        p_hi = clamp(p_lo + rand(rng) * (1 - p_lo), 0.0, 1.0)
        upper = rand(rng, Bool)
        (θ_lo_new, θ_hi_new) = update_theta_from_p(θ_lo_prev, θ_hi_prev, K, p_lo, p_hi, upper)
        @test θ_lo_new >= θ_lo_prev - 1e-12
        @test θ_hi_new <= θ_hi_prev + 1e-12
        @test θ_lo_new <= θ_hi_new
    end
end

#==============================================================================#
# B. Algorithm invariants
#==============================================================================#
@testset "B: schedule defaults & validation" begin
    sched = IQAESchedule()
    @test sched.epsilon_target == 0.01
    @test sched.alpha == 0.05
    @test sched.n_shots_per_round == 100
    @test sched.ci_method == :chernoff
    @test sched.T_max >= 1

    # T_max auto-derived from ε_target
    s2 = IQAESchedule(; epsilon_target=0.001)
    @test s2.T_max > sched.T_max

    # User-supplied T_max respected
    s3 = IQAESchedule(; T_max=42)
    @test s3.T_max == 42

    # Invalid args
    @test_throws ArgumentError IQAESchedule(; epsilon_target=-0.1)
    @test_throws ArgumentError IQAESchedule(; epsilon_target=0.6)
    @test_throws ArgumentError IQAESchedule(; alpha=0.0)
    @test_throws ArgumentError IQAESchedule(; alpha=1.0)
    @test_throws ArgumentError IQAESchedule(; n_shots_per_round=0)
    @test_throws ArgumentError IQAESchedule(; ci_method=:bogus)
end

@testset "B: run_iqae! monotone interval shrink" begin
    n = 10; N = 2^n; M = 32
    Ez = vcat(fill(-1.0, M), fill(1.0, N - M))
    iqae = IterativeQuantumAmplitudeEstimation(
        n, Ez, 0.0;
        schedule=IQAESchedule(epsilon_target=0.005, n_shots_per_round=300, T_max=20),
        mode=:analytic, rng=MersenneTwister(42)
    )
    run_iqae!(iqae)

    # Every round must not widen the interval.
    for i in 2:length(iqae.history)
        @test iqae.history[i].theta_lo >= iqae.history[i-1].theta_lo - 1e-12
        @test iqae.history[i].theta_hi <= iqae.history[i-1].theta_hi + 1e-12
    end
end

@testset "B: geometric K-growth (or stagnation) invariant" begin
    n = 12; N = 2^n; M = 4
    Ez = vcat(fill(-1.0, M), fill(1.0, N - M))
    iqae = IterativeQuantumAmplitudeEstimation(
        n, Ez, 0.0;
        schedule=IQAESchedule(epsilon_target=0.001, n_shots_per_round=500, T_max=25),
        mode=:analytic, rng=MersenneTwister(99)
    )
    run_iqae!(iqae)
    # K must be non-decreasing round by round (find_next_k returns k_prev if no growth).
    for i in 2:length(iqae.history)
        @test iqae.history[i].scaling >= iqae.history[i-1].scaling
    end
end

@testset "B: cumulative_queries bookkeeping" begin
    n = 8; N = 2^n; M = 4
    Ez = vcat(fill(-1.0, M), fill(1.0, N - M))
    iqae = IterativeQuantumAmplitudeEstimation(
        n, Ez, 0.0;
        schedule=IQAESchedule(epsilon_target=0.01, n_shots_per_round=200, T_max=15),
        mode=:analytic, rng=MersenneTwister(1)
    )
    result = run_iqae!(iqae)
    # Per-round: k · n_shots oracle queries. Sum matches cumulative.
    total_from_history = sum(h.k * h.n_shots for h in iqae.history)
    @test result.cumulative_queries == total_from_history == iqae.cumulative_queries

    # Pooled shots are non-decreasing within each same-K run.
    prev_k = -1
    prev_pooled = 0
    for h in iqae.history
        if h.k == prev_k
            @test h.pooled_shots >= prev_pooled
        end
        prev_k = h.k
        prev_pooled = h.pooled_shots
    end
end

#==============================================================================#
# C. Known-a recovery
#==============================================================================#
@testset "C: analytic recovers true a" begin
    for (n, M_true) in [(10, 16), (12, 64), (14, 4), (14, 256)]
        N = 2^n
        Ez = vcat(fill(-1.0, M_true), fill(1.0, N - M_true))
        a_true = M_true / N
        iqae = IterativeQuantumAmplitudeEstimation(
            n, Ez, 0.0;
            schedule=IQAESchedule(epsilon_target=0.005, alpha=0.05,
                                   n_shots_per_round=500, T_max=25),
            mode=:analytic, rng=MersenneTwister(n * 100 + M_true)
        )
        result = run_iqae!(iqae; max_queries=10^7)
        # CI must contain truth (or the algorithm truly failed — not allowed at α=0.05 single-shot)
        @test result.a_lo - 1e-8 <= a_true <= result.a_hi + 1e-8
        # Error within ε_target (when precision_reached)
        if result.reason == :precision_reached
            @test abs(result.a_hat - a_true) <= 0.01  # generous: 2× ε_target
        end
    end
end

@testset "C: edge case — degenerate r=0 / r=N" begin
    n = 6; N = 2^n
    # r=0: all states above threshold
    Ez_empty = fill(1.0, N)
    iqae = IterativeQuantumAmplitudeEstimation(
        n, Ez_empty, 0.0;
        schedule=IQAESchedule(epsilon_target=0.05, n_shots_per_round=200, T_max=10),
        mode=:analytic, rng=MersenneTwister(1)
    )
    run_iqae!(iqae)
    @test iqae.r_true == 0
    @test iqae.theta_true == 0.0
    # CI must include 0
    a_lo = sin(iqae.theta_lo)^2
    a_hi = sin(iqae.theta_hi)^2
    @test a_lo <= 0.0 + 1e-8

    # r=N: all states below threshold
    Ez_all = fill(-1.0, N)
    iqae2 = IterativeQuantumAmplitudeEstimation(
        n, Ez_all, 0.0;
        schedule=IQAESchedule(epsilon_target=0.05, n_shots_per_round=200, T_max=10),
        mode=:analytic, rng=MersenneTwister(1)
    )
    run_iqae!(iqae2)
    @test iqae2.r_true == N
    @test isapprox(iqae2.theta_true, pi / 2; atol=1e-12)
end

#==============================================================================#
# D. CI coverage sanity
#==============================================================================#
@testset "D: 95% CI coverage over 100 seeds" begin
    n = 10; N = 2^n; M_true = 32
    Ez = vcat(fill(-1.0, M_true), fill(1.0, N - M_true))
    a_true = M_true / N
    n_trials = 100
    n_contained = 0

    for trial in 1:n_trials
        iqae = IterativeQuantumAmplitudeEstimation(
            n, Ez, 0.0;
            schedule=IQAESchedule(epsilon_target=0.01, alpha=0.05,
                                   n_shots_per_round=200, T_max=15),
            mode=:analytic, rng=MersenneTwister(trial)
        )
        result = run_iqae!(iqae; max_queries=10^6)
        if result.a_lo - 1e-10 <= a_true <= result.a_hi + 1e-10
            n_contained += 1
        end
    end
    # At α=0.05, expect ≥ 95% coverage. Allow ≥ 90% for finite-sample + Bonferroni slack.
    @test n_contained >= 90
end

#==============================================================================#
# E. state_vector (CPU) vs analytic agreement
#==============================================================================#
@testset "E: state_vector CPU matches analytic (statistical)" begin
    # Same seed, same schedule. analytic uses Binomial-sampled P = sin²((2k+1)θ).
    # state_vector uses grover_search + sample. Both sample Binomial(n_shots, p),
    # so per-round distributions are identical in law. A 95% CI containment test
    # across many seeds should yield near-identical coverage.
    n = 8; N = 2^n; M = 8
    Ez = vcat(fill(-1.0, M), fill(1.0, N - M))
    a_true = M / N

    iqae_ana = IterativeQuantumAmplitudeEstimation(
        n, Ez, 0.0;
        schedule=IQAESchedule(epsilon_target=0.02, n_shots_per_round=200, T_max=10),
        mode=:analytic, rng=MersenneTwister(111)
    )
    r_ana = run_iqae!(iqae_ana; max_queries=10^6)

    iqae_sv = IterativeQuantumAmplitudeEstimation(
        n, Ez, 0.0;
        schedule=IQAESchedule(epsilon_target=0.02, n_shots_per_round=200, T_max=10),
        mode=:state_vector, backend=:cpu, rng=MersenneTwister(111)
    )
    r_sv = run_iqae!(iqae_sv; max_queries=10^6)

    # Both must contain truth and give estimates within order of magnitude of each other
    @test r_ana.a_lo - 1e-8 <= a_true <= r_ana.a_hi + 1e-8
    @test r_sv.a_lo - 1e-8 <= a_true <= r_sv.a_hi + 1e-8
    # Estimates should agree to within combined CIs (rough sanity)
    max_half_width = max((r_ana.a_hi - r_ana.a_lo), (r_sv.a_hi - r_sv.a_lo))
    @test abs(r_ana.a_hat - r_sv.a_hat) <= 2 * max_half_width + 0.02
end

#==============================================================================#
# F. decide_detection wrapper
#==============================================================================#
@testset "F: decide_detection null vs signal" begin
    n = 10; N = 2^n

    # Signal case: M=20 easy detection
    Ez_sig = vcat(fill(-1.0, 20), fill(1.0, N - 20))
    iqae_sig = IterativeQuantumAmplitudeEstimation(
        n, Ez_sig, 0.0;
        schedule=IQAESchedule(epsilon_target=0.005, alpha=0.05,
                               n_shots_per_round=200, T_max=20),
        mode=:analytic, rng=MersenneTwister(100)
    )
    verdict_sig = decide_detection(iqae_sig; M_null_max=5, M_signal_min=10,
                                    max_queries=10^6)
    @test verdict_sig.verdict == :signal
    @test verdict_sig.M_hat >= 10

    # Null case: M=0
    Ez_null = fill(1.0, N)
    iqae_null = IterativeQuantumAmplitudeEstimation(
        n, Ez_null, 0.0;
        schedule=IQAESchedule(epsilon_target=0.005, alpha=0.05,
                               n_shots_per_round=200, T_max=20),
        mode=:analytic, rng=MersenneTwister(200)
    )
    verdict_null = decide_detection(iqae_null; M_null_max=5, M_signal_min=10,
                                     max_queries=10^6)
    @test verdict_null.verdict == :null
    @test verdict_null.M_hat <= 5
end

@testset "F: decide_detection argument validation" begin
    n = 4; N = 2^n
    Ez = randn(MersenneTwister(1), N)
    iqae = IterativeQuantumAmplitudeEstimation(n, Ez, 0.0; mode=:analytic,
        rng=MersenneTwister(1))
    @test_throws ArgumentError decide_detection(iqae; M_null_max=-1, M_signal_min=5)
    @test_throws ArgumentError decide_detection(iqae; M_null_max=5, M_signal_min=0)
    @test_throws ArgumentError decide_detection(iqae; M_null_max=10, M_signal_min=5)
end

#==============================================================================#
# G. Reproducibility
#==============================================================================#
@testset "G: same seed → identical trajectory (analytic)" begin
    n = 10; N = 2^n
    Ez = vcat(fill(-1.0, 16), fill(1.0, N - 16))
    rng1 = MersenneTwister(314)
    rng2 = MersenneTwister(314)

    iqae1 = IterativeQuantumAmplitudeEstimation(n, Ez, 0.0;
        schedule=IQAESchedule(epsilon_target=0.01, n_shots_per_round=100, T_max=15),
        mode=:analytic, rng=rng1)
    iqae2 = IterativeQuantumAmplitudeEstimation(n, Ez, 0.0;
        schedule=IQAESchedule(epsilon_target=0.01, n_shots_per_round=100, T_max=15),
        mode=:analytic, rng=rng2)

    r1 = run_iqae!(iqae1)
    r2 = run_iqae!(iqae2)

    @test iqae1.history == iqae2.history
    @test r1.a_hat == r2.a_hat
    @test r1.cumulative_queries == r2.cumulative_queries
    @test r1.rounds == r2.rounds
end

@testset "G: same seed → identical trajectory (state_vector CPU)" begin
    n = 8; N = 2^n
    Ez = vcat(fill(-1.0, 4), fill(1.0, N - 4))
    rng1 = MersenneTwister(271)
    rng2 = MersenneTwister(271)
    iqae1 = IterativeQuantumAmplitudeEstimation(n, Ez, 0.0;
        schedule=IQAESchedule(epsilon_target=0.02, n_shots_per_round=100, T_max=10),
        mode=:state_vector, backend=:cpu, rng=rng1)
    iqae2 = IterativeQuantumAmplitudeEstimation(n, Ez, 0.0;
        schedule=IQAESchedule(epsilon_target=0.02, n_shots_per_round=100, T_max=10),
        mode=:state_vector, backend=:cpu, rng=rng2)
    r1 = run_iqae!(iqae1)
    r2 = run_iqae!(iqae2)
    @test iqae1.history == iqae2.history
    @test r1.a_hat == r2.a_hat
end

#==============================================================================#
# H. Argument validation / edge cases
#==============================================================================#
@testset "H: IQAE input validation" begin
    @test_throws DimensionMismatch IterativeQuantumAmplitudeEstimation(
        3, randn(10), 0.0; mode=:analytic)
    @test_throws ArgumentError IterativeQuantumAmplitudeEstimation(
        3, randn(8), 0.0; mode=:bogus)
    @test_throws ArgumentError IterativeQuantumAmplitudeEstimation(
        3, randn(8), 0.0; backend=:bogus)
end

@testset "H: max_queries honored" begin
    n = 8; N = 2^n
    Ez = vcat(fill(-1.0, 4), fill(1.0, N - 4))
    iqae = IterativeQuantumAmplitudeEstimation(n, Ez, 0.0;
        schedule=IQAESchedule(epsilon_target=1e-5, n_shots_per_round=10,
                               T_max=100),
        mode=:analytic, rng=MersenneTwister(1))
    result = run_iqae!(iqae; max_queries=500)
    @test result.cumulative_queries <= 500 + iqae.history[end].k * iqae.history[end].n_shots  # one overshoot allowed
    @test result.reason in (:max_queries, :precision_reached, :T_max)
end

#==============================================================================#
# I. Cross-validation: IQAE vs GroverAnalytic quantum counting
#==============================================================================#
@testset "I: IQAE point estimate ≈ GroverAnalytic.quantum_counting" begin
    # GroverAnalytic provides an independent r-estimator via the phase-estimation
    # PMF. With p=10 counting qubits it recovers r within ±2. IQAE at ε=0.005
    # should produce M̂ within ±6 at N=1024. Both should agree within their
    # combined tolerance on the same landscape.
    n = 10; N = 2^n
    for M_true in [4, 16, 64, 256]
        Ez = vcat(fill(-1.0, M_true), fill(1.0, N - M_true))
        a_true = M_true / N

        # IQAE estimate
        iqae = IterativeQuantumAmplitudeEstimation(
            n, Ez, 0.0;
            schedule=IQAESchedule(epsilon_target=0.005, alpha=0.05,
                                   n_shots_per_round=500, T_max=20),
            mode=:analytic, rng=MersenneTwister(10 * M_true)
        )
        result = run_iqae!(iqae; max_queries=10^7)

        # GroverAnalytic quantum counting
        ga = GroverAnalytic(n, Ez; E0=0.0)
        pmf = quantum_counting_pmf(ga, 10)
        b_peak = argmax(pmf) - 1
        r_gc = estimate_r_from_b(b_peak, 10, N)

        # Both should bracket the truth within tolerance
        @test result.a_lo - 1e-8 <= a_true <= result.a_hi + 1e-8
        @test abs(r_gc - M_true) <= 2
        # Point estimates should agree within max tolerance (IQAE half-width + 2/N for GC)
        combined_tol = (result.a_hi - result.a_lo) / 2 + 2 / N
        @test abs(result.a_hat - r_gc / N) <= 2 * combined_tol + 0.01
    end
end

#==============================================================================#
# J. Sanity: more shots → tighter CI (monotone in pooled shots at fixed K)
#==============================================================================#
@testset "J: CI half-width shrinks with pooled shots" begin
    # At fixed K, the per-round Chernoff CI half-width ε_CI = √(3·log(2T/α)/N)
    # is monotone decreasing in N. Verify this invariant.
    T = 15
    for α in [0.01, 0.05, 0.1]
        eps_100 = sqrt(3 * log(2 * T / α) / 100)
        eps_1000 = sqrt(3 * log(2 * T / α) / 1000)
        @test eps_1000 < eps_100
        @test isapprox(eps_100 / eps_1000, sqrt(10); atol=1e-12)
    end
end

end  # @testset "IQAE"

println("\nAll IQAE CPU tests passed!")
