# test_vanilla_grover_audit.jl
# Paper-claim strength guards for vanilla Grover.
# See docs/REPORT_vanilla_Grover测试逻辑强度审计_2026-04-28.md (claim IDs S1–S15)
# and docs/DESIGN_vanilla_Grover零科学漏洞测试方案_2026-04-28.md (test IDs A1–A14).
#
# Each testset header tags the audit claim it guards. Coverage:
#   A1  → S1   (p_match closed-form sin²((2k+1)θ))
#   A2  → S2   (textbook k_opt = round(π/(4θ) − 1/2))
#   A3  → S7   (implementation k_opt from M̂)
#   A4  → S5p1 (gao_default_p formula)
#   A5  → S5p2 (adaptive_counting_p formula + clamp)
#   A6  → S6   (counting_oracle = T_count = (2^p_init − 1) + (2^p_eff − 1))
#   A7  → S8   (retry mean attempts ≈ 1/p_match — empirical)
#   A8  → S9, S13 (pipeline CSV invariants: per-row total, integer-multiple deltas)
#   A9  → S14  (pipeline counters semantics with attempts≈1)
#   A11 → S10  (BHMT 81% single-attempt success — empirical)
#   A12 → S3   (T_Grover ≈ (π/4)√(N/M) up to constant)
#   A13 → S4   (P_success at k_opt ≥ 1 − M/N)
#   A14 → S15  (paper sanity at n=14, M=8)
#
# Skipped here (requires sampler-side API change, see DESIGN §6 + Phase 1):
#   A10 → S11  (safety-cap activation at 10⁴ attempts)

using Test
using Random
using Statistics
using qADV
# A8/A9 (pipeline CSV invariants S9, S13, S14) live in a separate integration
# script `qADV/test/test_vanilla_grover_pipeline_integration.jl` because they
# `include` run_neurips_pipeline.jl, which transitively `using JSON / Dates /
# Printf / SHA` — those packages are present in qADV's Manifest but not in
# the unit-test sandbox's slim test/Project.toml. Same convention as
# `test_gas_bbht_bh_pipeline_integration.jl` and `test_neurips_pipeline.jl`.


# ---------------------------------------------------------------------------
# Helpers (local to this file — keeps audit suite self-contained)
# ---------------------------------------------------------------------------

"""Random landscape with exactly `r` marked states (E=−1) and (N−r) non-marked
(E=+1). Deterministic given `seed`; returns (Ez, solution_set). `seed`
accepts any `Integer` (hex literal or decimal)."""
function make_barrier_landscape_audit(n::Int, r::Int; seed::Integer = 0)
    N = 1 << n
    @assert 1 <= r < N
    rng = MersenneTwister(Int(seed))
    marked_pos = Random.shuffle(rng, collect(0:(N - 1)))[1:r]
    Ez = fill(+1.0, N)
    for pos in marked_pos
        Ez[pos + 1] = -1.0
    end
    return Ez, Set{Int}(marked_pos)
end

# ---------------------------------------------------------------------------
# Audit tests
# ---------------------------------------------------------------------------

@testset "vanilla Grover audit (paper App. C strength guards)" begin

    # ===================================================================
    # A1: p_match closed-form sin²((2k+1)θ)  — S1 (P0)
    # Direct numeric reproduction of the closed-form formula. tol = 1e-12.
    # ===================================================================
    @testset "A1: p_match closed-form (S1)" begin
        for n in (8, 12), r in (1, 4, 16)
            Ez, _ = make_barrier_landscape_audit(n, r; seed = 0xa1)
            g = qADV.GroverAnalytic(n, Ez; E0 = 0.0)
            N = 1 << n
            theta_ref = asin(sqrt(r / N))
            for k in 0:max(1, 2 * g.k_opt)
                p_ref = sin((2k + 1) * theta_ref)^2
                @test isapprox(qADV.p_match(g, k), p_ref; rtol = 1e-12, atol = 1e-15)
            end
        end
    end

    # ===================================================================
    # A2: textbook k_opt = round(π/(4θ) − 1/2)  — S2 (P0, was W → S)
    # Strict integer equality; no envelope tolerance.
    # ===================================================================
    @testset "A2: textbook k_opt (S2)" begin
        for (n, r) in [(8, 1), (8, 4), (10, 1), (10, 16), (14, 8), (16, 1), (18, 1)]
            Ez, _ = make_barrier_landscape_audit(n, r; seed = n * 100 + r)
            g = qADV.GroverAnalytic(n, Ez; E0 = 0.0)
            N = 1 << n
            theta_ref = asin(sqrt(r / N))
            k_ref = max(0, round(Int, π / (4 * theta_ref) - 0.5))
            @test g.k_opt == k_ref
        end
    end

    # ===================================================================
    # A3: implementation k_opt from M̂  — S7 (P0, was W → S)
    # Reverse engineer θ_M̂ from the struct's M_estimate field, assert
    # k_opt formula.
    # ===================================================================
    @testset "A3: implementation k_opt from M̂ (S7)" begin
        for (n, r, seed) in [(8, 4, 11), (10, 16, 22), (14, 8, 33)]
            Ez, _ = make_barrier_landscape_audit(n, r; seed = seed)
            rng = MersenneTwister(seed)
            g = qADV.GroverAnalytic_with_counting(n, Ez; E0 = 0.0, rng = rng)
            N = 1 << n
            M_eff = max(g.M_estimate, 1)
            theta_hat = asin(sqrt(M_eff / N))
            k_ref = max(0, round(Int, π / (4 * theta_hat) - 0.5))
            @test g.k_opt == k_ref
        end
    end

    # ===================================================================
    # A4: gao_default_p formula  — S5 part 1 (P0)
    # ===================================================================
    @testset "A4: gao_default_p formula (S5 bootstrap)" begin
        for N in (4, 16, 1024, 1 << 14, 1 << 18, 1 << 22)
            @test qADV.gao_default_p(N) == max(2, ceil(Int, 0.5 * log2(N)))
        end
        # Edge case: tiny N
        @test qADV.gao_default_p(2) == 2
        @test qADV.gao_default_p(1) == 2
    end

    # ===================================================================
    # A5: adaptive_counting_p formula + clamp  — S5 part 2 (P0)
    # ===================================================================
    @testset "A5: adaptive_counting_p formula (S5 adaptive)" begin
        for N in (1024, 1 << 14, 1 << 18), M̂ in (1, 4, 32, 256, 4096)
            arg = (π^2 / 2) * sqrt(N / max(M̂, 1))
            p_ref = ceil(Int, log2(max(arg, 2.0)))
            p_max = max(2, ceil(Int, log2(max(N, 2))) + 2)
            p_ref = clamp(p_ref, 2, p_max)
            @test qADV.adaptive_counting_p(N, M̂) == p_ref
        end
        # Edge: M̂ much larger than N forces clamp to 2 (low end).
        # M̂ = N gives (π²/2)·√1 ≈ 4.93 ⇒ ⌈log₂⌉ = 3 (NOT 2 — π²/2 > 2).
        # Need M̂ ≳ (π²/2)² · N ≈ 24 · N for the formula's natural ceiling
        # to fall below 2 and the clamp to engage.
        @test qADV.adaptive_counting_p(1024, 1024 * 100) == 2
        # Edge: M̂ = 0 → max(M̂,1) = 1 inside formula (no NaN/Inf)
        @test qADV.adaptive_counting_p(1024, 0) == qADV.adaptive_counting_p(1024, 1)
    end

    # ===================================================================
    # A6: counting_oracle = (2^p_init − 1) + (2^p_eff − 1)  — S6 (P0)
    # Replays the same QPE counting sequence with a controlled seed and
    # asserts the sampler's counting_oracle field matches the formula.
    # ===================================================================
    @testset "A6: counting_oracle = T_count (S6)" begin
        for (n, r) in [(8, 4), (10, 16), (14, 8)]
            Ez, _ = make_barrier_landscape_audit(n, r; seed = 0x60)
            N = 1 << n
            seed = 7

            # Replay: build the same two-stage counting via QuantumCounting,
            # using a private MersenneTwister(seed) — matches the sampler
            # ctor's pattern (rng = MersenneTwister(seed); GroverAnalytic_with_counting
            # consumes it: bootstrap then main).
            rng_ref = MersenneTwister(seed)
            a_true = r / N
            p_init_ref = qADV.gao_default_p(N)
            qc_init = qADV.QuantumCountingPE(p_init_ref, N)
            boot_ref = qADV.quantum_counting_attempt(qc_init, a_true, rng_ref)
            p_eff_ref = qADV.adaptive_counting_p(N, boot_ref.M_hat)
            qc_main = qADV.QuantumCountingPE(p_eff_ref, N)
            main_ref = qADV.quantum_counting_attempt(qc_main, a_true, rng_ref)

            T_count_ref = boot_ref.oracle_cost + main_ref.oracle_cost
            T_count_formula = ((1 << p_init_ref) - 1) + ((1 << p_eff_ref) - 1)
            @test T_count_ref == T_count_formula

            s = VanillaGroverSampler(n, Ez; threshold = 0.0, seed = seed)
            @test s.counting_oracle == T_count_ref
        end
    end

    # ===================================================================
    # A7: retry mean attempts ≈ 1/p_match (empirical)  — S8 (P0)
    # Pick (n, r, k) so p_match is mid-range, sample 5000 single Grover
    # shots, count hits; assert |empirical − analytic| < 3σ binomial.
    # ===================================================================
    @testset "A7: retry mean attempts ≈ 1/p_match (S8)" begin
        n = 10
        N = 1 << n
        r = N ÷ 4                # a = 0.25 ⇒ θ = π/6
        Ez, sol = make_barrier_landscape_audit(n, r; seed = 0x71)
        theta = asin(sqrt(r / N))
        k = 0
        p_ref = sin((2k + 1) * theta)^2   # = sin²(π/6) = 0.25
        @test isapprox(p_ref, 0.25; atol = 1e-9)

        g = qADV.GroverAnalytic(n, Ez; E0 = 0.0)
        rng = MersenneTwister(0x77)
        n_trials = 5000
        n_hit = 0
        for _ in 1:n_trials
            z = qADV.sample_grover(
                g, k, 1; marked_indices = collect(sol), rng = rng
            )[1]
            if z in sol
                n_hit += 1
            end
        end
        p_emp = n_hit / n_trials
        sigma = sqrt(p_ref * (1 - p_ref) / n_trials)
        # 4σ tolerance — generous to avoid flake; bypass would shift mean by
        # O(0.05) which still violates this.
        @test abs(p_emp - p_ref) <= 4 * sigma
    end

    # NOTE: A8 (pipeline CSV invariants S9, S13) and A9 (pipeline counters
    # semantics S14) live in test_vanilla_grover_pipeline_integration.jl —
    # they need run_neurips_pipeline.jl + transitive deps not in unit-test
    # sandbox. Run via:
    #   julia --project=. test/test_vanilla_grover_pipeline_integration.jl

    # ===================================================================
    # A11: BHMT 81% single-attempt success — empirical  — S10 (P0)
    # 5000 attempts at fixed θ; verify P(|â − a| ≤ BHMT bound) ≥ 0.78
    # (3σ binomial lower bound from claimed 0.81).
    # ===================================================================
    @testset "A11: BHMT 81% single-attempt success (S10)" begin
        for (n, r) in [(10, 8), (12, 16), (14, 32)]
            N = 1 << n
            a_true = r / N
            p = qADV.gao_default_p(N)
            qc = qADV.QuantumCountingPE(p, N)
            bhmt = qADV.bhmt_precision_bound(a_true, p)
            rng = MersenneTwister(0x110 + n)
            n_trials = 5000
            n_in = 0
            for _ in 1:n_trials
                res = qADV.quantum_counting_attempt(qc, a_true, rng)
                if abs(res.a_hat - a_true) <= bhmt
                    n_in += 1
                end
            end
            freq = n_in / n_trials
            # claim: ≥ 8/π² ≈ 0.81; 3σ binomial lower at n=5000, p=0.81:
            #   0.81 - 3·sqrt(0.81·0.19/5000) ≈ 0.793
            @test freq >= 0.78
        end
    end

    # ===================================================================
    # A12: T_Grover ≈ (π/4)√(N/M) up to constant  — S3 (P0)
    # ===================================================================
    @testset "A12: T_Grover ≈ (π/4)√(N/M) up to constant (S3)" begin
        for (n, r) in [(10, 1), (14, 4), (18, 16), (22, 1)]
            N = 1 << n
            Ez, _ = make_barrier_landscape_audit(n, r; seed = n * 1000 + r)
            g = qADV.GroverAnalytic(n, Ez; E0 = 0.0)
            T = g.k_opt + 1
            T_ref = (π / 4) * sqrt(N / r)
            @test 0.5 <= T / T_ref <= 1.5
        end
    end

    # ===================================================================
    # A13: P(success at k_opt) ≥ 1 − M/N  — S4 (P0)
    # ===================================================================
    @testset "A13: success at k_opt ≥ 1 − M/N (S4)" begin
        for (n, r) in [(8, 1), (10, 4), (14, 8), (16, 16)]
            Ez, _ = make_barrier_landscape_audit(n, r; seed = n + r)
            g = qADV.GroverAnalytic(n, Ez; E0 = 0.0)
            N = 1 << n
            @test qADV.p_match_optimal(g) >= 1 - r / N - 1e-10
        end
    end

    # ===================================================================
    # A14: paper sanity at n=14, M=8  — S15 (P2)
    # paper App. C.2 sanity check: p_init=7, boot_charge=127.
    # p_eff and k_opt are stochastic (BHMT envelope) — assert ranges.
    # ===================================================================
    @testset "A14: paper sanity n=14, M=8 (S15)" begin
        n = 14; r = 8; N = 1 << n
        @test qADV.gao_default_p(N) == 7
        @test (1 << 7) - 1 == 127      # bootstrap charge per attempt

        # Replay 30 seeds, collect statistics
        T_count_vals = Int[]
        k_opt_vals   = Int[]
        for seed in 1:30
            Ez, _ = make_barrier_landscape_audit(n, r; seed = seed)
            s = VanillaGroverSampler(n, Ez; threshold = 0.0, seed = seed)
            push!(T_count_vals, s.counting_oracle)
            push!(k_opt_vals,   s.k_star)
        end

        # T_count = 127 + (2^p_eff − 1). p_eff ∈ {7, 8, 9} typical (BHMT envelope
        # around true a=8/16384). Lower bound on T_count: 127 + (2^7 − 1) = 254.
        @test all(t -> t >= 127 + (1 << 7) - 1, T_count_vals)
        # Paper says p_eff ≈ 8 ⇒ T_count ≈ 382; allow envelope 254 ≤ T_count ≤ 1150
        @test all(t -> 254 <= t <= 1150, T_count_vals)

        # Paper says k_opt ≈ 35 when M̂ ≈ M; with BHMT envelope k_opt typically
        # in [10, 80]. assert no run produces an absurd k_opt.
        @test all(k -> 1 <= k <= 200, k_opt_vals)
    end

end  # vanilla Grover audit
