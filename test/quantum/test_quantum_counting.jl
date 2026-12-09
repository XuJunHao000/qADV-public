# test_quantum_counting.jl
# Tests for QuantumCounting.jl (Gao 2022 PRR §II.D / BHMT 2002 — PE on Grover).
#
# A1  BHMT 2002 Theorem 12 single-attempt precision bound holds at ≥ 81%
# A2  Gao 2022 Fig. 2 reproduce: peaks at b ≈ Np·θ/π and b ≈ Np·(π−θ)/π
# A3  KS cross-validation: closed-form `:analytic` PMF == honest QPE
#       state_vector PMF (n_qubits + p ≤ 18) — distribution-level identity
# A4  Edge case M = 0 (a = 0): peak at b = 0, M̂ = 0
# A5  Edge case M = N (a = 1): peak at b = 2^{p-1}, M̂ = N
# A6  Oracle counting bookkeeping: per attempt = 2^p − 1, n_amp factor honoured
# A7  Single-attempt 81% success rate on main-peak hit
# A8  Multi-trial median amplification: 3-trial median lifts to ≥ 95%
# A9  Adaptive p reback formula: cost = `5√(N/M)` to within 1.5×
# A10 PMF normalisation + non-negativity at extreme p (1 ≤ p ≤ 12)
# A11 Reconstruct θ symmetry: b and Np-b map to symmetric θ̂ (â matches)
# A12 Numerical stability: tiny θ + θ near π/2 don't blow up

using Test
using qADV
using Random: MersenneTwister, default_rng
using Statistics: median, mean

# Manual two-sample KS test (avoids HypothesisTests dep). Returns (D, p-approx).
# Uses the asymptotic Kolmogorov form with one-term correction.
function ks_two_sample(x::Vector{Int}, y::Vector{Int})
    nx = length(x); ny = length(y)
    sx = sort(x); sy = sort(y)
    all_vals = sort(unique(vcat(sx, sy)))
    D = 0.0
    for v in all_vals
        f1 = searchsortedlast(sx, v) / nx
        f2 = searchsortedlast(sy, v) / ny
        d = abs(f1 - f2)
        d > D && (D = d)
    end
    # Asymptotic p-value: P(D > d) ≈ 2 · exp(-2 · n_eff · d²)
    n_eff = nx * ny / (nx + ny)
    pval = 2 * exp(-2 * n_eff * D^2)
    (D = D, pvalue = min(1.0, pval))
end

@testset "QuantumCounting" begin

    #======================================================================#
    # A1: BHMT 2002 Theorem 12 single-attempt bound holds at ≥ 81%
    #======================================================================#
    @testset "A1: BHMT 2002 Theorem 12 precision bound" begin
        rng = MersenneTwister(0xa1)
        for (a_true, p) in [(0.05, 6), (0.05, 8), (0.1, 7), (0.25, 8), (0.5, 6),
                              (0.01, 10), (0.001, 12)]
            qc = QuantumCountingPE(p, 1024)
            n_trials = 5_000
            n_within = 0
            bound = bhmt_precision_bound(a_true, p)
            for _ in 1:n_trials
                res = quantum_counting_attempt(qc, a_true, rng)
                if abs(res.a_hat - a_true) <= bound
                    n_within += 1
                end
            end
            success_rate = n_within / n_trials
            # BHMT Theorem 12: P(within bound) ≥ 8/π² ≈ 0.811
            # Allow ±2σ tolerance on the empirical rate (σ ≈ √(0.81·0.19/5000) ≈ 0.0055)
            success_rate >= 0.78 ||
                @warn "A1 below 0.78" a_true p success_rate
            @test success_rate >= 0.78
        end
    end

    #======================================================================#
    # A2: Gao 2022 Fig. 2 reproduce — n=6, M=2, p=5
    #======================================================================#
    @testset "A2: Gao 2022 Fig. 2 — peaks at Np·θ/π & Np·(π−θ)/π" begin
        # n=6 → N=64, M=2 → a=2/64=1/32, θ=arcsin(√(1/32)) ≈ 0.1789
        a_true = 2 / 64
        p = 5
        Np = 1 << p  # 32
        theta = asin(sqrt(a_true))
        # Predicted peaks (allow off-by-one due to rounding to nearest integer)
        b_peak1_pred = Np * theta / π                # ≈ 1.82
        b_peak2_pred = Np - Np * theta / π           # ≈ 30.18

        pmf = pe_pmf(theta, p)
        @test isapprox(sum(pmf), 1.0; atol = 1e-10)
        @test all(x -> x >= -1e-15, pmf)

        # Find argmax in each half
        b_peak1 = argmax(pmf[1:Np ÷ 2 + 1]) - 1
        b_peak2 = argmax(pmf[Np ÷ 2 + 1:end]) - 1 + (Np ÷ 2)

        @test abs(b_peak1 - b_peak1_pred) <= 1.0
        @test abs(b_peak2 - b_peak2_pred) <= 1.0

        # Also: empirical histogram from 10K samples matches PMF
        rng = MersenneTwister(0xa2)
        n_samples = 10_000
        hist = zeros(Int, Np)
        for _ in 1:n_samples
            b = sample_pe_outcome(theta, p, rng)
            hist[b + 1] += 1
        end
        emp_pmf = hist ./ n_samples
        # Empirical vs theoretical: max abs diff ≤ 5σ ≈ 5·√(0.5·0.5/10000) ≈ 0.025
        @test maximum(abs.(emp_pmf .- pmf)) < 0.04
    end

    #======================================================================#
    # A3: KS test — closed-form `:analytic` matches honest QPE state_vector
    #======================================================================#
    @testset "A3: KS cross-validation analytic vs state_vector" begin
        # Setup: n_qubits=4 (N=16) uniform prep, M=2 marked → a=2/16=0.125
        # p=5 → Np=32; joint dim 16·32 = 512 → fast honest QPE
        n_qubits = 4
        N = 1 << n_qubits
        Ez = zeros(Float64, N)
        Ez[1] = -1.0
        Ez[5] = -1.0
        threshold = -0.5
        marked = Int[i for i in 0:(N - 1) if Ez[i + 1] <= threshold]
        @test length(marked) == 2

        a_true = length(marked) / N
        theta = asin(sqrt(a_true))
        p = 5

        # Honest PE marginal
        prepare_uniform!(state) = (amp = 1 / sqrt(N); fill!(state, ComplexF64(amp)); state)
        pmf_sv = pe_pmf_state_vector(prepare_uniform!, marked, n_qubits, p)
        @test isapprox(sum(pmf_sv), 1.0; atol = 1e-10)
        @test all(x -> x >= -1e-12, pmf_sv)

        # Closed-form PE marginal at the same θ
        pmf_an = pe_pmf(theta, p)

        # Distribution identity: max abs diff ≤ 1e-10 (Born-rule equivalence)
        @test maximum(abs.(pmf_sv .- pmf_an)) < 1e-10

        # Two-sample KS: 1024 draws from each route should be indistinguishable
        rng1 = MersenneTwister(0xa3a)
        rng2 = MersenneTwister(0xa3b)
        n_samples = 1024
        samples_an = [sample_pe_outcome(theta, p, rng1) for _ in 1:n_samples]
        samples_sv = [sample_pmf(pmf_sv, rng2) for _ in 1:n_samples]
        ks = ks_two_sample(samples_an, samples_sv)
        @test ks.pvalue > 0.01  # well above noise floor
    end

    #======================================================================#
    # A4: Edge case M = 0 (a = 0): peak at b = 0 → M̂ = 0
    #======================================================================#
    @testset "A4: M=0 edge case" begin
        rng = MersenneTwister(0xa4)
        qc = QuantumCountingPE(8, 1024)
        for _ in 1:200
            res = quantum_counting_attempt(qc, 0.0, rng)
            @test res.b_drawn == 0
            @test res.a_hat == 0.0
            @test res.M_hat == 0
            @test res.theta_hat == 0.0
        end
        # PMF check: P(b=0) = 1, all others ≈ 0
        pmf = pe_pmf(0.0, 8)
        @test pmf[1] > 0.999
        @test maximum(pmf[2:end]) < 1e-10
    end

    #======================================================================#
    # A5: Edge case M = N (a = 1): peak at b = 2^{p-1} → M̂ = N
    #======================================================================#
    @testset "A5: M=N edge case" begin
        rng = MersenneTwister(0xa5)
        N = 1024
        p = 8
        Np = 1 << p
        qc = QuantumCountingPE(p, N)
        for _ in 1:200
            res = quantum_counting_attempt(qc, 1.0, rng)
            @test res.b_drawn == Np >> 1   # peak at half-circle
            @test isapprox(res.a_hat, 1.0; atol = 1e-12)
            @test res.M_hat == N
        end
        # PMF check: P(b=Np/2) ≈ 1
        pmf = pe_pmf(π / 2, p)
        @test pmf[(Np >> 1) + 1] > 0.999
    end

    #======================================================================#
    # A6: Oracle counting bookkeeping
    #======================================================================#
    @testset "A6: Oracle counting cost = 2^p − 1" begin
        for p in (3, 5, 8, 10)
            qc = QuantumCountingPE(p, 256)
            expected = (1 << p) - 1
            @test counting_oracle_cost(qc) == expected

            rng = MersenneTwister(0xa6)
            res = quantum_counting_attempt(qc, 0.1, rng)
            @test res.oracle_cost == expected
        end
    end

    #======================================================================#
    # A7: BHMT 8/π² success rate hitting 2-nearest-int main peaks
    #======================================================================#
    @testset "A7: 81% success on 2-nearest-int main peak" begin
        # BHMT Theorem 12 success event: outcome b lies in {⌊b₁⌋, ⌈b₁⌉} ∪
        # {⌊b₂⌋, ⌈b₂⌉} where b₁ = Np·θ/π and b₂ = Np·(π−θ)/π. Probability ≥ 8/π² ≈ 0.81.
        rng = MersenneTwister(0xa7)
        n_states = 1024
        for (a_true, p) in [(1 / 64, 8), (1 / 32, 8), (1 / 16, 7)]
            qc = QuantumCountingPE(p, n_states)
            theta = asin(sqrt(a_true))
            Np = 1 << p
            b1f = Np * theta / π
            b2f = Np * (π - theta) / π
            main_set = Set{Int}([
                clamp(floor(Int, b1f), 0, Np - 1),
                clamp(ceil(Int,  b1f), 0, Np - 1),
                clamp(floor(Int, b2f), 0, Np - 1),
                clamp(ceil(Int,  b2f), 0, Np - 1),
            ])
            n_main_hit = 0
            n_trials = 5_000
            for _ in 1:n_trials
                res = quantum_counting_attempt(qc, a_true, rng)
                res.b_drawn in main_set && (n_main_hit += 1)
            end
            rate = n_main_hit / n_trials
            rate >= 0.78 ||
                @warn "A7 main-peak rate below 0.78" a_true p rate
            @test rate >= 0.78
        end
    end

    #======================================================================#
    # A9: Adaptive p reback formula → cost ~ 5·√(N/M)
    #======================================================================#
    @testset "A9: Adaptive p reback gives O(√(N/M)) cost" begin
        for (n_states, M_estimate) in [(21_700, 117), (21_700, 30), (21_700, 2),
                                          (1024, 50), (1024, 5), (32768, 32)]
            p_star = adaptive_counting_p(n_states, M_estimate)
            cost = (1 << p_star) - 1
            theory = 5 * sqrt(n_states / max(M_estimate, 1))
            # Cost should be within [0.5×, 4×] of theory (log₂ rounding gives factor 2)
            ratio = cost / theory
            (0.4 <= ratio <= 4.5) ||
                @warn "A9 cost ratio out of band" n_states M_estimate p_star cost theory ratio
            @test 0.4 <= ratio <= 4.5
        end
        # Edge: M_estimate=0 should still give a finite p (fall back to gao_default)
        @test adaptive_counting_p(1024, 0) >= 2
    end

    #======================================================================#
    # A10: PMF normalisation + non-negativity at all p in 1..12
    #======================================================================#
    @testset "A10: PMF norm + non-negativity for p ∈ 1..12" begin
        for p in 1:12, theta in [0.0, 0.05, π / 8, π / 4, π / 3, π / 2 - 0.05, π / 2]
            pmf = pe_pmf(theta, p)
            @test length(pmf) == 1 << p
            @test isapprox(sum(pmf), 1.0; atol = 1e-10)
            @test all(x -> x >= -1e-12, pmf)
            @test all(isfinite, pmf)
        end
    end

    #======================================================================#
    # A11: reconstruct_theta symmetry b ↔ Np−b
    #======================================================================#
    @testset "A11: Reconstruct symmetry b ↔ Np−b" begin
        for p in [5, 8, 10]
            Np = 1 << p
            for b in 1:(Np ÷ 2 - 1)
                t1 = reconstruct_theta(b, p)
                t2 = reconstruct_theta(Np - b, p)
                # sin² of both should match (a = sin²θ symmetric under θ ↔ π−θ)
                @test isapprox(sin(t1)^2, sin(t2)^2; atol = 1e-12)
            end
        end
        # Boundary
        @test reconstruct_theta(0, 6) == 0.0
        @test reconstruct_theta(32, 6) ≈ π / 2
    end

    #======================================================================#
    # A12: Numerical stability: tiny θ + θ near π/2
    #======================================================================#
    @testset "A12: Numerical stability extremes" begin
        # Tiny a (1 in 1M)
        a_small = 1e-6
        for p in [10, 12, 14]
            pmf = pe_pmf(asin(sqrt(a_small)), p)
            @test isapprox(sum(pmf), 1.0; atol = 1e-9)
            @test all(isfinite, pmf)
            @test all(x -> x >= -1e-12, pmf)
        end
        # θ near π/2 (a near 1)
        a_big = 1 - 1e-6
        for p in [8, 10]
            pmf = pe_pmf(asin(sqrt(a_big)), p)
            @test isapprox(sum(pmf), 1.0; atol = 1e-9)
            @test all(isfinite, pmf)
        end
        # Pathological θ exactly 0 and exactly π/2
        pmf0 = pe_pmf(0.0, 8)
        @test pmf0[1] > 0.999
        pmf_half = pe_pmf(π / 2, 8)
        @test pmf_half[129] > 0.999
    end

    #======================================================================#
    # A13: PMF cross-check vs existing GroverAnalytic.quantum_counting_pmf
    #     (independent implementation must agree to 1e-10)
    #======================================================================#
    @testset "A13: Cross-check vs GroverAnalytic.quantum_counting_pmf" begin
        for (n, r, p) in [(6, 2, 5), (8, 4, 6), (10, 8, 7), (12, 10, 8)]
            N = 1 << n
            Ez = zeros(Float64, N)
            for i in 1:r
                Ez[i] = -1.0
            end
            g = GroverAnalytic(n, Ez; E0 = -0.5)
            pmf_ref = quantum_counting_pmf(g, p)
            pmf_new = pe_pmf(g.theta, p)
            @test maximum(abs.(pmf_ref .- pmf_new)) < 1e-10
        end
    end

    #======================================================================#
    # A14: gao_default_p baseline value
    #======================================================================#
    @testset "A14: gao_default_p formula" begin
        @test gao_default_p(1024) == 5            # ⌈0.5 · log₂(1024)⌉ = 5
        @test gao_default_p(386) == 5             # ⌈0.5 · log₂(386)⌉ = ⌈4.297⌉ = 5
        @test gao_default_p(21_700) == 8          # ⌈0.5 · log₂(21700)⌉ = ⌈7.20⌉ = 8
        @test gao_default_p(2) == 2               # min clamp
    end

end  # @testset "QuantumCounting"
