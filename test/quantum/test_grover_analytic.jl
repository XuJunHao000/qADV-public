# test_grover_analytic.jl
# Tests for GroverAnalytic (exact analytic Grover formulas).
#
# Verification strategy:
#   1. Compare analytic P(match) against brute-force matrix exponentiation for small n
#   2. Verify quantum counting PMF normalization and peak positions
#   3. Verify r estimation from counting register outcomes
#
# Run:
#   cd qADV && julia --project=. -e 'include("test/quantum/test_grover_analytic.jl")'

using Test
using qADV
using LinearAlgebra
using Random: MersenneTwister

"""
Build the Grover operator matrix G = D · U_f for small n.
D = 2|s⟩⟨s| - I (diffusion), U_f = I - 2·P_marked (oracle).
Returns the N×N unitary matrix.
"""
function build_grover_matrix(N::Int, marked_indices::Vector{Int})
    # Oracle: flip phase of marked states
    U_f = Matrix{ComplexF64}(I, N, N)
    for m in marked_indices
        U_f[m+1, m+1] = -1.0  # 0-indexed → 1-indexed
    end

    # Diffusion: D = 2|s⟩⟨s| - I, where |s⟩ = (1/√N) * ones
    s = fill(1.0 / sqrt(N), N)
    D = 2.0 * (s * s') - Matrix{Float64}(I, N, N)

    ComplexF64.(D) * U_f
end


@testset "GroverAnalytic" begin

    #======================================================================#
    # A1: Single marked state, compare with exact matrix Grover
    #======================================================================#
    @testset "A1: Single marked state vs matrix Grover (n=4)" begin
        n = 4; N = 2^n
        marked_idx = 7  # arbitrary choice

        # Build energy: marked state gets E = -1 (below threshold), others get 0
        Ez = zeros(N)
        Ez[marked_idx + 1] = -1.0
        E0 = -0.5  # threshold: only state 7 is marked

        g = GroverAnalytic(n, Ez; E0=E0)
        @test g.r == 1
        @test g.N == N

        # Build exact Grover matrix
        G = build_grover_matrix(N, [marked_idx])

        # Initial state: uniform superposition
        psi = fill(ComplexF64(1.0 / sqrt(N)), N)

        # Compare for k = 0, 1, ..., k_opt + 2
        for k in 0:g.k_opt+2
            p_analytic = p_match(g, k)
            p_matrix = abs2(psi[marked_idx + 1])

            @test isapprox(p_analytic, p_matrix; atol=1e-12) ||
                  @error "Mismatch at k=$k" p_analytic p_matrix

            # Apply one more Grover step for next iteration
            psi = G * psi
        end
    end

    #======================================================================#
    # A2: Multiple marked states (r=2,4)
    #======================================================================#
    @testset "A2: Multiple marked states vs matrix Grover (n=4)" begin
        n = 4; N = 2^n

        for r in [2, 4]
            marked = collect(0:r-1)  # first r states

            Ez = zeros(N)
            for m in marked
                Ez[m+1] = -1.0
            end
            E0 = -0.5

            g = GroverAnalytic(n, Ez; E0=E0)
            @test g.r == r

            G = build_grover_matrix(N, marked)
            psi = fill(ComplexF64(1.0 / sqrt(N)), N)

            for k in 0:g.k_opt+2
                # Total probability on marked states
                p_analytic = p_match(g, k)
                p_matrix = sum(abs2(psi[m+1]) for m in marked)
                @test isapprox(p_analytic, p_matrix; atol=1e-12)

                # All marked states should have equal amplitude
                amps = [psi[m+1] for m in marked]
                @test all(isapprox(abs2(a), abs2(amps[1]); atol=1e-14) for a in amps)

                psi = G * psi
            end
        end
    end

    #======================================================================#
    # A3: Optimal k gives high P(match)
    #======================================================================#
    @testset "A3: Optimal P(match) for various n and r" begin
        for n in [6, 8, 10]
            N = 2^n
            for r in [1, 2, 4]
                Ez = zeros(N)
                for i in 1:r
                    Ez[i] = -1.0
                end
                g = GroverAnalytic(n, Ez; E0=-0.5)
                p_opt = p_match_optimal(g)
                # For r ≪ N, optimal P(match) should be close to 1
                @test p_opt > 0.9 || @warn "Low P(match)" n r p_opt g.k_opt
            end
        end
    end

    #======================================================================#
    # A4: k_opt formula matches PRR Eq. (21)
    #======================================================================#
    @testset "A4: k_opt = round(π/(4θ) - 1/2)" begin
        for (N, r) in [(1024, 1), (1024, 4), (4096, 10)]
            n = round(Int, log2(N))
            Ez = zeros(N)
            for i in 1:r
                Ez[i] = -1.0
            end
            g = GroverAnalytic(n, Ez; E0=-0.5)

            theta = asin(sqrt(r / N))
            k_expected = round(Int, π / (4 * theta) - 0.5)
            @test g.k_opt == k_expected
            @test g.theta ≈ theta
        end
    end

    #======================================================================#
    # A5: Quantum counting PMF normalization
    #======================================================================#
    @testset "A5: Quantum counting PMF sums to 1" begin
        n = 8; N = 2^n; r = 3
        Ez = zeros(N)
        for i in 1:r
            Ez[i] = -1.0
        end
        g = GroverAnalytic(n, Ez; E0=-0.5)

        for p in [5, 7, 9]
            pmf = quantum_counting_pmf(g, p)
            @test length(pmf) == 2^p
            @test isapprox(sum(pmf), 1.0; atol=1e-10)
            @test all(x -> x >= -1e-15, pmf)  # no negative probabilities
        end
    end

    #======================================================================#
    # A6: Quantum counting peaks near correct θ
    #======================================================================#
    @testset "A6: Quantum counting peak position" begin
        n = 10; N = 2^n; r = 5
        Ez = zeros(N)
        for i in 1:r
            Ez[i] = -1.0
        end
        g = GroverAnalytic(n, Ez; E0=-0.5)

        p = 10  # high resolution counting register
        pmf = quantum_counting_pmf(g, p)

        # Most probable b should give θ* ≈ θ
        b_peak = argmax(pmf) - 1  # 0-indexed
        r_est = estimate_r_from_b(b_peak, p, N)

        # With p=10 bits of precision, estimate should be close
        @test abs(r_est - r) <= 2
    end

    #======================================================================#
    # A7: estimate_r_from_b roundtrip
    #======================================================================#
    @testset "A7: r estimation roundtrip" begin
        N = 1024
        for r_true in [1, 5, 10, 50]
            theta = asin(sqrt(r_true / N))
            # The ideal b values are at 2^p * θ/π and 2^p * (π-θ)/π
            p = 10
            b_ideal = round(Int, (1 << p) * theta / π)
            r_est = estimate_r_from_b(b_ideal, p, N)
            @test abs(r_est - r_true) <= 2
        end
    end

    #======================================================================#
    # A8: Analytic sampling statistics
    #======================================================================#
    @testset "A8: sample_grover statistics" begin
        n = 6; N = 2^n; r = 2
        marked = [3, 17]
        Ez = zeros(N)
        for m in marked
            Ez[m+1] = -1.0
        end
        g = GroverAnalytic(n, Ez; E0=-0.5)
        k = g.k_opt

        rng = MersenneTwister(42)
        samples = sample_grover(g, k, 10_000; marked_indices=marked, rng=rng)

        # Fraction of marked samples should be close to p_match
        n_marked = count(s -> s in marked, samples)
        p_expected = p_match(g, k)
        p_observed = n_marked / 10_000
        @test isapprox(p_observed, p_expected; atol=0.03)
    end

    #======================================================================#
    # A9: Metamorphic — P(k=0) = r/N for all r (Cat 5)
    #======================================================================#
    @testset "A9: Metamorphic P(k=0) = r/N" begin
        n = 8; N = 2^n
        for r in [1, 2, 7, 16, 64, 128]
            Ez = zeros(N)
            for i in 1:r
                Ez[i] = -1.0
            end
            g = GroverAnalytic(n, Ez; E0=-0.5)
            @test isapprox(p_match(g, 0), r / N; atol=1e-15)
        end
    end

    #======================================================================#
    # A10: Metamorphic — Grover periodicity (Cat 5)
    #======================================================================#
    @testset "A10: Grover periodicity" begin
        # Grover operator is a rotation by 2θ, period T = π/θ (full rotation)
        # After T iterations, state returns near |s⟩, so P(match) ≈ r/N
        n = 6; N = 2^n; r = 1
        Ez = zeros(N); Ez[1] = -1.0
        g = GroverAnalytic(n, Ez; E0=-0.5)

        # Period T = round(π/θ) (full 2π rotation in 2θ steps)
        T = round(Int, π / g.theta)
        # After T iterations, should return near initial P(match) = r/N
        @test isapprox(p_match(g, T), r / N; atol=0.05)
        # After T/2, should return near P(match) ≈ r/N too (opposite side of circle)
        T_half = round(Int, T / 2)
        # The key point: p_match is periodic with period ≈ T
        @test isapprox(p_match(g, 0), p_match(g, T); atol=0.05)
    end

    #======================================================================#
    # A11: Property — p_match always in [0,1] for random inputs (Cat 6)
    #======================================================================#
    @testset "A11: p_match ∈ [0,1] for random inputs" begin
        rng = MersenneTwister(123)
        for _ in 1:20
            n = rand(rng, 3:8)
            N = 2^n
            Ez = randn(rng, N)
            E0 = randn(rng)
            r = count(e -> e <= E0, Ez)
            (r == 0 || r == N) && continue

            g = GroverAnalytic(n, Ez; E0=E0)
            for k in 0:g.k_opt+5
                p = p_match(g, k)
                @test 0.0 <= p <= 1.0 + 1e-15
            end
        end
    end

    #======================================================================#
    # A12: Numerical stability — small θ and large θ (Cat 10)
    #======================================================================#
    @testset "A12: Numerical stability at extremes" begin
        # Small θ: r=1, N=2^14 → θ ≈ 0.0078
        n = 14; N = 2^n; r = 1
        Ez = zeros(N); Ez[1] = -1.0
        g = GroverAnalytic(n, Ez; E0=-0.5)
        @test g.theta > 0
        @test g.theta < 0.01
        @test p_match_optimal(g) > 0.9
        @test isfinite(p_match(g, g.k_opt))

        # Large θ: r = N-1, N=16 → θ ≈ π/2 - arcsin(1/√N)
        n2 = 4; N2 = 2^n2; r2 = N2 - 1
        Ez2 = fill(-1.0, N2); Ez2[1] = 1.0  # only state 0 is unmarked
        g2 = GroverAnalytic(n2, Ez2; E0=0.0)
        @test g2.r == r2
        @test g2.theta > 1.0  # large θ
        # k_opt should be 0 (already nearly all marked)
        @test g2.k_opt <= 1
        @test isfinite(p_match(g2, 0))

        # Over-rotation: k = 3*k_opt
        n3 = 8; N3 = 2^n3
        Ez3 = zeros(N3); Ez3[1] = -1.0
        g3 = GroverAnalytic(n3, Ez3; E0=-0.5)
        p_over = p_match(g3, 3 * g3.k_opt)
        @test 0.0 <= p_over <= 1.0 + 1e-15
        @test isfinite(p_over)
    end

    #======================================================================#
    # A13: Quantum counting PMF — numerical stability at constructive interference (Cat 10)
    #======================================================================#
    @testset "A13: Quantum counting PMF stability at peaks" begin
        n = 8; N = 2^n; r = 1
        Ez = zeros(N); Ez[1] = -1.0
        g = GroverAnalytic(n, Ez; E0=-0.5)

        for p in [6, 8, 10]
            pmf = quantum_counting_pmf(g, p)
            @test all(isfinite, pmf)
            @test all(x -> x >= -1e-15, pmf)
            @test isapprox(sum(pmf), 1.0; atol=1e-8)
        end
    end

    #======================================================================#
    # A14: Edge cases (expanded) (Cat 9)
    #======================================================================#
    @testset "A14: Edge cases expanded" begin
        # Original edge cases
        n = 4; N = 2^n
        Ez_all = fill(-1.0, N)
        @test_throws ErrorException GroverAnalytic(n, Ez_all; E0=0.0)
        Ez_none = fill(1.0, N)
        @test_throws ErrorException GroverAnalytic(n, Ez_none; E0=-1.0)
        Ez = zeros(N); Ez[1] = -1.0
        g = GroverAnalytic(n, Ez; E0=-0.5)
        @test isapprox(p_match(g, 0), 1.0 / N; atol=1e-15)

        # n=2 (minimum non-trivial)
        n2 = 2; N2 = 4
        Ez2 = [0.0, 0.0, 0.0, -1.0]
        g2 = GroverAnalytic(n2, Ez2; E0=-0.5)
        @test g2.r == 1
        @test g2.N == 4
        @test g2.k_opt == 1  # π/4 * √4 - 1/2 = π/2 - 0.5 ≈ 1.07 → round to 1
        @test p_match(g2, 1) > 0.9

        # r = N/2 (half marked)
        n3 = 6; N3 = 2^n3
        Ez3 = zeros(N3)
        for i in 1:N3÷2
            Ez3[i] = -1.0
        end
        g3 = GroverAnalytic(n3, Ez3; E0=-0.5)
        @test g3.r == N3 ÷ 2
        @test g3.theta ≈ asin(sqrt(0.5))  # π/4
        @test g3.k_opt <= 1  # half marked → almost no amplification needed

        # r = N-1 (all but one marked)
        n4 = 4; N4 = 2^n4
        Ez4 = fill(-1.0, N4); Ez4[1] = 1.0
        g4 = GroverAnalytic(n4, Ez4; E0=0.0)
        @test g4.r == N4 - 1

        # negative k should throw
        @test_throws ArgumentError p_match(g, -1)
    end

end
