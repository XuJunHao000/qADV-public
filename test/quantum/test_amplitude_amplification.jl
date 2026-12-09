# test_amplitude_amplification.jl
# Strict tests for AmplitudeAmplification (Brassard et al. 2002).
#
# Verification layers:
#   A. prepare callbacks: prepare_uniform!, prepare_hamming_ball!
#   B. Overlap computation: aa.overlap_a must match |⟨χ|ψ⟩|² from user prep
#   C. Analytic formulas: aa_success_probability vs matrix-Q^k formula
#   D. State-vector Q iteration: vs matrix exponentiation for n ≤ 4
#   E. Uniform prep ≡ GroverAnalytic (cross-validation)
#   F. Reproducibility + argument validation
#
# Run (CPU only):
#   cd qADV && julia --project=. -e 'include("test/quantum/test_amplitude_amplification.jl")'

using Test
using qADV
using LinearAlgebra
using Random: MersenneTwister
using Statistics: median, quantile

"""
    build_Q_matrix(n, marked_indices, psi) -> Matrix{ComplexF64}

Construct Q = (2|ψ⟩⟨ψ| - I) · S_χ as explicit N×N matrix for reference testing.
"""
function build_Q_matrix(n::Int, marked_indices::Vector{Int}, psi::Vector{ComplexF64})
    N = 1 << n
    # Oracle S_χ: diagonal with -1 on marked, +1 on unmarked
    Schi = Diagonal(ComplexF64[i - 1 in marked_indices ? -1.0 : 1.0 for i in 1:N])
    # Reflection about |ψ⟩: 2|ψ⟩⟨ψ| - I
    R = 2 * (psi * psi') - Matrix{ComplexF64}(I, N, N)
    R * Schi
end

@testset "AmplitudeAmplification (Brassard 2002)" begin

#==============================================================================#
# A. prepare callbacks
#==============================================================================#
@testset "A: prepare_uniform!" begin
    for n in [3, 5, 8, 10]
        N = 1 << n
        s = zeros(ComplexF64, N)
        prepare_uniform!(s)
        @test isapprox(sum(abs2, s), 1.0; atol=1e-12)
        @test all(abs2(x) ≈ 1 / N for x in s)
    end
end

@testset "A: prepare_hamming_ball!" begin
    # n=4, z0=0, d=1 → ball = {0000, 0001, 0010, 0100, 1000} → 5 states
    n = 4; N = 16
    s = zeros(ComplexF64, N)
    prepare_hamming_ball!(s, 0, 1, n)
    @test isapprox(sum(abs2, s), 1.0; atol=1e-12)
    # Each of the 5 ball-states has amplitude 1/√5
    nonzero = findall(abs.(s) .> 1e-12)
    @test length(nonzero) == 5  # 1 + C(4,1) = 5
    for i in nonzero
        @test isapprox(abs(s[i]), 1 / sqrt(5); atol=1e-12)
    end
    # Hamming distance of nonzero states from z0=0 ≤ 1
    for i in nonzero
        @test count_ones(i - 1) <= 1  # i is 1-indexed, state = i-1
    end

    # d=0 → only z0 itself
    fill!(s, 0)
    prepare_hamming_ball!(s, 5, 0, n)
    @test s[6] ≈ ComplexF64(1.0)  # z=5 → index 6
    @test sum(abs2, s) ≈ 1.0

    # d = n → all states (uniform)
    fill!(s, 0)
    prepare_hamming_ball!(s, 0, n, n)
    @test all(abs(x) ≈ 1 / sqrt(N) for x in s)

    # Argument validation
    @test_throws DimensionMismatch prepare_hamming_ball!(zeros(ComplexF64, 17), 0, 1, n)
    @test_throws ArgumentError prepare_hamming_ball!(zeros(ComplexF64, N), -1, 1, n)
    @test_throws ArgumentError prepare_hamming_ball!(zeros(ComplexF64, N), 0, n + 1, n)
end

#==============================================================================#
# B. Overlap computation
#==============================================================================#
@testset "B: overlap_a matches |⟨χ|ψ⟩|²" begin
    n = 6; N = 1 << n

    # Random energy landscape, arbitrary threshold
    for trial in 1:5
        rng = MersenneTwister(trial)
        Ez = randn(rng, N)
        thr = median(Ez)  # half marked
        aa_u = AmplitudeAmplification(n, Ez, thr; mode=:state_vector)
        r = aa_u.r

        # overlap with uniform prep: r/N
        @test isapprox(aa_u.overlap_a, r / N; atol=1e-12)
        @test isapprox(aa_u.theta_a, asin(sqrt(r / N)); atol=1e-12)
    end

    # Hamming ball prep: overlap = (marked ∩ ball) / |ball|
    n = 5; N = 1 << n
    z0 = 7; d = 2
    # marked: everything with 3 leading zeros (states 0..3) — happens to include z0=7? no, 7=0b00111
    Ez = fill(1.0, N)
    Ez[1:4] .= -1.0  # states 0,1,2,3 marked
    aa_hb = AmplitudeAmplification(n, Ez, 0.0;
        prepare! = prepare_hamming_ball!, prepare_args = (z0, d, n),
        mode=:state_vector)

    # Compute |B_d(z0=7)| and intersection with {0,1,2,3}
    ball = Int[i for i in 0:N-1 if count_ones(xor(i, z0)) <= d]
    marked_set = Set([0, 1, 2, 3])
    intersection = count(i -> i in marked_set, ball)
    expected_a = intersection / length(ball)
    @test isapprox(aa_hb.overlap_a, expected_a; atol=1e-12)
end

#==============================================================================#
# C. Analytic formulas
#==============================================================================#
@testset "C: aa_success_probability = sin²((2k+1)·arcsin√a)" begin
    for a in [0.0, 0.01, 0.1, 0.5, 0.9, 1.0]
        θ = asin(sqrt(a))
        for k in 0:5
            expected = sin((2k + 1) * θ)^2
            @test isapprox(aa_success_probability(a, k), expected; atol=1e-15)
        end
    end

    # Boundary: k=0 → P = a
    for a in [0.01, 0.1, 0.3]
        @test isapprox(aa_success_probability(a, 0), a; atol=1e-14)
    end

    # Input validation
    @test_throws ArgumentError aa_success_probability(0.5, -1)
    @test_throws ArgumentError aa_success_probability(-0.1, 0)
    @test_throws ArgumentError aa_success_probability(1.5, 0)
end

@testset "C: aa_optimal_iterations matches Brassard 2002" begin
    # k* = round(π/(4·arcsin√a) - 1/2)
    for a in [0.01, 0.05, 0.1, 0.25, 0.5]
        θ = asin(sqrt(a))
        expected = max(0, round(Int, pi / (4 * θ) - 0.5))
        @test aa_optimal_iterations(a) == expected
    end

    # At optimal k, P ≥ 0.9 for small a
    for a in [0.01, 0.05, 0.1]
        k_opt = aa_optimal_iterations(a)
        P_opt = aa_success_probability(a, k_opt)
        @test P_opt >= 0.9
    end
end

#==============================================================================#
# D. State-vector Q iteration vs matrix exponentiation
#==============================================================================#
@testset "D: aa_iterate! matches explicit Q matrix (uniform prep)" begin
    n = 4; N = 1 << n
    marked = [3, 7]
    Ez = zeros(N); for m in marked; Ez[m + 1] = -1.0; end

    aa = AmplitudeAmplification(n, Ez, -0.5; mode=:state_vector, backend=:cpu)
    Q = build_Q_matrix(n, aa.marked_indices, aa.psi)

    state_jl = aa_search(aa; iterations=0)  # = |ψ⟩
    state_ref = copy(aa.psi)
    @test isapprox(state_jl, state_ref; atol=1e-12)

    for k in 1:5
        state_jl = aa_search(aa; iterations=k)
        state_ref = (Q^k) * aa.psi
        @test isapprox(state_jl, state_ref; atol=1e-10)
    end
end

@testset "D: aa_iterate! matches explicit Q matrix (Hamming ball prep)" begin
    n = 4; N = 1 << n
    z0 = 5; d = 2
    marked = [0, 3, 10]
    Ez = zeros(N); for m in marked; Ez[m + 1] = -1.0; end

    aa = AmplitudeAmplification(n, Ez, -0.5;
        prepare! = prepare_hamming_ball!, prepare_args = (z0, d, n),
        mode=:state_vector, backend=:cpu)
    Q = build_Q_matrix(n, aa.marked_indices, aa.psi)

    for k in 0:4
        state_jl = aa_search(aa; iterations=k)
        state_ref = (Q^k) * aa.psi
        @test isapprox(state_jl, state_ref; atol=1e-10)
    end
end

@testset "D: total success probability matches analytic" begin
    # Even with Hamming ball prep, ⟨χ|Q^k|ψ⟩² should equal sin²((2k+1)θ_a)
    # provided |ψ⟩ has equal amplitude on each marked state (symmetric prep).
    # We test it numerically for a Hamming-symmetric setup.
    n = 5; N = 1 << n
    z0 = 0; d = 2
    # Marks: all states at exactly Hamming distance 1 from z0
    marked = Int[i for i in 0:N-1 if count_ones(xor(i, z0)) == 1]
    Ez = fill(1.0, N); for m in marked; Ez[m + 1] = -1.0; end

    aa = AmplitudeAmplification(n, Ez, 0.0;
        prepare! = prepare_hamming_ball!, prepare_args = (z0, d, n),
        mode=:state_vector, backend=:cpu)

    for k in 0:aa.k_opt + 1
        state = aa_search(aa; iterations=k)
        p_state = sum(abs2(state[m + 1]) for m in aa.marked_indices)
        p_analytic = aa_success_probability(aa, k)
        @test isapprox(p_state, p_analytic; atol=1e-10)
    end
end

#==============================================================================#
# E. Uniform prep ≡ GroverAnalytic (cross-validation)
#==============================================================================#
@testset "E: uniform prep AA matches GroverAnalytic exactly" begin
    for n in [6, 8, 10]
        N = 1 << n
        rng = MersenneTwister(n)
        Ez = randn(rng, N)
        thr = quantile(sort(Ez), 0.1)  # 10% marked

        aa = AmplitudeAmplification(n, Ez, thr; mode=:analytic)
        ga = GroverAnalytic(n, Ez; E0=thr)

        @test aa.r == ga.r
        @test isapprox(aa.theta_a, ga.theta; atol=1e-12)
        @test aa.k_opt == ga.k_opt

        for k in 0:ga.k_opt + 2
            @test isapprox(aa_success_probability(aa, k), p_match(ga, k); atol=1e-12)
        end
    end
end

@testset "E: sampling stats match analytic" begin
    n = 7; N = 1 << n; r = 4
    marked = collect(0:r-1)
    Ez = zeros(N); for m in marked; Ez[m + 1] = -1.0; end

    aa = AmplitudeAmplification(n, Ez, -0.5; mode=:analytic, rng=MersenneTwister(42))
    k = aa.k_opt
    samples = aa_sample(aa, k, 20000)

    p_exp = aa_success_probability(aa, k)
    p_obs = count(s -> s in marked, samples) / 20000
    @test isapprox(p_obs, p_exp; atol=0.02)
end

@testset "E: non-uniform prep — analytic sampler weighted by |ψ_i|² (P0 audit fix)" begin
    # Hamming ball prep at z0=0, d=2 on n=5:
    #   |ψ⟩ is uniform superposition over ball B_2(0) (16 states).
    # Marked states = {0, 3, 17}: z=0 is in ball, z=3 is in ball (dist 2), z=17 is NOT in ball (dist 2, but 17=0b10001 has 2 ones, wait).
    # Actually z=17 in 5 bits is 10001, dist(17,0)=2, so IT IS in ball. Pick z=31 (dist=5, outside).
    # Now marked ∩ ball = {0, 3}; marked ∩ complement(ball) = {31}.
    # |ψ_i|² = 1/16 for i ∈ ball, 0 otherwise. So:
    #   Within marked subspace, conditional prob is:
    #     P(0|marked) = P(3|marked) = (1/16) / (2/16) = 0.5, P(31|marked) = 0.
    # If old buggy uniform-over-marked sampler were used, P(31|marked) would be 1/3.
    # This test distinguishes the two.
    n = 5; N = 1 << n
    z0 = 0; d = 2
    marked = [0, 3, 31]
    Ez = fill(1.0, N); for m in marked; Ez[m + 1] = -1.0; end

    aa = AmplitudeAmplification(n, Ez, 0.0;
        prepare! = prepare_hamming_ball!, prepare_args = (z0, d, n),
        mode=:analytic, rng=MersenneTwister(42))
    k = aa.k_opt

    samples = aa_sample(aa, k, 40000)

    # Expect: conditional on marked, samples from {0, 3} only, 50/50.
    n31_in_marked = count(s -> s == 31, samples)
    @test n31_in_marked == 0  # would be ~1/3 of marked samples under old bug

    n0 = count(s -> s == 0, samples)
    n3 = count(s -> s == 3, samples)
    # Check roughly balanced within marked
    n_marked_total = n0 + n3 + n31_in_marked
    if n_marked_total > 100
        @test abs(n0 - n3) / n_marked_total <= 0.05
    end
end

#==============================================================================#
# F. Reproducibility + edge cases
#==============================================================================#
@testset "F: reproducibility — same seed → same samples" begin
    n = 6; N = 1 << n
    Ez = vcat(fill(-1.0, 4), fill(1.0, N - 4))
    aa1 = AmplitudeAmplification(n, Ez, 0.0; mode=:analytic, rng=MersenneTwister(7))
    aa2 = AmplitudeAmplification(n, Ez, 0.0; mode=:analytic, rng=MersenneTwister(7))
    s1 = aa_sample(aa1, 3, 100)
    s2 = aa_sample(aa2, 3, 100)
    @test s1 == s2
end

@testset "F: prepare! normalization check surfaces user bug" begin
    n = 4; N = 1 << n
    Ez = fill(-1.0, N)
    # Buggy prepare: doesn't normalize
    buggy!(state) = (fill!(state, one(eltype(state))); state)  # norm² = N ≠ 1
    @test_throws ErrorException AmplitudeAmplification(n, Ez, 0.0; prepare! = buggy!)
end

@testset "F: argument validation" begin
    @test_throws DimensionMismatch AmplitudeAmplification(3, randn(10), 0.0)
    @test_throws ArgumentError AmplitudeAmplification(3, randn(8), 0.0; mode=:bogus)
    @test_throws ArgumentError AmplitudeAmplification(3, randn(8), 0.0; backend=:bogus)
end

@testset "F: degenerate r=0 / r=N" begin
    n = 4; N = 1 << n
    # r=0
    Ez_empty = fill(1.0, N)
    aa0 = AmplitudeAmplification(n, Ez_empty, 0.0; mode=:analytic, rng=MersenneTwister(1))
    @test aa0.r == 0
    @test aa0.overlap_a == 0.0
    @test aa_success_probability(aa0, 5) == 0.0
    s = aa_sample(aa0, 3, 100)
    @test all(!(x in aa0.marked_indices) for x in s)  # no "marked" found

    # r=N
    Ez_all = fill(-1.0, N)
    aaN = AmplitudeAmplification(n, Ez_all, 0.0; mode=:analytic, rng=MersenneTwister(1))
    @test aaN.r == N
    @test isapprox(aaN.overlap_a, 1.0; atol=1e-12)
end

end  # @testset

println("\nAll AmplitudeAmplification CPU tests passed!")
