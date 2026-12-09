# test_grover_evolution.jl
# Tests for GroverEvolution (full state-vector C backend).
#
# Verification strategy:
#   1. Small n: compare C backend output against explicit matrix Grover
#   2. Compare P(match) from C backend against GroverAnalytic (must match to machine epsilon)
#   3. Scaling: verify optimal P(match) > 0.9 for various n
#
# Run:
#   cd qADV && julia --project=. -e 'include("test/quantum/test_grover_evolution.jl")'

using Test
using qADV
using LinearAlgebra
using Random: MersenneTwister

"""Build Grover operator matrix G = D · U_f for verification."""
function build_grover_matrix(N::Int, marked_indices::Vector{Int})
    U_f = Matrix{ComplexF64}(I, N, N)
    for m in marked_indices
        U_f[m+1, m+1] = -1.0
    end
    s = fill(1.0 / sqrt(N), N)
    D = 2.0 * (s * s') - Matrix{Float64}(I, N, N)
    ComplexF64.(D) * U_f
end


@testset "GroverEvolution (C backend)" begin

    #======================================================================#
    # E1: Small n, single marked state — C backend vs matrix Grover
    #======================================================================#
    @testset "E1: C backend vs matrix Grover (n=4, r=1)" begin
        n = 4; N = 2^n
        marked_idx = 5

        Ez = zeros(N)
        Ez[marked_idx + 1] = -1.0
        E0 = -0.5

        ge = GroverEvolution(n, Ez; E0=E0)
        @test ge.count_marked == 1
        @test ge.N == N

        G = build_grover_matrix(N, [marked_idx])

        # Compare state after each iteration
        state_c = grover_search(ge; iterations=0)  # just |s⟩
        state_mat = fill(ComplexF64(1.0 / sqrt(N)), N)

        @test isapprox(state_c, state_mat; atol=1e-14)

        for k in 1:6
            state_c = grover_search(ge; iterations=k)
            state_mat = G^k * fill(ComplexF64(1.0 / sqrt(N)), N)
            @test isapprox(state_c, state_mat; atol=1e-12)
        end
    end

    #======================================================================#
    # E2: Multiple marked states
    #======================================================================#
    @testset "E2: C backend vs matrix Grover (n=4, r=3)" begin
        n = 4; N = 2^n
        marked = [2, 7, 11]

        Ez = zeros(N)
        for m in marked
            Ez[m+1] = -1.0
        end
        E0 = -0.5

        ge = GroverEvolution(n, Ez; E0=E0)
        @test ge.count_marked == 3

        G = build_grover_matrix(N, marked)
        psi0 = fill(ComplexF64(1.0 / sqrt(N)), N)

        for k in 0:4
            state_c = grover_search(ge; iterations=k)
            state_mat = G^k * psi0
            @test isapprox(state_c, state_mat; atol=1e-12)
        end
    end

    #======================================================================#
    # E3: C backend P(match) matches GroverAnalytic exactly
    #======================================================================#
    @testset "E3: C backend P(match) == GroverAnalytic P(match)" begin
        for n in [4, 6, 8]
            N = 2^n
            for r in [1, 3]
                Ez = zeros(N)
                for i in 1:r
                    Ez[i] = -1.0
                end
                E0 = -0.5

                ge = GroverEvolution(n, Ez; E0=E0)
                ga = GroverAnalytic(n, Ez; E0=E0)

                for k in 0:ga.k_opt+2
                    state = grover_search(ge; iterations=k)
                    # P(match) = sum of |amp|^2 for marked states
                    p_sim = sum(abs2(state[i]) for i in 1:r)
                    p_ana = p_match(ga, k)
                    @test isapprox(p_sim, p_ana; atol=1e-10) ||
                          @error "Mismatch" n r k p_sim p_ana
                end
            end
        end
    end

    #======================================================================#
    # E4: Incremental grover_iterate! matches full grover_search
    #======================================================================#
    @testset "E4: Incremental iterate! vs batch search" begin
        n = 5; N = 2^n
        Ez = zeros(N); Ez[1] = -1.0; Ez[8] = -1.0
        E0 = -0.5; k = 4

        ge = GroverEvolution(n, Ez; E0=E0)

        # Batch: all k iterations at once
        state_batch = grover_search(ge; iterations=k)

        # Incremental: one at a time
        state_inc = grover_search(ge; iterations=0)
        for _ in 1:k
            grover_iterate!(state_inc, ge; iterations=1)
        end

        @test isapprox(state_batch, state_inc; atol=1e-14)
    end

    #======================================================================#
    # E5: Scaling — optimal P(match) > 0.9
    #======================================================================#
    @testset "E5: Scaling P(match) for n=6,8,10" begin
        for n in [6, 8, 10]
            N = 2^n
            r = 1
            Ez = zeros(N); Ez[1] = -1.0
            E0 = -0.5

            ga = GroverAnalytic(n, Ez; E0=E0)
            ge = GroverEvolution(n, Ez; E0=E0)

            state = grover_search(ge; iterations=ga.k_opt)
            p_sim = abs2(state[1])

            @test p_sim > 0.9
            @test isapprox(p_sim, p_match_optimal(ga); atol=1e-10)
        end
    end

    #======================================================================#
    # E6: State normalization preserved
    #======================================================================#
    @testset "E6: Normalization preserved after iterations" begin
        n = 8; N = 2^n
        Ez = randn(N)
        E0 = 0.0  # roughly half marked

        ge = GroverEvolution(n, Ez; E0=E0)

        for k in [0, 1, 5, 20]
            state = grover_search(ge; iterations=k)
            norm_sq = sum(abs2, state)
            @test isapprox(norm_sq, 1.0; atol=1e-10)
        end
    end

    #======================================================================#
    # E7: Sampling from final state (reuse ExactTrotter's sample())
    #======================================================================#
    @testset "E7: sample() integration" begin
        n = 6; N = 2^n
        Ez = zeros(N); Ez[10] = -1.0  # single marked state at index 9 (0-indexed)
        E0 = -0.5

        ga = GroverAnalytic(n, Ez; E0=E0)
        ge = GroverEvolution(n, Ez; E0=E0)

        state = grover_search(ge; iterations=ga.k_opt)
        rng = MersenneTwister(42)
        samples = sample(state, 1000; rng=rng)

        # Most samples should be the marked state (index 9, 0-indexed)
        n_correct = count(s -> s == 9, samples)
        @test n_correct / 1000 > 0.85
    end

    #======================================================================#
    # E8: Parallel correctness — num_threads=1 vs num_threads=4 (Cat 12)
    #======================================================================#
    @testset "E8: Parallel correctness (1 vs 4 threads)" begin
        n = 10; N = 2^n
        Ez = randn(MersenneTwister(99), N)
        E0 = 0.0

        ge1 = GroverEvolution(n, Ez; E0=E0, num_threads=1)
        ge4 = GroverEvolution(n, Ez; E0=E0, num_threads=4)

        @test ge1.count_marked == ge4.count_marked

        for k in [1, 5, 10]
            state1 = grover_search(ge1; iterations=k)
            state4 = grover_search(ge4; iterations=k)
            @test isapprox(state1, state4; atol=1e-10)
        end
    end

    #======================================================================#
    # E9: Metamorphic — iterate k then k more = search 2k (Cat 5)
    #======================================================================#
    @testset "E9: Metamorphic iterate(k)+iterate(k) == search(2k)" begin
        n = 6; N = 2^n
        Ez = zeros(N); Ez[3] = -1.0; Ez[20] = -1.0
        E0 = -0.5

        ge = GroverEvolution(n, Ez; E0=E0)

        for k in [2, 5, 8]
            state_2k = grover_search(ge; iterations=2k)
            state_kk = grover_search(ge; iterations=k)
            grover_iterate!(state_kk, ge; iterations=k)
            @test isapprox(state_2k, state_kk; atol=1e-13)
        end
    end

    #======================================================================#
    # E10: Boundary — n=2 minimum, r=N/2, k=0 (Cat 9)
    #======================================================================#
    @testset "E10: Boundary cases" begin
        # n=2 (smallest non-trivial)
        Ez2 = [0.0, 0.0, 0.0, -1.0]
        ge2 = GroverEvolution(2, Ez2; E0=-0.5)
        @test ge2.count_marked == 1
        @test ge2.N == 4
        state = grover_search(ge2; iterations=1)
        @test isapprox(sum(abs2, state), 1.0; atol=1e-14)
        @test abs2(state[4]) > 0.9

        # r = N/2 (half marked)
        n = 6; N = 2^n
        Ez_half = zeros(N)
        for i in 1:N÷2
            Ez_half[i] = -1.0
        end
        ge_half = GroverEvolution(n, Ez_half; E0=-0.5)
        @test ge_half.count_marked == N ÷ 2
        state_half = grover_search(ge_half; iterations=1)
        @test isapprox(sum(abs2, state_half), 1.0; atol=1e-13)

        # k=0: should return uniform |s⟩
        state_0 = grover_search(ge_half; iterations=0)
        expected_amp = 1.0 / sqrt(N)
        @test all(isapprox(real(a), expected_amp; atol=1e-14) for a in state_0)
        @test all(isapprox(imag(a), 0.0; atol=1e-14) for a in state_0)
    end

    #======================================================================#
    # E11: Property — marked states have equal amplitude (Cat 6)
    #======================================================================#
    @testset "E11: Marked states equal amplitude" begin
        n = 6; N = 2^n
        marked = [0, 5, 17, 33]
        Ez = zeros(N)
        for m in marked
            Ez[m+1] = -1.0
        end
        ge = GroverEvolution(n, Ez; E0=-0.5)

        for k in [1, 3, 5]
            state = grover_search(ge; iterations=k)
            marked_probs = [abs2(state[m+1]) for m in marked]
            @test all(isapprox(p, marked_probs[1]; atol=1e-13) for p in marked_probs)

            unmarked_probs = [abs2(state[i]) for i in 1:N if !((i-1) in marked)]
            @test all(isapprox(p, unmarked_probs[1]; atol=1e-13) for p in unmarked_probs)
        end
    end

    #======================================================================#
    # E12: Numerical stability — over-rotation and large k (Cat 10)
    #======================================================================#
    @testset "E12: Numerical stability over-rotation" begin
        n = 8; N = 2^n
        Ez = zeros(N); Ez[1] = -1.0
        E0 = -0.5

        ga = GroverAnalytic(n, Ez; E0=E0)
        ge = GroverEvolution(n, Ez; E0=E0)

        k_over = 3 * ga.k_opt
        state = grover_search(ge; iterations=k_over)
        @test isapprox(sum(abs2, state), 1.0; atol=1e-10)
        p_sim = abs2(state[1])
        p_ana = p_match(ga, k_over)
        @test isapprox(p_sim, p_ana; atol=1e-10)

        state_100 = grover_search(ge; iterations=100)
        @test isapprox(sum(abs2, state_100), 1.0; atol=1e-9)
        @test all(isfinite, state_100)
    end

    #======================================================================#
    # E13: Regression — golden master values (Cat 8)
    #======================================================================#
    @testset "E13: Golden master regression" begin
        n = 6; N = 2^n
        Ez = zeros(N); Ez[1] = -1.0; Ez[2] = -1.0
        E0 = -0.5

        ge = GroverEvolution(n, Ez; E0=E0)
        state = grover_search(ge; iterations=3)

        @test isapprox(imag(state[1]), 0.0; atol=1e-14)
        @test isapprox(imag(state[2]), 0.0; atol=1e-14)
        @test isapprox(imag(state[3]), 0.0; atol=1e-14)

        @test isapprox(real(state[1]), real(state[2]); atol=1e-14)
        @test isapprox(real(state[3]), real(state[4]); atol=1e-14)

        p_marked = abs2(state[1]) + abs2(state[2])
        ga = GroverAnalytic(n, Ez; E0=E0)
        p_analytic = p_match(ga, 3)
        @test isapprox(p_marked, p_analytic; atol=1e-12)
        @test isapprox(p_analytic, sin((2*3+1) * asin(sqrt(2/64)))^2; atol=1e-14)
    end

    #======================================================================#
    # E14: Performance scaling — O(N) per iteration (Cat 11)
    #======================================================================#
    @testset "E14: O(N) scaling sanity check" begin
        times = Float64[]
        ns = [10, 12, 14]
        for n in ns
            N = 2^n
            Ez = zeros(N); Ez[1] = -1.0
            ge = GroverEvolution(n, Ez; E0=-0.5)
            state = grover_search(ge; iterations=1)  # warm up

            t = @elapsed begin
                state = grover_search(ge; iterations=10)
            end
            push!(times, t)
        end

        if length(times) >= 2 && times[1] > 1e-6
            ratio = times[end] / times[1]
            expected_ratio = (2.0^ns[end]) / (2.0^ns[1])
            @test ratio < expected_ratio * 4
        end
    end

end
