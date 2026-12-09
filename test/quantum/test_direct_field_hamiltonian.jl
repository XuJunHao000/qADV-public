# test_direct_field_hamiltonian.jl
# Tests for the direct-field Hamiltonian mode (B_perp/c parameters) and the
# (a_z, a_x) C backend interface.
#
# Verification strategy:
#   T1: direct_field_coeffs and B_perp_from_c correctness
#   T2: ExactTrotter (a_z, a_x) equivalence — Paper mode vs manually computed Nature mode
#   T3: c parameter equivalence — c=X vs B_perp=X/√n
#   T4: Threshold Paper mode — exact matrix exponentiation reference
#   T5: Threshold gap=-1 vs gap=-n equivalence in Frobenius mode
#   T6: update_threshold preserves mode in both Frobenius and direct-field
#   T7: Parameter mutual exclusion checks
#   T8: Backward compatibility — existing API unchanged
#
# Run:
#   cd qADV && julia --project=. -e 'include("test/quantum/test_direct_field_hamiltonian.jl")'

using Test
using qADV
using LinearAlgebra
using Random: MersenneTwister
using Statistics: median

"""TVD between two probability distributions."""
function tvd(p::AbstractVector, q::AbstractVector)
    0.5 * sum(abs.(p .- q))
end

"""
Build full Hamiltonian matrix for exact exponentiation.
H = a_z * diag(Ez) + a_x * H_mix
where H_mix[i,j] = 1 if i,j are Hamming-1 neighbors.
"""
function build_hamiltonian_raw(n_qubits::Int, Ez::Vector{Float64}, a_z::Float64, a_x::Float64)
    N = 2^n_qubits
    H = zeros(ComplexF64, N, N)
    for i in 1:N
        H[i, i] = a_z * Ez[i]
    end
    for i in 0:N-1
        for bit in 0:n_qubits-1
            j = xor(i, 1 << bit)
            H[i+1, j+1] += a_x
        end
    end
    H
end


@testset "Direct-Field Hamiltonian Mode" begin

    #======================================================================#
    # T1: Parameter mapping correctness
    #======================================================================#
    @testset "T1: direct_field_coeffs and B_perp_from_c" begin
        # Direct-field mode: a_z = 1, a_x = B_perp
        for B_perp in [0.0, 0.01, 0.1, 0.3, 0.5, 0.7, 0.99]
            p = direct_field_coeffs(B_perp)
            @test p.a_z == 1.0
            @test p.a_x == B_perp
        end

        # B_perp < 0 → error
        @test_throws ErrorException direct_field_coeffs(-0.1)

        # B_perp_from_c
        @test B_perp_from_c(2.0, 16) == 2.0 / sqrt(16.0)
        @test B_perp_from_c(2.0, 16) == 0.5
        @test B_perp_from_c(0.0, 10) == 0.0
        @test_throws ErrorException B_perp_from_c(-1.0, 10)
    end

    #======================================================================#
    # T2: ExactTrotter (a_z, a_x) equivalence — Paper vs Nature
    #======================================================================#
    @testset "T2: ExactTrotter Paper vs Nature a_z/a_x (n=$n)" for n in [8, 10, 12, 14]
        N = 1 << n
        rng = MersenneTwister(1000 + n)
        Ez = randn(rng, Float64, N)
        dt = 0.05
        steps = 30

        for B_perp in [0.1, 0.3, 0.5]
            # Paper mode: a_z=1, a_x=B_perp
            te_paper = ExactTrotterEvolution(n, Ez; B_perp=B_perp, dt=dt)
            @test isapprox(te_paper.a_z, 1.0; atol=1e-14)
            @test isapprox(te_paper.a_x, B_perp; atol=1e-14)

            # Nature mode with gamma=B_perp, alpha chosen so (1-gamma)*alpha=1
            alpha_equiv = 1.0 / (1.0 - B_perp)
            te_nature = ExactTrotterEvolution(n, Ez; gamma=B_perp, dt=dt, alpha=alpha_equiv)

            # Both should produce identical (a_z, a_x) → identical evolution
            @test isapprox(te_nature.a_z, 1.0; atol=1e-12)
            @test isapprox(te_nature.a_x, B_perp; atol=1e-14)

            for init_idx in [1, N÷4, N]
                state_paper = zeros(ComplexF64, N)
                state_paper[init_idx] = 1.0
                state_nature = copy(state_paper)

                evolve!(state_paper, te_paper; steps=steps)
                evolve!(state_nature, te_nature; steps=steps)

                # CPU Float64: should be identical (same C backend, same a_z/a_x)
                @test tvd(abs2.(state_paper), abs2.(state_nature)) < 1e-12
                @test isapprox(sum(abs2.(state_paper)), 1.0; atol=1e-12)
            end
        end
    end

    #======================================================================#
    # T3: c parameter equivalence
    #======================================================================#
    @testset "T3: c parameter = B_perp/√n" begin
        n = 12
        N = 1 << n
        rng = MersenneTwister(2000)
        Ez = randn(rng, Float64, N)
        dt = 0.05
        steps = 20

        for c_val in [1.0, 2.0, 3.0]
            te_c = ExactTrotterEvolution(n, Ez; c=c_val, dt=dt)
            te_bperp = ExactTrotterEvolution(n, Ez; B_perp=c_val/sqrt(Float64(n)), dt=dt)

            state_c = zeros(ComplexF64, N)
            state_c[1] = 1.0
            state_bperp = copy(state_c)

            evolve!(state_c, te_c; steps=steps)
            evolve!(state_bperp, te_bperp; steps=steps)

            @test tvd(abs2.(state_c), abs2.(state_bperp)) < 1e-14
        end
    end

    #======================================================================#
    # T4: Threshold Paper mode — exact matrix exponentiation
    #======================================================================#
    @testset "T4: Threshold direct-field exact expm (n=$n)" for n in [6, 8, 10]
        N = 1 << n
        rng = MersenneTwister(3000 + n)
        Ez = randn(rng, Float64, N)
        dt = 0.02
        steps = 50
        t_total = steps * dt

        for c_val in [1.0, 1.5, 2.0]
            B_perp = B_perp_from_c(c_val, n)
            E0 = median(Ez)

            # Threshold mode with B_perp
            te = ThresholdTrotterEvolution(n, Ez; E0=E0, B_perp=B_perp, dt=dt)

            # Verify coefficients: a_z=1, a_x=B_perp
            @test isapprox(te.a_z, 1.0; atol=1e-14)
            @test isapprox(te.a_x, B_perp; atol=1e-14)

            # Build exact Hamiltonian: H = 1·diag(Ez_thresh) + B_perp·H_mix, gap=-1
            Ez_thresh = [e <= E0 ? -1.0 : 0.0 for e in Ez]
            H = build_hamiltonian_raw(n, Ez_thresh, 1.0, B_perp)
            U = exp(-im * H * t_total)

            for init_idx in [1, N÷3, N]
                psi_exact = zeros(ComplexF64, N)
                psi_exact[init_idx] = 1.0
                psi_exact = U * psi_exact

                state_thr = zeros(ComplexF64, N)
                state_thr[init_idx] = 1.0
                evolve!(state_thr, te; steps=steps)

                d = tvd(abs2.(state_thr), abs2.(psi_exact))
                @test d < 0.01
            end
        end
    end

    #======================================================================#
    # T5: Threshold gap=-1 vs gap=-n equivalence in Frobenius mode
    #======================================================================#
    @testset "T5: Frobenius mode gap=-1 vs gap=-n equivalence" begin
        n = 10
        N = 1 << n
        rng = MersenneTwister(4000)
        Ez = randn(rng, Float64, N)
        gamma = 0.4
        dt = 0.05
        steps = 30
        E0 = median(Ez)

        te_gap1 = ThresholdTrotterEvolution(n, Ez; E0=E0, gamma=gamma, dt=dt, gap=-1.0)
        te_gapn = ThresholdTrotterEvolution(n, Ez; E0=E0, gamma=gamma, dt=dt, gap=-Float64(n))

        for init_idx in [1, N÷2, N]
            state1 = zeros(ComplexF64, N)
            state1[init_idx] = 1.0
            staten = copy(state1)

            evolve!(state1, te_gap1; steps=steps)
            evolve!(staten, te_gapn; steps=steps)

            d = tvd(abs2.(state1), abs2.(staten))
            @test d < 1e-12
        end
    end

    #======================================================================#
    # T6: update_threshold preserves mode
    #======================================================================#
    @testset "T6: update_threshold mode preservation" begin
        n = 12
        N = 1 << n
        rng = MersenneTwister(5000)
        Ez = randn(rng, Float64, N)

        @testset "Frobenius mode" begin
            te1 = ThresholdTrotterEvolution(n, Ez; E0=0.0, gamma=0.5, dt=0.1)
            te2 = update_threshold(te1, -1.0)

            @test te2.Ez === te1.Ez
            @test isnan(te2._B_perp)
            @test te2.gap == te1.gap
            @test te2.count_good != te1.count_good

            state = zeros(ComplexF64, N); state[1] = 1.0
            evolve!(state, te2; steps=10)
            @test isapprox(sum(abs2.(state)), 1.0; atol=1e-12)
        end

        @testset "Direct-field mode" begin
            te1 = ThresholdTrotterEvolution(n, Ez; E0=0.0, B_perp=0.3, dt=0.1)
            te2 = update_threshold(te1, -1.0)

            @test te2.Ez === te1.Ez
            @test te2._B_perp == 0.3
            @test te2.gap == -1.0
            @test te2.count_good != te1.count_good

            # Direct-field: a_z=1, a_x=B_perp
            @test isapprox(te2.a_z, 1.0; atol=1e-14)
            @test isapprox(te2.a_x, 0.3; atol=1e-14)

            state = zeros(ComplexF64, N); state[1] = 1.0
            evolve!(state, te2; steps=10)
            @test isapprox(sum(abs2.(state)), 1.0; atol=1e-12)
        end
    end

    #======================================================================#
    # T7: Parameter mutual exclusion
    #======================================================================#
    @testset "T7: Parameter mutual exclusion" begin
        n = 8
        N = 1 << n
        Ez = randn(MersenneTwister(6000), Float64, N)

        @test_throws ErrorException ExactTrotterEvolution(n, Ez; gamma=0.5, B_perp=0.3, dt=0.01)
        @test_throws ErrorException ExactTrotterEvolution(n, Ez; gamma=0.5, c=2.0, dt=0.01)
        @test_throws ErrorException ExactTrotterEvolution(n, Ez; B_perp=0.3, c=2.0, dt=0.01)

        @test_throws ErrorException ThresholdTrotterEvolution(n, Ez; E0=0.0, gamma=0.5, B_perp=0.3, dt=0.01)
        @test_throws ErrorException ThresholdTrotterEvolution(n, Ez; E0=0.0, gamma=0.5, c=2.0, dt=0.01)
        @test_throws ErrorException ThresholdTrotterEvolution(n, Ez; E0=0.0, B_perp=0.3, c=2.0, dt=0.01)
    end

    #======================================================================#
    # T8: Backward compatibility + a_z/a_x accessor
    #======================================================================#
    @testset "T8: Backward compatibility" begin
        n = 10
        N = 1 << n
        rng = MersenneTwister(7000)
        Ez = randn(rng, Float64, N)

        @testset "ExactTrotter default gamma=0.5" begin
            te = ExactTrotterEvolution(n, Ez; dt=0.01)
            # a_x should be gamma=0.5
            @test isapprox(te.a_x, 0.5; atol=1e-14)
            # a_z should be (1-0.5)*alpha = 0.5*alpha
            @test te.a_z > 0

            state = zeros(ComplexF64, N); state[1] = 1.0
            evolve!(state, te; steps=20)
            @test isapprox(sum(abs2.(state)), 1.0; atol=1e-12)
        end

        @testset "Threshold default gap=-1" begin
            te = ThresholdTrotterEvolution(n, Ez; E0=median(Ez), gamma=0.5, dt=0.01)
            @test te.gap == -1.0
            state = zeros(ComplexF64, N); state[1] = 1.0
            evolve!(state, te; steps=20)
            @test isapprox(sum(abs2.(state)), 1.0; atol=1e-12)
        end

        @testset "Direct-field mode accessor" begin
            te = ExactTrotterEvolution(n, Ez; B_perp=0.3, dt=0.01)
            @test isapprox(get_a_z(te), 1.0; atol=1e-14)
            @test isapprox(get_a_x(te), 0.3; atol=1e-14)
        end
    end

end

println("\nAll direct-field Hamiltonian tests passed!")
