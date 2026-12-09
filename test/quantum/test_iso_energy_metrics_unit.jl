# test_iso_energy_metrics_unit.jl
# Unit tests for iso_energy_metrics function.

using Test
using qADV

@testset "iso_energy_metrics unit tests" begin
    @testset "Uniform distribution on iso-energy surface" begin
        # 4 states uniformly distributed on iso-energy surface
        n = 4
        state = zeros(ComplexF64, 2^n)
        iso_set = [0, 1, 2, 3]  # 4 states
        for z in iso_set
            state[z+1] = 0.5  # |psi|^2 = 0.25 each
        end
        z0 = 0

        m = iso_energy_metrics(state, iso_set, z0)

        # P_iso = sum of all = 1.0
        @test m.P_iso ≈ 1.0 atol=1e-10

        # P_escape = P_iso - |psi_{z0}|^2 = 1.0 - 0.25 = 0.75
        @test m.P_escape ≈ 0.75 atol=1e-10

        # N_eff = P_iso^2 / sum(p^2) = 1.0 / (4 * 0.25^2) = 1.0 / 0.25 = 4.0
        @test m.N_eff ≈ 4.0 atol=1e-10

        # S_size = 4
        @test m.S_size ≈ 4.0 atol=1e-10

        # Score = P_escape * log(N_eff) / S_size = 0.75 * log(4) / 4 ≈ 0.26
        expected_score = 0.75 * log(4.0) / 4.0
        @test m.Score ≈ expected_score atol=1e-10
    end

    @testset "Empty iso-energy set" begin
        state = ones(ComplexF64, 16) / 4.0  # normalized
        m = iso_energy_metrics(state, Int[], 0)

        @test m.P_iso == 0.0
        @test m.P_escape == 0.0
        @test m.N_eff == 0.0
        @test m.S_size == 0.0
        @test m.Score == 0.0
    end

    @testset "Single-state iso-energy set (no escape)" begin
        state = zeros(ComplexF64, 16)
        state[1] = 1.0  # all probability at z=0
        iso_set = [0]
        z0 = 0

        m = iso_energy_metrics(state, iso_set, z0)

        @test m.P_iso ≈ 1.0 atol=1e-10
        @test m.P_escape ≈ 0.0 atol=1e-10  # no escape, z0 is the only state
        @test m.N_eff ≈ 1.0 atol=1e-10
        @test m.S_size ≈ 1.0 atol=1e-10
        @test m.Score ≈ 0.0 atol=1e-10  # P_escape = 0 -> Score = 0
    end

    @testset "All probability outside iso-energy set (but z0 still there)" begin
        state = zeros(ComplexF64, 16)
        state[16] = 1.0  # all at z=15
        iso_set = [0, 1, 2, 3]  # z0=0 is in iso_set, but has no probability
        z0 = 0

        m = iso_energy_metrics(state, iso_set, z0)

        @test m.P_iso ≈ 0.0 atol=1e-10
        @test m.P_escape ≈ 0.0 atol=1e-10
        @test m.N_eff ≈ 0.0 atol=1e-10
        @test m.Score ≈ 0.0 atol=1e-10
    end

    @testset "Concentrated on non-initial state" begin
        # Good tunneling: escaped from z0, concentrated on one other state
        state = zeros(ComplexF64, 16)
        state[2] = 1.0  # all at z=1
        iso_set = [0, 1]
        z0 = 0

        m = iso_energy_metrics(state, iso_set, z0)

        @test m.P_iso ≈ 1.0 atol=1e-10
        @test m.P_escape ≈ 1.0 atol=1e-10  # fully escaped
        @test m.N_eff ≈ 1.0 atol=1e-10     # but only one state
        @test m.Score ≈ 0.0 atol=1e-10     # log(1) = 0
    end

    @testset "z0 not in iso_set should error" begin
        state = zeros(ComplexF64, 16)
        state[1] = 1.0
        iso_set = [1, 2, 3]  # z0=0 NOT in iso_set
        z0 = 0

        @test_throws ErrorException iso_energy_metrics(state, iso_set, z0)
    end
end

@testset "build_iso_energy_set" begin
    # Simple energy: Ez = [0, 1, 2, 3, 1, 2, 3, 4] (8 states)
    Ez = Float64[0, 1, 2, 3, 1, 2, 3, 4]

    @testset "E0=1, eps=0.5" begin
        iso_set = build_iso_energy_set(Ez, 1.0, 0.5)
        # States with energy in [0.5, 1.5]: z=1 (E=1), z=4 (E=1)
        @test sort(iso_set) == [1, 4]
    end

    @testset "E0=2, eps=0.5" begin
        iso_set = build_iso_energy_set(Ez, 2.0, 0.5)
        # States with energy in [1.5, 2.5]: z=2 (E=2), z=5 (E=2)
        @test sort(iso_set) == [2, 5]
    end

    @testset "E0=0, eps=0.1 (only one state)" begin
        iso_set = build_iso_energy_set(Ez, 0.0, 0.1)
        @test iso_set == [0]
    end

    @testset "Wide epsilon captures all" begin
        iso_set = build_iso_energy_set(Ez, 2.0, 10.0)
        @test length(iso_set) == 8
    end
end

@testset "auto_epsilon" begin
    Ez = Float64[0, 1, 2, 3, 4]  # range = 4
    @test auto_epsilon(Ez) ≈ 0.2 atol=1e-10  # 5% of 4

    Ez2 = Float64[-10, 10]  # range = 20
    @test auto_epsilon(Ez2) ≈ 1.0 atol=1e-10  # 5% of 20
end

@testset "random_initial_states" begin
    using Random
    Ez = zeros(Float64, 256)  # 256 states
    rng = MersenneTwister(42)

    z0_list = random_initial_states(Ez, 10; rng=rng)
    @test length(z0_list) == 10
    @test all(0 <= z < 256 for z in z0_list)

    # Reproducibility test
    rng2 = MersenneTwister(42)
    z0_list2 = random_initial_states(Ez, 10; rng=rng2)
    @test z0_list == z0_list2
end

println("All iso_energy_metrics unit tests passed!")
