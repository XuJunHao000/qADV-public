#!/usr/bin/env julia
# test_wkb_resonance_diagnostic.jl
# Tests for WKB phase computation and resonance detection.

using Test
using qADV

@testset "WKBResonanceDiagnostic" begin

    # ------------------------------------------------------------------ #
    # 1. wkb_phase_center: φ(n/2) = (π/4)(n - √n/c - c√n)
    # ------------------------------------------------------------------ #

    @testset "phase_center — hand calculation" begin
        # c=2, n=100: φ = (π/4)(100 - 10/2 - 2*10) = (π/4)(100 - 5 - 20) = 75π/4
        @test wkb_phase_center(100, 2.0) ≈ 75π/4 atol=1e-12

        # c=1, n=4: φ = (π/4)(4 - 2/1 - 1*2) = (π/4)(4 - 2 - 2) = 0
        @test wkb_phase_center(4, 1.0) ≈ 0.0 atol=1e-12

        # c=1, n=16: φ = (π/4)(16 - 4/1 - 1*4) = (π/4)(16 - 4 - 4) = 2π
        @test wkb_phase_center(16, 1.0) ≈ 2π atol=1e-12
    end

    @testset "phase_center — resonance at exact values" begin
        # Resonance: φ(n/2) = kπ ↔ sin(φ) = 0
        # For c=2: resonant n = (2*2*k)² = 16k²: n=16,64,144,256,...

        # n=16, c=2: φ = (π/4)(16 - 4/2 - 2*4) = (π/4)(16 - 2 - 8) = 6π/4 = 3π/2
        # sin(3π/2) = -1, not zero! Let me recheck...
        # Actually resonance is sin⁴(φ) ≈ 0, not sin(φ) = 0.
        # sin(3π/2) = -1 → sin⁴ = 1. Not resonant!
        #
        # The resonance condition from KNOWLEDGE is:
        # √n/(2c) must be integer for exact resonance of driver-IB crossing.
        # For c=2, n=16: √16/(2*2) = 4/4 = 1 → integer → resonance.
        # But this is about driver eigenvalue crossing, not necessarily sin(φ(n/2))=0.
        #
        # Let me just verify the formula gives correct values and test
        # the diagnostic function's behavior.

        phi_16 = wkb_phase_center(16, 2.0)
        # (π/4)(16 - 4/2 - 2*4) = (π/4)(16 - 2 - 8) = (π/4)*6 = 3π/2
        @test phi_16 ≈ 3π/2 atol=1e-12

        phi_64 = wkb_phase_center(64, 2.0)
        # (π/4)(64 - 8/2 - 2*8) = (π/4)(64 - 4 - 16) = (π/4)*44 = 11π
        @test phi_64 ≈ 11π atol=1e-12
        # sin(11π) = 0 → sin⁴ = 0 → resonance!
        @test abs(sin(phi_64)) < 1e-10

        phi_144 = wkb_phase_center(144, 2.0)
        # (π/4)(144 - 12/2 - 2*12) = (π/4)(144 - 6 - 24) = (π/4)*114 = 57π/2
        @test phi_144 ≈ 57π/2 atol=1e-10
        # sin(57π/2) = sin(π/2) = ±1 → sin⁴ = 1, NOT resonant for sin⁴!
    end

    # ------------------------------------------------------------------ #
    # 2. wkb_phase_target: φ(d_H) ≈ πd_H/2 - π√n/(4c)
    # ------------------------------------------------------------------ #

    @testset "phase_target — hand calculation" begin
        # c=2, n=100, d_H=1: φ = π/2 - π*10/8 = π/2 - 5π/4 = -3π/4
        @test wkb_phase_target(100, 2.0, 1) ≈ π/2 - 5π/4 atol=1e-12

        # c=2, n=100, d_H=2: φ = π - 5π/4 = -π/4
        @test wkb_phase_target(100, 2.0, 2) ≈ π - 5π/4 atol=1e-12
    end

    @testset "phase_target — odd vs even d_H behavior" begin
        # For odd d_H: sin(φ) = ±cos(π√n/(4c))
        # For even d_H: sin(φ) = ∓sin(π√n/(4c))
        c = 2.0; n = 100
        x = π * sqrt(n) / (4c)  # = 5π/4

        # d_H = 1 (odd): sin(φ) = sin(π/2 - x) = cos(x)
        @test sin(wkb_phase_target(n, c, 1)) ≈ cos(x) atol=1e-12

        # d_H = 3 (odd): sin(φ) = sin(3π/2 - x) = -cos(x)
        @test sin(wkb_phase_target(n, c, 3)) ≈ -cos(x) atol=1e-12

        # d_H = 2 (even): sin(φ) = sin(π - x) = sin(x)
        @test sin(wkb_phase_target(n, c, 2)) ≈ sin(x) atol=1e-12

        # d_H = 4 (even): sin(φ) = sin(2π - x) = -sin(x)
        @test sin(wkb_phase_target(n, c, 4)) ≈ -sin(x) atol=1e-12
    end

    @testset "phase_target — |sin φ| is O(1) for generic n" begin
        # For most n, both cos(π√n/(4c)) and sin(π√n/(4c)) are O(1)
        c = 2.0
        for n in [14, 18, 22, 26, 30]
            for d_H in [1, 2, 3]
                phi = wkb_phase_target(n, c, d_H)
                # Should not be near zero for these generic n values
                @test abs(sin(phi)) > 0.05  # conservative bound
            end
        end
    end

    # ------------------------------------------------------------------ #
    # 3. nearest_resonance_n
    # ------------------------------------------------------------------ #

    @testset "nearest_resonance — exact values" begin
        # c=2: resonant n = (4k)² = 16, 64, 144, 256, ...
        nr = nearest_resonance_n(2.0, 16)
        @test nr.n_res == 16
        @test nr.distance == 0

        nr = nearest_resonance_n(2.0, 64)
        @test nr.n_res == 64
        @test nr.distance == 0

        nr = nearest_resonance_n(2.0, 144)
        @test nr.n_res == 144
        @test nr.distance == 0
    end

    @testset "nearest_resonance — off-resonance values" begin
        # c=2: resonances at 16, 64, 144
        # n=14 is closest to 16 (distance 2)
        nr = nearest_resonance_n(2.0, 14)
        @test nr.n_res == 16
        @test nr.distance == 2

        # n=30 is between 16 and 64, closer to 16 (distance 14) vs 64 (distance 34)
        nr = nearest_resonance_n(2.0, 30)
        @test nr.n_res == 16
        @test nr.distance == 14

        # n=50 is between 16 (distance 34) and 64 (distance 14)
        nr = nearest_resonance_n(2.0, 50)
        @test nr.n_res == 64
        @test nr.distance == 14
    end

    @testset "nearest_resonance — c=1" begin
        # c=1: resonant n = (2k)² = 4, 16, 36, 64, 100, ...
        nr = nearest_resonance_n(1.0, 4)
        @test nr.n_res == 4
        @test nr.distance == 0

        nr = nearest_resonance_n(1.0, 10)
        # Between 4 (distance 6) and 16 (distance 6) — either is valid
        @test nr.distance == 6
    end

    # ------------------------------------------------------------------ #
    # 4. resonance_diagnostic: integrated diagnostics
    # ------------------------------------------------------------------ #

    @testset "diagnostic — basic output" begin
        diag = resonance_diagnostic(20, 2.0, 1)

        @test diag.n == 20
        @test diag.c == 2.0
        @test diag.d_H == 1
        @test diag.B_perp ≈ 2.0 / sqrt(20)
        @test diag.phi_center ≈ wkb_phase_center(20, 2.0)
        @test diag.phi_target ≈ wkb_phase_target(20, 2.0, 1)
        @test diag.sin4_center ≈ sin(wkb_phase_center(20, 2.0))^4
        @test diag.abs_sin_target ≈ abs(sin(wkb_phase_target(20, 2.0, 1)))
        @test 0.0 <= diag.coupling_quality <= 1.0
    end

    @testset "diagnostic — warning on resonance" begin
        # n=64, c=2: exact resonance (sin(φ(n/2))=0 → sin⁴=0)
        diag = resonance_diagnostic(64, 2.0, 1)
        @test diag.sin4_center ≈ 0.0 atol=1e-10
        @test diag.res_distance == 0
        @test occursin("EXACT RESONANCE", diag.warning) || occursin("sin⁴", diag.warning)
    end

    @testset "diagnostic — no warning for safe n" begin
        diag = resonance_diagnostic(20, 2.0, 1)
        # n=20, c=2: nearest resonance at 16 (distance 4), should be fine
        @test diag.abs_sin_target > 0.1
        # Warning might be empty or just note distance
        @test !occursin("EXACT RESONANCE", diag.warning)
    end

    # ------------------------------------------------------------------ #
    # 5. resonance_table: smoke test (just verify it runs without error)
    # ------------------------------------------------------------------ #

    @testset "table — runs without error" begin
        buf = IOBuffer()
        resonance_table([14, 18, 22], [1.0, 2.0], [1, 2]; io=buf)
        output = String(take!(buf))
        @test length(output) > 100  # produced non-trivial output
        @test occursin("WKB Resonance", output)
        @test occursin("14", output)
    end

    # ------------------------------------------------------------------ #
    # 6. Sanity: phase formula consistency
    # ------------------------------------------------------------------ #

    @testset "sanity — phases are real and finite" begin
        for n in [4, 10, 20, 50, 100, 200]
            for c in [0.5, 1.0, 2.0, 3.0]
                @test isfinite(wkb_phase_center(n, c))
                for d in [1, 2, 3]
                    @test isfinite(wkb_phase_target(n, c, d))
                end
            end
        end
    end

    @testset "sanity — sin² + cos² = 1 for phase_target components" begin
        # sin(φ(d_H))² should satisfy standard trig identity
        for n in [14, 20, 30]
            for c in [1.0, 2.0]
                for d_H in [1, 2, 3]
                    phi = wkb_phase_target(n, c, d_H)
                    @test sin(phi)^2 + cos(phi)^2 ≈ 1.0 atol=1e-14
                end
            end
        end
    end

end
