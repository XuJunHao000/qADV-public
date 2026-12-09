# test_exact_trotter_z_phase_gpu.jl
# Unit tests for Z-phase kernels: apply_z_phase_kernel!, apply_z_phase_squared_kernel!
#
# Verifies:
# 1. apply_z_phase_kernel! correctly applies exp(im * phase_z_half * Ez)
# 2. apply_z_phase_squared_kernel! computes phase_z_half² = phase_z_full correctly
#
# Run on Colab GPU:
#   julia -e 'using CUDA; using qADV; include("test/quantum/test_exact_trotter_z_phase_gpu.jl")'

using CUDA
using qADV
using Test
using Random: MersenneTwister
using Printf

#==============================================================================#
# Setup: Access Extension Module and Internal Functions
#==============================================================================#

const CUDAExt = Base.get_extension(qADV, :qADVCUDAExt)
const GPUExactTrotterEvolution = CUDAExt.GPUExactTrotterEvolution

# Access internal kernel functions
const apply_z_phase_kernel! = getfield(CUDAExt, :apply_z_phase_kernel!)
const apply_z_phase_squared_kernel! = getfield(CUDAExt, :apply_z_phase_squared_kernel!)
const TROTTER_BLOCK_SIZE = getfield(CUDAExt, :TROTTER_BLOCK_SIZE)

#==============================================================================#
# Print Header
#==============================================================================#

println("=" ^ 70)
println("Z-Phase Kernels Unit Test")
println("=" ^ 70)
println("GPU: ", CUDA.name(CUDA.device()))
println()

#==============================================================================#
# Test 1: apply_z_phase_kernel! basic correctness
#==============================================================================#

println("\n### Test 1: apply_z_phase_kernel! basic correctness")
println("-" ^ 50)

@testset "apply_z_phase_kernel! basic" begin

    @testset "Single element analytic (z=0)" begin
        n = 4
        N = 1 << n
        Ez = Float32.([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0, 13.0, 14.0, 15.0, 16.0])

        # Create GPUExactTrotterEvolution to get phase_z_half
        te = GPUExactTrotterEvolution(n, Ez; gamma=0.5, dt=0.1)
        phase_z_half = te.phase_z_half

        # Initial state |0>
        state = CUDA.zeros(ComplexF32, N)
        CUDA.@allowscalar state[1] = ComplexF32(1.0)

        # Apply Z-phase
        grid_size = cld(N, TROTTER_BLOCK_SIZE)
        @cuda threads=TROTTER_BLOCK_SIZE blocks=grid_size apply_z_phase_kernel!(
            state, phase_z_half, N)
        CUDA.synchronize()

        # Expected: state[1] *= phase_z_half[1]
        expected = CUDA.@allowscalar phase_z_half[1]
        result = CUDA.@allowscalar state[1]

        @test isapprox(result, expected; atol=1e-6)
        @printf("    z=0: result=%.6f+%.6fim, expected=%.6f+%.6fim\n",
                real(result), imag(result), real(expected), imag(expected))
    end

    @testset "Random vector vs CPU reference" begin
        n = 10
        N = 1 << n
        rng = MersenneTwister(42)

        Ez = randn(rng, Float32, N)
        te = GPUExactTrotterEvolution(n, Ez; gamma=0.5, dt=0.1)
        phase_z_half = te.phase_z_half
        phase_z_half_cpu = Array(phase_z_half)

        # Random state
        state_cpu = randn(rng, ComplexF32, N)
        state_gpu = CuArray(copy(state_cpu))

        # GPU kernel
        grid_size = cld(N, TROTTER_BLOCK_SIZE)
        @cuda threads=TROTTER_BLOCK_SIZE blocks=grid_size apply_z_phase_kernel!(
            state_gpu, phase_z_half, N)
        CUDA.synchronize()
        result_gpu = Array(state_gpu)

        # CPU reference: element-wise multiplication
        expected_cpu = state_cpu .* phase_z_half_cpu

        max_diff = maximum(abs.(result_gpu .- expected_cpu))
        @test max_diff < 1e-5
        @printf("    Random vector (n=10): max_diff = %.2e\n", max_diff)
    end

    @testset "Multiple applications accumulate correctly" begin
        n = 8
        N = 1 << n
        rng = MersenneTwister(123)

        Ez = randn(rng, Float32, N)
        te = GPUExactTrotterEvolution(n, Ez; gamma=0.5, dt=0.1)
        phase_z_half = te.phase_z_half
        phase_z_half_cpu = Array(phase_z_half)

        state_cpu = randn(rng, ComplexF32, N)
        state_gpu = CuArray(copy(state_cpu))

        # Apply 3 times
        grid_size = cld(N, TROTTER_BLOCK_SIZE)
        for _ in 1:3
            @cuda threads=TROTTER_BLOCK_SIZE blocks=grid_size apply_z_phase_kernel!(
                state_gpu, phase_z_half, N)
        end
        CUDA.synchronize()
        result_gpu = Array(state_gpu)

        # CPU reference: multiply by phase³
        expected_cpu = state_cpu .* (phase_z_half_cpu .^ 3)

        max_diff = maximum(abs.(result_gpu .- expected_cpu))
        @test max_diff < 1e-5
        @printf("    Triple application: max_diff = %.2e\n", max_diff)
    end
end

#==============================================================================#
# Test 2: apply_z_phase_squared_kernel! correctness
#==============================================================================#

println("\n### Test 2: apply_z_phase_squared_kernel! correctness")
println("-" ^ 50)

@testset "apply_z_phase_squared_kernel!" begin

    @testset "p*p equals phase_z_full" begin
        n = 10
        N = 1 << n
        rng = MersenneTwister(456)

        Ez = randn(rng, Float32, N)
        gamma = 0.5
        dt = 0.1

        te = GPUExactTrotterEvolution(n, Ez; gamma=gamma, dt=dt)
        phase_z_half = te.phase_z_half
        phase_z_half_cpu = Array(phase_z_half)

        # Compute phase_z_full reference on CPU
        # phase_z_half = exp(im * factor_z_half * Ez)
        # phase_z_full = phase_z_half² = exp(im * 2 * factor_z_half * Ez) = exp(im * factor_z_full * Ez)
        factor_z_half = Float32(-(1.0 - gamma) * Float64(te.alpha) * dt / 2.0)
        factor_z_full = 2 * factor_z_half
        Ez_cpu = Array(CuArray(Float32.(Ez)))  # Match GPU precision
        phase_z_full_ref = exp.(im .* factor_z_full .* Ez_cpu)

        # Also verify: phase_z_half² = phase_z_full
        phase_z_full_from_square = phase_z_half_cpu .^ 2

        max_diff_square = maximum(abs.(phase_z_full_from_square .- phase_z_full_ref))
        @test max_diff_square < 1e-5
        @printf("    phase_z_half² vs phase_z_full: max_diff = %.2e\n", max_diff_square)
    end

    @testset "Kernel output equals phase_z_half squared" begin
        n = 12
        N = 1 << n
        rng = MersenneTwister(789)

        Ez = randn(rng, Float32, N)
        te = GPUExactTrotterEvolution(n, Ez; gamma=0.5, dt=0.1)
        phase_z_half = te.phase_z_half
        phase_z_half_cpu = Array(phase_z_half)

        # Random initial state
        state_cpu = randn(rng, ComplexF32, N)
        state_gpu = CuArray(copy(state_cpu))

        # Apply squared kernel
        grid_size = cld(N, TROTTER_BLOCK_SIZE)
        @cuda threads=TROTTER_BLOCK_SIZE blocks=grid_size apply_z_phase_squared_kernel!(
            state_gpu, phase_z_half, N)
        CUDA.synchronize()
        result_gpu = Array(state_gpu)

        # CPU reference: state * phase_z_half²
        expected_cpu = state_cpu .* (phase_z_half_cpu .^ 2)

        max_diff = maximum(abs.(result_gpu .- expected_cpu))
        @test max_diff < 1e-5
        @printf("    Kernel vs CPU (n=12): max_diff = %.2e\n", max_diff)
    end

    @testset "Two half-steps equals one squared" begin
        n = 8
        N = 1 << n
        rng = MersenneTwister(321)

        Ez = randn(rng, Float32, N)
        te = GPUExactTrotterEvolution(n, Ez; gamma=0.5, dt=0.1)
        phase_z_half = te.phase_z_half

        state_original = randn(rng, ComplexF32, N)

        # Method 1: Two separate half-step kernels
        state_two_half = CuArray(copy(state_original))
        grid_size = cld(N, TROTTER_BLOCK_SIZE)
        @cuda threads=TROTTER_BLOCK_SIZE blocks=grid_size apply_z_phase_kernel!(
            state_two_half, phase_z_half, N)
        @cuda threads=TROTTER_BLOCK_SIZE blocks=grid_size apply_z_phase_kernel!(
            state_two_half, phase_z_half, N)
        CUDA.synchronize()
        result_two_half = Array(state_two_half)

        # Method 2: One squared kernel
        state_squared = CuArray(copy(state_original))
        @cuda threads=TROTTER_BLOCK_SIZE blocks=grid_size apply_z_phase_squared_kernel!(
            state_squared, phase_z_half, N)
        CUDA.synchronize()
        result_squared = Array(state_squared)

        max_diff = maximum(abs.(result_two_half .- result_squared))
        @test max_diff < 1e-6
        @printf("    Two half-steps vs one squared: max_diff = %.2e\n", max_diff)
    end
end

#==============================================================================#
# Test 3: Phase values consistency with constructor parameters
#==============================================================================#

println("\n### Test 3: Phase values vs constructor parameters")
println("-" ^ 50)

@testset "Phase values consistency" begin

    @testset "phase_z_half formula verification" begin
        n = 4
        N = 1 << n
        Ez = Float32.([1.0, -2.0, 0.5, -0.5, 3.0, -3.0, 1.5, -1.5,
                       2.0, -1.0, 0.0, 1.0, -0.5, 0.5, -1.5, 1.5])
        gamma = 0.3
        dt = 0.2

        te = GPUExactTrotterEvolution(n, Ez; gamma=gamma, dt=dt)
        phase_z_half_gpu = Array(te.phase_z_half)

        # Manual calculation
        alpha = Float64(te.alpha)
        factor_z_half = Float32(-(1.0 - gamma) * alpha * dt / 2.0)
        phase_z_half_expected = exp.(im .* factor_z_half .* Ez)

        max_diff = maximum(abs.(phase_z_half_gpu .- phase_z_half_expected))
        @test max_diff < 1e-6
        @printf("    phase_z_half formula: max_diff = %.2e\n", max_diff)
        @printf("    alpha = %.6f, factor_z_half = %.6f\n", alpha, factor_z_half)
    end

    @testset "Different gamma values" begin
        n = 6
        N = 1 << n
        rng = MersenneTwister(555)
        Ez = randn(rng, Float32, N)

        for gamma in [0.0, 0.3, 0.5, 0.7, 1.0]
            te = GPUExactTrotterEvolution(n, Ez; gamma=gamma, dt=0.1)
            phase_z_half_gpu = Array(te.phase_z_half)

            alpha = Float64(te.alpha)
            factor_z_half = Float32(-(1.0 - gamma) * alpha * 0.1 / 2.0)
            phase_z_half_expected = exp.(im .* factor_z_half .* Ez)

            max_diff = maximum(abs.(phase_z_half_gpu .- phase_z_half_expected))
            @test max_diff < 1e-6

            if gamma == 1.0
                # When gamma=1, factor_z_half=0, so phase should be 1+0i
                @test all(isapprox.(phase_z_half_gpu, ComplexF32(1.0); atol=1e-6))
            end

            @printf("    gamma=%.1f: max_diff = %.2e\n", gamma, max_diff)
        end
    end

    @testset "Different dt values" begin
        n = 6
        N = 1 << n
        rng = MersenneTwister(666)
        Ez = randn(rng, Float32, N)

        for dt in [0.01, 0.1, 0.5, 1.0]
            te = GPUExactTrotterEvolution(n, Ez; gamma=0.5, dt=dt)
            phase_z_half_gpu = Array(te.phase_z_half)

            alpha = Float64(te.alpha)
            factor_z_half = Float32(-(1.0 - 0.5) * alpha * dt / 2.0)
            phase_z_half_expected = exp.(im .* factor_z_half .* Ez)

            max_diff = maximum(abs.(phase_z_half_gpu .- phase_z_half_expected))
            @test max_diff < 1e-6
            @printf("    dt=%.2f: max_diff = %.2e\n", dt, max_diff)
        end
    end
end

#==============================================================================#
# Test 4: Large scale stability
#==============================================================================#

println("\n### Test 4: Large scale stability")
println("-" ^ 50)

@testset "Large scale stability" begin
    for n in [16, 18, 20]
        N = 1 << n

        # Check memory availability
        mem_needed = N * 8 * 3 / 1e9  # state + phase_z_half + Ez
        mem_available = CUDA.available_memory() / 1e9 * 0.8
        if mem_available < mem_needed
            @info "Skipping n=$n: insufficient memory (need $mem_needed GB, available $mem_available GB)"
            continue
        end

        @testset "n=$n" begin
            rng = MersenneTwister(n)
            CUDA.seed!(n)

            Ez = CUDA.randn(Float32, N)
            te = GPUExactTrotterEvolution(n, Array(Ez); gamma=0.5, dt=0.1)
            phase_z_half = te.phase_z_half

            state = CUDA.randn(ComplexF32, N)
            original_norm = sqrt(sum(abs2.(state)))

            # Apply Z-phase (should preserve norm since |exp(i*theta)|=1)
            grid_size = cld(N, TROTTER_BLOCK_SIZE)
            @cuda threads=TROTTER_BLOCK_SIZE blocks=grid_size apply_z_phase_kernel!(
                state, phase_z_half, N)
            CUDA.synchronize()

            new_norm = sqrt(sum(abs2.(state)))
            norm_change = abs(new_norm - original_norm) / original_norm

            @test norm_change < 1e-5
            @printf("    n=%d: |norm_change| = %.2e\n", n, norm_change)

            GC.gc()
            CUDA.reclaim()
        end
    end
end

#==============================================================================#
# Summary
#==============================================================================#

println("\n" * "=" ^ 70)
println("Z-Phase Kernels Test Complete!")
println("=" ^ 70)
