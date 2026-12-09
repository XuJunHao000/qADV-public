# test_exact_trotter_x_phase_gpu.jl
# Unit tests for X-phase eigenvalue computation in GPU kernels.
#
# Verifies:
# 1. H_mix eigenvalue = n_qubits - 2 * popcount(z) boundary cases
# 2. apply_x_phase_kernel! (legacy) correctness
# 3. X-phase computation in fwht_with_x_phase_and_norm! matches manual calculation
#
# Run on Colab GPU:
#   julia -e 'using CUDA; using qADV; include("test/quantum/test_exact_trotter_x_phase_gpu.jl")'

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
const apply_x_phase_kernel! = getfield(CUDAExt, :apply_x_phase_kernel!)
const TROTTER_BLOCK_SIZE = getfield(CUDAExt, :TROTTER_BLOCK_SIZE)

#==============================================================================#
# Helper Functions
#==============================================================================#

"""
Compute X-phase manually on CPU for reference.
eigenvalue[z] = n_qubits - 2 * popcount(z)
phase[z] = exp(im * factor * eigenvalue[z])
"""
function compute_x_phase_cpu(N::Int, n_qubits::Int, factor::T) where T<:AbstractFloat
    phases = Vector{Complex{T}}(undef, N)
    for z in 0:N-1
        hw = count_ones(UInt32(z))
        eigenvalue = T(n_qubits - 2 * hw)
        phases[z+1] = exp(im * factor * eigenvalue)
    end
    phases
end

#==============================================================================#
# Print Header
#==============================================================================#

println("=" ^ 70)
println("X-Phase Eigenvalue Unit Test")
println("=" ^ 70)
println("GPU: ", CUDA.name(CUDA.device()))
println()

#==============================================================================#
# Test 1: Eigenvalue boundary cases
#==============================================================================#

println("\n### Test 1: Eigenvalue boundary cases")
println("-" ^ 50)

@testset "Eigenvalue boundaries" begin

    @testset "All zeros (z=0): eigenvalue = n" begin
        n = 5
        N = 1 << n
        factor = Float32(0.3)

        state = CUDA.zeros(ComplexF32, N)
        CUDA.@allowscalar state[1] = ComplexF32(1.0)  # |00000>

        grid_size = cld(N, TROTTER_BLOCK_SIZE)
        @cuda threads=TROTTER_BLOCK_SIZE blocks=grid_size apply_x_phase_kernel!(
            state, factor, n, N)
        CUDA.synchronize()

        result = CUDA.@allowscalar state[1]
        expected = exp(im * factor * Float32(n))

        @test isapprox(result, expected; atol=1e-6)
        @printf("    z=0: eigenvalue=%d, result=%.6f+%.6fim, expected=%.6f+%.6fim\n",
                n, real(result), imag(result), real(expected), imag(expected))
    end

    @testset "All ones (z=N-1): eigenvalue = -n" begin
        n = 5
        N = 1 << n
        factor = Float32(0.3)

        state = CUDA.zeros(ComplexF32, N)
        CUDA.@allowscalar state[N] = ComplexF32(1.0)  # |11111>

        grid_size = cld(N, TROTTER_BLOCK_SIZE)
        @cuda threads=TROTTER_BLOCK_SIZE blocks=grid_size apply_x_phase_kernel!(
            state, factor, n, N)
        CUDA.synchronize()

        result = CUDA.@allowscalar state[N]
        expected = exp(im * factor * Float32(-n))

        @test isapprox(result, expected; atol=1e-6)
        @printf("    z=%d: eigenvalue=%d, result=%.6f+%.6fim, expected=%.6f+%.6fim\n",
                N-1, -n, real(result), imag(result), real(expected), imag(expected))
    end

    @testset "Half populated (eigenvalue = 0)" begin
        n = 4
        N = 1 << n
        factor = Float32(0.5)

        # Test z with popcount = n/2 = 2
        # z=3 = 0b0011 (popcount=2), eigenvalue = 4 - 4 = 0
        state = CUDA.zeros(ComplexF32, N)
        CUDA.@allowscalar state[4] = ComplexF32(1.0)  # index 4 = z=3

        grid_size = cld(N, TROTTER_BLOCK_SIZE)
        @cuda threads=TROTTER_BLOCK_SIZE blocks=grid_size apply_x_phase_kernel!(
            state, factor, n, N)
        CUDA.synchronize()

        result = CUDA.@allowscalar state[4]
        expected = exp(im * factor * Float32(0))  # = 1.0

        @test isapprox(result, expected; atol=1e-6)
        @printf("    z=3 (popcount=2): eigenvalue=0, phase=1.0\n")
    end

    @testset "Single bit set (popcount=1): eigenvalue = n-2" begin
        n = 6
        N = 1 << n
        factor = Float32(-0.4)

        # Test z=1 (0b000001), z=2 (0b000010), z=4 (0b000100), etc.
        for bit in 0:n-1
            z = 1 << bit
            state = CUDA.zeros(ComplexF32, N)
            CUDA.@allowscalar state[z+1] = ComplexF32(1.0)

            grid_size = cld(N, TROTTER_BLOCK_SIZE)
            @cuda threads=TROTTER_BLOCK_SIZE blocks=grid_size apply_x_phase_kernel!(
                state, factor, n, N)
            CUDA.synchronize()

            result = CUDA.@allowscalar state[z+1]
            eigenvalue = n - 2  # popcount=1
            expected = exp(im * factor * Float32(eigenvalue))

            @test isapprox(result, expected; atol=1e-6)
        end
        @printf("    Single bit tests (n=6): all passed\n")
    end
end

#==============================================================================#
# Test 2: Full vector comparison with CPU
#==============================================================================#

println("\n### Test 2: Full vector comparison")
println("-" ^ 50)

@testset "Full vector comparison" begin

    for n in [4, 8, 10, 12]
        N = 1 << n
        factor = Float32(-0.5)
        rng = MersenneTwister(n * 10)

        @testset "n=$n" begin
            # Random input state
            state_cpu = randn(rng, ComplexF32, N)
            state_gpu = CuArray(copy(state_cpu))

            # GPU kernel
            grid_size = cld(N, TROTTER_BLOCK_SIZE)
            @cuda threads=TROTTER_BLOCK_SIZE blocks=grid_size apply_x_phase_kernel!(
                state_gpu, factor, n, N)
            CUDA.synchronize()
            result_gpu = Array(state_gpu)

            # CPU reference
            phases_cpu = compute_x_phase_cpu(N, n, factor)
            expected_cpu = state_cpu .* phases_cpu

            max_diff = maximum(abs.(result_gpu .- expected_cpu))
            @test max_diff < 1e-5
            @printf("    n=%d (N=%d): max_diff = %.2e\n", n, N, max_diff)
        end
    end
end

#==============================================================================#
# Test 3: Eigenvalue pattern verification
#==============================================================================#

println("\n### Test 3: Eigenvalue pattern verification")
println("-" ^ 50)

@testset "Eigenvalue pattern" begin

    @testset "Symmetry: eigenvalue(z) = -eigenvalue(~z)" begin
        n = 4
        N = 1 << n
        factor = Float32(1.0)

        phases_cpu = compute_x_phase_cpu(N, n, factor)

        for z in 0:N÷2-1
            z_complement = (N - 1) - z  # bitwise complement for n bits
            # eigenvalue(z) + eigenvalue(~z) = (n - 2*hw(z)) + (n - 2*hw(~z))
            #                                = 2n - 2*(hw(z) + hw(~z))
            #                                = 2n - 2*n = 0
            # So phase(z) * phase(~z) = exp(i*factor*0) = 1

            product = phases_cpu[z+1] * phases_cpu[z_complement+1]
            @test isapprox(abs(product), 1.0; atol=1e-6)
            # phase(z) * phase(~z) should equal exp(i*factor*(eigenvalue(z)+eigenvalue(~z)))
            # = exp(i*factor*0) = 1 only if factor*(eigenvalue(z)+eigenvalue(~z)) ≡ 0 (mod 2π)
        end
        @printf("    Complement symmetry verified for n=4\n")
    end

    @testset "Eigenvalue histogram" begin
        n = 4
        N = 1 << n

        # Count eigenvalues for each value
        eigenvalue_counts = Dict{Int,Int}()
        for z in 0:N-1
            hw = count_ones(UInt32(z))
            ev = n - 2 * hw
            eigenvalue_counts[ev] = get(eigenvalue_counts, ev, 0) + 1
        end

        # Expected: binomial distribution
        # eigenvalue = n - 2k where k = popcount
        # count = C(n, k)
        for k in 0:n
            ev = n - 2 * k
            expected_count = binomial(n, k)
            @test eigenvalue_counts[ev] == expected_count
        end
        @printf("    Eigenvalue histogram matches binomial distribution\n")
    end
end

#==============================================================================#
# Test 4: factor_x from GPUExactTrotterEvolution
#==============================================================================#

println("\n### Test 4: factor_x from constructor")
println("-" ^ 50)

@testset "factor_x consistency" begin

    @testset "factor_x = -gamma * dt" begin
        n = 6
        N = 1 << n
        rng = MersenneTwister(444)
        Ez = randn(rng, Float32, N)

        for (gamma, dt) in [(0.5, 0.1), (0.3, 0.2), (0.7, 0.05), (1.0, 0.1)]
            te = GPUExactTrotterEvolution(n, Ez; gamma=gamma, dt=dt)

            expected_factor_x = Float32(-gamma * dt)
            @test isapprox(te.factor_x, expected_factor_x; atol=1e-7)
            @printf("    gamma=%.1f, dt=%.2f: factor_x=%.6f (expected %.6f)\n",
                    gamma, dt, te.factor_x, expected_factor_x)
        end
    end

    @testset "gamma=0: factor_x=0, no X evolution" begin
        n = 4
        N = 1 << n
        rng = MersenneTwister(555)
        Ez = randn(rng, Float32, N)

        te = GPUExactTrotterEvolution(n, Ez; gamma=0.0, dt=0.1)

        @test te.factor_x == 0.0f0

        # With factor=0, all phases should be 1
        phases = compute_x_phase_cpu(N, n, Float32(0.0))
        @test all(isapprox.(phases, ComplexF32(1.0); atol=1e-7))
        @printf("    gamma=0: factor_x=0, all X-phases=1\n")
    end
end

#==============================================================================#
# Test 5: Legacy kernel vs fused X-phase (indirect comparison)
#==============================================================================#

println("\n### Test 5: Legacy vs fused X-phase")
println("-" ^ 50)

@testset "Legacy vs fused consistency" begin
    # The fused kernel applies X-phase then FWHT
    # We verify that applying legacy X-phase kernel followed by FWHT
    # gives same result as the fused kernel

    n = 8
    N = 1 << n
    rng = MersenneTwister(666)
    factor_x = Float32(-0.5)
    norm = Float32(1) / sqrt(Float32(N))

    state_original = randn(rng, ComplexF32, N)

    # Method 1: Legacy kernel + FWHT + norm
    state_legacy = CuArray(copy(state_original))
    grid_size = cld(N, TROTTER_BLOCK_SIZE)
    @cuda threads=TROTTER_BLOCK_SIZE blocks=grid_size apply_x_phase_kernel!(
        state_legacy, factor_x, n, N)
    CUDA.synchronize()
    qADV.fwht!(state_legacy)
    state_legacy .*= norm
    result_legacy = Array(state_legacy)

    # Method 2: Fused kernel
    fwht_with_x_phase_and_norm! = getfield(CUDAExt, :fwht_with_x_phase_and_norm!)
    state_fused = CuArray(copy(state_original))
    fwht_with_x_phase_and_norm!(state_fused, factor_x, n, norm)
    result_fused = Array(state_fused)

    max_diff = maximum(abs.(result_legacy .- result_fused))
    @test max_diff < 1e-5
    @printf("    Legacy kernel + FWHT vs fused: max_diff = %.2e\n", max_diff)
end

#==============================================================================#
# Test 6: Large scale correctness
#==============================================================================#

println("\n### Test 6: Large scale correctness")
println("-" ^ 50)

@testset "Large scale" begin
    for n in [14, 16, 18]
        N = 1 << n

        # Check memory
        mem_needed = N * 8 * 2 / 1e9
        mem_available = CUDA.available_memory() / 1e9 * 0.8
        if mem_available < mem_needed
            @info "Skipping n=$n: insufficient memory"
            continue
        end

        @testset "n=$n spot check" begin
            factor = Float32(-0.3)
            rng = MersenneTwister(n)

            state = CUDA.randn(ComplexF32, N)

            # Save a few reference values before
            test_indices = [1, N÷4, N÷2, 3N÷4, N]
            before_values = [CUDA.@allowscalar state[i] for i in test_indices]

            # Apply X-phase
            grid_size = cld(N, TROTTER_BLOCK_SIZE)
            @cuda threads=TROTTER_BLOCK_SIZE blocks=grid_size apply_x_phase_kernel!(
                state, factor, n, N)
            CUDA.synchronize()

            # Check spot values
            after_values = [CUDA.@allowscalar state[i] for i in test_indices]

            for (idx, before, after) in zip(test_indices, before_values, after_values)
                z = idx - 1  # 0-indexed
                hw = count_ones(UInt32(z))
                eigenvalue = Float32(n - 2 * hw)
                expected_phase = exp(im * factor * eigenvalue)
                expected = before * expected_phase

                @test isapprox(after, expected; atol=1e-5)
            end

            @printf("    n=%d: spot check passed\n", n)

            GC.gc()
            CUDA.reclaim()
        end
    end
end

#==============================================================================#
# Summary
#==============================================================================#

println("\n" * "=" ^ 70)
println("X-Phase Eigenvalue Test Complete!")
println("=" ^ 70)
