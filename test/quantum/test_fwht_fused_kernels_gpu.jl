# test_fwht_fused_kernels_gpu.jl
# Unit tests for FWHT fused kernels: fwht_with_norm!, fwht_with_x_phase_and_norm!
#
# Verifies mathematical equivalence between fused GPU kernels and separated operations.
# Key boundary: N=1024 (pure block-level) vs N>1024 (requires cross-block kernels).
#
# Run on Colab GPU:
#   julia -e 'using CUDA; using qADV; include("test/quantum/test_fwht_fused_kernels_gpu.jl")'

using CUDA
using qADV
using Test
using Random: MersenneTwister
using Printf

#==============================================================================#
# Setup: Access Extension Module and Internal Functions
#==============================================================================#

const CUDAExt = Base.get_extension(qADV, :qADVCUDAExt)

# Access internal fused kernel functions
const fwht_with_norm! = getfield(CUDAExt, :fwht_with_norm!)
const fwht_with_x_phase_and_norm! = getfield(CUDAExt, :fwht_with_x_phase_and_norm!)
const FWHT_BLOCK_SIZE = getfield(CUDAExt, :FWHT_BLOCK_SIZE)
const FWHT_MAX_BLOCK_LEVELS = getfield(CUDAExt, :FWHT_MAX_BLOCK_LEVELS)

#==============================================================================#
# Helper Functions
#==============================================================================#

"""
Apply X-phase manually on CPU: phase[i] = exp(im * factor_x * (n_qubits - 2*popcount(i-1)))
"""
function apply_x_phase_cpu!(state::Vector{Complex{T}}, factor_x::T, n_qubits::Int) where T
    for i in 1:length(state)
        hw = count_ones(UInt32(i - 1))  # i is 1-indexed, state index is 0-indexed
        eigenvalue = T(n_qubits - 2 * hw)
        phase = exp(im * factor_x * eigenvalue)
        state[i] *= phase
    end
    state
end

"""
CPU reference for fwht_with_norm: fwht! followed by multiplication by norm.
"""
function fwht_with_norm_reference!(data_gpu::CuArray{Complex{T}}, norm::T) where T
    qADV.fwht!(data_gpu)
    data_gpu .*= norm
    data_gpu
end

"""
CPU reference for fwht_with_x_phase_and_norm: X-phase first, then fwht, then norm.
"""
function fwht_with_x_phase_and_norm_reference!(data_gpu::CuArray{Complex{T}}, factor_x::T, n_qubits::Int, norm::T) where T
    # Copy to CPU, apply X-phase, copy back
    data_cpu = Array(data_gpu)
    apply_x_phase_cpu!(data_cpu, factor_x, n_qubits)
    copyto!(data_gpu, data_cpu)

    # FWHT + norm
    qADV.fwht!(data_gpu)
    data_gpu .*= norm
    data_gpu
end

#==============================================================================#
# Print Header
#==============================================================================#

println("=" ^ 70)
println("FWHT Fused Kernels Unit Test")
println("=" ^ 70)
println("GPU: ", CUDA.name(CUDA.device()))
println("FWHT_BLOCK_SIZE: ", FWHT_BLOCK_SIZE)
println("FWHT_MAX_BLOCK_LEVELS: ", FWHT_MAX_BLOCK_LEVELS)
println()

#==============================================================================#
# Test 1: fwht_with_norm! vs separated operations
#==============================================================================#

println("\n### Test 1: fwht_with_norm! equivalence")
println("-" ^ 50)

@testset "fwht_with_norm! equivalence" begin

    # Test sizes: block-only, boundary, cross-block, large
    test_sizes = [
        (8, "N=256 (block-only, 8 levels)"),
        (10, "N=1024 (boundary, 10 levels = FWHT_MAX_BLOCK_LEVELS)"),
        (11, "N=2048 (cross-block, 11 levels)"),
        (12, "N=4096 (cross-block, 12 levels)"),
        (16, "N=65536 (large cross-block)"),
    ]

    for (n_bits, desc) in test_sizes
        @testset "$desc" begin
            N = 1 << n_bits
            norm = Float32(1) / sqrt(Float32(N))
            rng = MersenneTwister(42 + n_bits)

            # Random complex input
            data_cpu = randn(rng, ComplexF32, N)

            # Fused version
            data_fused = CuArray(copy(data_cpu))
            fwht_with_norm!(data_fused, norm)
            result_fused = Array(data_fused)

            # Reference version (separated)
            data_ref = CuArray(copy(data_cpu))
            fwht_with_norm_reference!(data_ref, norm)
            result_ref = Array(data_ref)

            # Compare
            max_diff = maximum(abs.(result_fused .- result_ref))

            @test max_diff < 1e-5
            @printf("    %s: max_diff = %.2e\n", desc, max_diff)
        end
    end
end

#==============================================================================#
# Test 2: fwht_with_x_phase_and_norm! vs separated operations
#==============================================================================#

println("\n### Test 2: fwht_with_x_phase_and_norm! equivalence")
println("-" ^ 50)

@testset "fwht_with_x_phase_and_norm! equivalence" begin

    test_cases = [
        (8, 0.5f0, "N=256, factor_x=0.5"),
        (10, -0.3f0, "N=1024, factor_x=-0.3 (boundary)"),
        (11, 0.1f0, "N=2048, factor_x=0.1 (cross-block)"),
        (12, -0.7f0, "N=4096, factor_x=-0.7"),
    ]

    for (n_bits, factor_x, desc) in test_cases
        @testset "$desc" begin
            N = 1 << n_bits
            norm = Float32(1) / sqrt(Float32(N))
            rng = MersenneTwister(123 + n_bits)

            # Random complex input
            data_cpu = randn(rng, ComplexF32, N)

            # Fused version
            data_fused = CuArray(copy(data_cpu))
            fwht_with_x_phase_and_norm!(data_fused, factor_x, n_bits, norm)
            result_fused = Array(data_fused)

            # Reference version (separated: X-phase -> fwht -> norm)
            data_ref = CuArray(copy(data_cpu))
            fwht_with_x_phase_and_norm_reference!(data_ref, factor_x, n_bits, norm)
            result_ref = Array(data_ref)

            # Compare
            max_diff = maximum(abs.(result_fused .- result_ref))

            @test max_diff < 1e-5
            @printf("    %s: max_diff = %.2e\n", desc, max_diff)
        end
    end
end

#==============================================================================#
# Test 3: X-phase eigenvalue boundary values
#==============================================================================#

println("\n### Test 3: X-phase eigenvalue boundary verification")
println("-" ^ 50)

@testset "X-phase eigenvalue boundaries" begin
    n_qubits = 4
    N = 1 << n_qubits
    factor_x = Float32(1.0)  # Simple factor for verification
    norm = Float32(1) / sqrt(Float32(N))

    # Test state |0...0>: eigenvalue should be n_qubits (popcount=0)
    @testset "z=0 (popcount=0): eigenvalue=n" begin
        state = CUDA.zeros(ComplexF32, N)
        CUDA.@allowscalar state[1] = ComplexF32(1.0)

        # After X-phase, state[1] should be exp(im * factor_x * n_qubits)
        # Then FWHT spreads it, then norm scales
        state_copy = copy(state)
        fwht_with_x_phase_and_norm!(state_copy, factor_x, n_qubits, norm)
        result = Array(state_copy)

        # Reference: manual calculation
        expected_phase = exp(im * factor_x * Float32(n_qubits))
        state_ref = CUDA.zeros(ComplexF32, N)
        CUDA.@allowscalar state_ref[1] = ComplexF32(expected_phase)
        qADV.fwht!(state_ref)
        state_ref .*= norm
        result_ref = Array(state_ref)

        max_diff = maximum(abs.(result .- result_ref))
        @test max_diff < 1e-6
        @printf("    z=0: max_diff = %.2e\n", max_diff)
    end

    # Test state |1...1>: eigenvalue should be -n_qubits (popcount=n)
    @testset "z=N-1 (popcount=n): eigenvalue=-n" begin
        state = CUDA.zeros(ComplexF32, N)
        CUDA.@allowscalar state[N] = ComplexF32(1.0)  # |1111>

        state_copy = copy(state)
        fwht_with_x_phase_and_norm!(state_copy, factor_x, n_qubits, norm)
        result = Array(state_copy)

        # Reference
        expected_phase = exp(im * factor_x * Float32(-n_qubits))
        state_ref = CUDA.zeros(ComplexF32, N)
        CUDA.@allowscalar state_ref[N] = ComplexF32(expected_phase)
        qADV.fwht!(state_ref)
        state_ref .*= norm
        result_ref = Array(state_ref)

        max_diff = maximum(abs.(result .- result_ref))
        @test max_diff < 1e-6
        @printf("    z=N-1: max_diff = %.2e\n", max_diff)
    end

    # Test middle state: z with popcount = n/2
    @testset "z=5 (popcount=2): eigenvalue=n-4" begin
        # z=5 = 0b0101, popcount=2, eigenvalue=4-4=0
        state = CUDA.zeros(ComplexF32, N)
        CUDA.@allowscalar state[6] = ComplexF32(1.0)  # index 6 = z=5 (1-indexed)

        state_copy = copy(state)
        fwht_with_x_phase_and_norm!(state_copy, factor_x, n_qubits, norm)
        result = Array(state_copy)

        # Reference: eigenvalue = 4 - 2*2 = 0, so phase = exp(0) = 1
        expected_phase = exp(im * factor_x * Float32(0))
        state_ref = CUDA.zeros(ComplexF32, N)
        CUDA.@allowscalar state_ref[6] = ComplexF32(expected_phase)
        qADV.fwht!(state_ref)
        state_ref .*= norm
        result_ref = Array(state_ref)

        max_diff = maximum(abs.(result .- result_ref))
        @test max_diff < 1e-6
        @printf("    z=5 (popcount=2): max_diff = %.2e\n", max_diff)
    end
end

#==============================================================================#
# Test 4: Boundary N=1024 vs N=2048 detailed comparison
#==============================================================================#

println("\n### Test 4: Block-level boundary detailed comparison")
println("-" ^ 50)

@testset "Block-level boundary (N=1024 vs N=2048)" begin
    rng = MersenneTwister(999)
    factor_x = Float32(-0.5)

    for n_bits in [10, 11]
        N = 1 << n_bits
        norm = Float32(1) / sqrt(Float32(N))

        @testset "N=$N" begin
            data_cpu = randn(rng, ComplexF32, N)

            # Test fwht_with_norm!
            data_norm_fused = CuArray(copy(data_cpu))
            fwht_with_norm!(data_norm_fused, norm)

            data_norm_ref = CuArray(copy(data_cpu))
            qADV.fwht!(data_norm_ref)
            data_norm_ref .*= norm

            diff_norm = maximum(abs.(Array(data_norm_fused) .- Array(data_norm_ref)))
            @test diff_norm < 1e-5
            @printf("    N=%d fwht_with_norm!: diff = %.2e\n", N, diff_norm)

            # Test fwht_with_x_phase_and_norm!
            data_x_fused = CuArray(copy(data_cpu))
            fwht_with_x_phase_and_norm!(data_x_fused, factor_x, n_bits, norm)

            data_x_ref = CuArray(copy(data_cpu))
            fwht_with_x_phase_and_norm_reference!(data_x_ref, factor_x, n_bits, norm)

            diff_x = maximum(abs.(Array(data_x_fused) .- Array(data_x_ref)))
            @test diff_x < 1e-5
            @printf("    N=%d fwht_with_x_phase_and_norm!: diff = %.2e\n", N, diff_x)
        end
    end
end

#==============================================================================#
# Test 5: FWHT roundtrip with normalization
#==============================================================================#

println("\n### Test 5: FWHT roundtrip identity")
println("-" ^ 50)

@testset "FWHT roundtrip identity" begin
    for n_bits in [8, 10, 12]
        N = 1 << n_bits
        norm = Float32(1) / sqrt(Float32(N))
        rng = MersenneTwister(777 + n_bits)

        @testset "N=$N" begin
            data_original = randn(rng, ComplexF32, N)
            data = CuArray(copy(data_original))

            # Forward FWHT + norm
            fwht_with_norm!(data, norm)

            # Inverse FWHT + norm (FWHT is self-inverse)
            fwht_with_norm!(data, norm)

            # Should recover original
            result = Array(data)
            max_diff = maximum(abs.(result .- data_original))
            rel_diff = max_diff / maximum(abs.(data_original))

            @test rel_diff < 1e-5
            @printf("    N=%d: rel_diff = %.2e\n", N, rel_diff)
        end
    end
end

#==============================================================================#
# Summary
#==============================================================================#

println("\n" * "=" ^ 70)
println("FWHT Fused Kernels Test Complete!")
println("=" ^ 70)
