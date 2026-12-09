# test_fwht_batched_gpu.jl
# Tests for batched FWHT GPU operations.
#
# Test strategy:
#   1. CPU golden data: Use CPU fwht! as ground truth (independent implementation)
#   2. GPU single-state: Verify batched matches single-state GPU
#   3. Mathematical properties: FWHT(FWHT(x)) = N * x
#   4. Boundary conditions: N = FWHT_BLOCK_SIZE edge cases

using Test
using CUDA
using qADV

@testset "Batched FWHT GPU" begin

    #==========================================================================#
    # 1. CPU Golden Data Verification (Ground Truth)
    #==========================================================================#

    @testset "CPU golden data: batched fwht! n=$n batch=$batch" for n in [8, 10, 12, 14], batch in [1, 4, 7]
        N = 1 << n

        # Generate test data on CPU
        data_cpu = randn(ComplexF32, N, batch)
        data_gpu = CuArray(copy(data_cpu))

        # GPU batched FWHT
        fwht!(data_gpu)
        result_gpu = Array(data_gpu)

        # CPU FWHT (ground truth) - column by column
        for i in 1:batch
            fwht!(view(data_cpu, :, i))
        end

        # Compare against CPU ground truth
        for i in 1:batch
            @test result_gpu[:, i] ≈ data_cpu[:, i] rtol=1e-5
        end
    end

    @testset "CPU golden data: fwht_with_norm! n=$n" for n in [8, 10, 12, 14]
        N = 1 << n
        batch = 4
        norm = 1f0 / sqrt(Float32(N))

        data_cpu = randn(ComplexF32, N, batch)
        data_gpu = CuArray(copy(data_cpu))

        ext = Base.get_extension(qADV, :qADVCUDAExt)
        ext.fwht_with_norm!(data_gpu, norm)
        result_gpu = Array(data_gpu)

        # CPU: fwht! then multiply by norm
        for i in 1:batch
            fwht!(view(data_cpu, :, i))
            data_cpu[:, i] .*= norm
        end

        for i in 1:batch
            @test result_gpu[:, i] ≈ data_cpu[:, i] rtol=1e-5
        end
    end

    #==========================================================================#
    # 2. Mathematical Property: FWHT(FWHT(x)) = N * x
    #==========================================================================#

    @testset "FWHT involution property: FWHT(FWHT(x)) = N*x, n=$n" for n in [8, 10, 12, 14]
        N = 1 << n
        batch = 4

        # Random input
        original = CUDA.randn(ComplexF32, N, batch)
        original_copy = Array(original)

        # Apply FWHT twice
        fwht!(original)
        fwht!(original)

        # Result should be N * original
        result = Array(original)
        for i in 1:batch
            @test result[:, i] ≈ Float32(N) .* original_copy[:, i] rtol=1e-4
        end
    end

    @testset "FWHT with norm involution: normalized FWHT is self-inverse, n=$n" for n in [8, 10, 12, 14]
        N = 1 << n
        batch = 4
        norm = 1f0 / sqrt(Float32(N))

        original = CUDA.randn(ComplexF32, N, batch)
        original_copy = Array(original)

        ext = Base.get_extension(qADV, :qADVCUDAExt)

        # Apply normalized FWHT twice: should return to original
        ext.fwht_with_norm!(original, norm)
        ext.fwht_with_norm!(original, norm)

        result = Array(original)
        for i in 1:batch
            @test result[:, i] ≈ original_copy[:, i] rtol=1e-4
        end
    end

    #==========================================================================#
    # 3. Boundary N Values (FWHT_BLOCK_SIZE = 1024)
    #==========================================================================#

    @testset "Boundary N: n=$n (N=$(1<<n))" for n in [9, 10, 11]
        # n=9:  N=512,  pure block-level (no cross-block)
        # n=10: N=1024, exactly FWHT_BLOCK_SIZE (boundary)
        # n=11: N=2048, first level requiring cross-block
        N = 1 << n
        batch = 4

        data_cpu = randn(ComplexF32, N, batch)
        data_gpu = CuArray(copy(data_cpu))

        fwht!(data_gpu)
        result_gpu = Array(data_gpu)

        for i in 1:batch
            fwht!(view(data_cpu, :, i))
        end

        for i in 1:batch
            @test result_gpu[:, i] ≈ data_cpu[:, i] rtol=1e-5
        end
    end

    #==========================================================================#
    # 4. GPU Single-State Consistency
    #==========================================================================#

    @testset "GPU consistency: batched vs single-state n=$n batch=$batch" for n in [10, 12, 14], batch in [1, 4, 7]
        N = 1 << n

        data_batched = CUDA.randn(ComplexF32, N, batch)
        data_single = [CuArray(Array(data_batched[:, i])) for i in 1:batch]

        fwht!(data_batched)
        for i in 1:batch
            fwht!(data_single[i])
        end

        for i in 1:batch
            @test Array(data_batched[:, i]) ≈ Array(data_single[i]) rtol=1e-5
        end
    end

    @testset "GPU consistency: fwht_with_x_phase_and_norm! n=$n" for n in [10, 12, 14]
        N = 1 << n
        batch = 4
        norm = 1f0 / sqrt(Float32(N))
        factor_x = -0.5f0 * 0.1f0

        data_batched = CUDA.randn(ComplexF32, N, batch)
        data_single = [CuArray(Array(data_batched[:, i])) for i in 1:batch]

        ext = Base.get_extension(qADV, :qADVCUDAExt)
        ext.fwht_with_x_phase_and_norm!(data_batched, factor_x, n, norm)

        for i in 1:batch
            ext.fwht_with_x_phase_and_norm!(data_single[i], factor_x, n, norm)
        end

        for i in 1:batch
            @test Array(data_batched[:, i]) ≈ Array(data_single[i]) rtol=1e-5
        end
    end

    #==========================================================================#
    # 5. Large N (Cross-Block Levels)
    #==========================================================================#

    @testset "Cross-block levels n=$n" for n in [12, 14, 16]
        N = 1 << n
        batch = 3

        data_cpu = randn(ComplexF32, N, batch)
        data_gpu = CuArray(copy(data_cpu))

        fwht!(data_gpu)
        result_gpu = Array(data_gpu)

        for i in 1:batch
            fwht!(view(data_cpu, :, i))
        end

        for i in 1:batch
            @test result_gpu[:, i] ≈ data_cpu[:, i] rtol=1e-5
        end
    end

    #==========================================================================#
    # 6. Batch Size Edge Cases
    #==========================================================================#

    @testset "Batch size edge cases" begin
        n = 10
        N = 1 << n

        # batch = 1 (degenerate)
        data_cpu = randn(ComplexF32, N, 1)
        data_gpu = CuArray(copy(data_cpu))
        fwht!(data_gpu)
        fwht!(view(data_cpu, :, 1))
        @test Array(data_gpu[:, 1]) ≈ data_cpu[:, 1] rtol=1e-5

        # Large batch = 20
        data_cpu = randn(ComplexF32, N, 20)
        data_gpu = CuArray(copy(data_cpu))
        fwht!(data_gpu)
        for i in 1:20
            fwht!(view(data_cpu, :, i))
        end
        for i in 1:20
            @test Array(data_gpu[:, i]) ≈ data_cpu[:, i] rtol=1e-5
        end
    end

    #==========================================================================#
    # 7. Error Handling
    #==========================================================================#

    @testset "Error handling" begin
        @test_throws ErrorException fwht!(CUDA.randn(ComplexF32, 1000, 4))
        @test_throws ErrorException fwht!(CUDA.randn(ComplexF32, 0, 4))
    end

end
