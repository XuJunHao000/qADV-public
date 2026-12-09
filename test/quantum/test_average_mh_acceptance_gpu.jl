# test_average_mh_acceptance_gpu.jl
# Tests for GPU-accelerated average MH acceptance rate computation.
#
# Run on lab workstation with GPU:
#   julia -e 'using CUDA; using qADV; include("test/quantum/test_average_mh_acceptance_gpu.jl")'

using Test
using CUDA
using qADV
using Random
using Statistics

@testset "GPU MH Acceptance Rate" begin

    #===========================================================================#
    # Test 1: CPU/GPU consistency for various n
    #===========================================================================#
    @testset "CPU/GPU consistency" begin
        for n in [10, 14, 16]
            N = 1 << n
            n_valid = N ÷ 2

            # Generate random energy landscape
            Random.seed!(42 + n)
            Ez = randn(Float32, N)

            # Create normalized quantum state
            state = randn(ComplexF64, N)  # Use Float64 for CPU reference
            state ./= sqrt(sum(abs2, state))

            # Upload to GPU (convert to Float32 for GPU)
            Ez_gpu = CuArray(Ez)
            state_gpu = CuArray(ComplexF32.(state))

            # Test multiple init_idx values
            for init_idx in [0, 100, n_valid - 1]
                cpu_metrics = compute_metrics_from_state(state, Float64.(Ez), init_idx, n_valid, 1.0)
                gpu_metrics = compute_mh_metrics_gpu(state_gpu, Ez_gpu, init_idx, n_valid, 1.0)

                @test gpu_metrics.self_proposal_prob ≈ cpu_metrics.self_proposal_prob rtol=1e-5
                @test gpu_metrics.accept_rate_excluding_self ≈ cpu_metrics.accept_rate_excluding_self rtol=1e-4
                @test gpu_metrics.jump_prob ≈ cpu_metrics.jump_prob rtol=1e-5
                @test gpu_metrics.effective_accept_rate ≈ cpu_metrics.effective_accept_rate rtol=1e-4
            end

            println("  n=$n (N=$(N), n_valid=$n_valid): CPU/GPU match ✓")
        end
    end

    #===========================================================================#
    # Test 2: Different beta values
    #===========================================================================#
    @testset "Various beta values" begin
        n = 14
        N = 1 << n
        n_valid = N ÷ 2

        Random.seed!(123)
        Ez = randn(Float32, N)
        state = randn(ComplexF64, N)  # Float64 for CPU
        state ./= sqrt(sum(abs2, state))

        Ez_gpu = CuArray(Ez)
        state_gpu = CuArray(ComplexF32.(state))
        init_idx = 0

        for beta in [0.1, 1.0, 10.0, 100.0]
            cpu_metrics = compute_metrics_from_state(state, Float64.(Ez), init_idx, n_valid, beta)
            gpu_metrics = compute_mh_metrics_gpu(state_gpu, Ez_gpu, init_idx, n_valid, beta)

            @test gpu_metrics.effective_accept_rate ≈ cpu_metrics.effective_accept_rate rtol=1e-4
            println("  beta=$beta: effective_accept_rate=$(round(gpu_metrics.effective_accept_rate, digits=4)) ✓")
        end
    end

    #===========================================================================#
    # Test 3: Edge case - self_prob very high (almost no jump)
    #===========================================================================#
    @testset "Edge case: high self-proposal" begin
        n = 10
        N = 1 << n

        # State concentrated on init_idx
        state = zeros(ComplexF32, N)
        state[1] = 1.0f0 - 1f-6  # Almost all probability at index 0
        state[2:end] .= sqrt(1f-6 / (N - 1))
        state ./= sqrt(sum(abs2, state))

        Ez = randn(Float32, N)
        Ez_gpu = CuArray(Ez)
        state_gpu = CuArray(state)

        metrics = compute_mh_metrics_gpu(state_gpu, Ez_gpu, 0, N, 1.0)

        @test metrics.self_proposal_prob > 0.99
        @test metrics.jump_prob < 0.01
        println("  High self-proposal: self_prob=$(round(metrics.self_proposal_prob, digits=6)) ✓")
    end

    #===========================================================================#
    # Test 4: Zero allocation with pre-allocated buffer
    #===========================================================================#
    @testset "Zero allocation with pre-allocated buffer" begin
        n = 16
        N = 1 << n

        state_gpu = CUDA.randn(ComplexF32, N)
        state_gpu ./= sqrt(sum(abs2, state_gpu))
        Ez_gpu = CUDA.randn(Float32, N)

        # Pre-allocate result buffer
        result_buf = CUDA.zeros(Float64, 1)

        # Warmup
        compute_mh_metrics_gpu(state_gpu, Ez_gpu, 0, N, 1.0; result_buf=result_buf)
        CUDA.synchronize()

        # Measure memory
        GC.gc(); CUDA.reclaim()
        mem_before = CUDA.available_memory()

        for _ in 1:100
            compute_mh_metrics_gpu(state_gpu, Ez_gpu, 0, N, 1.0; result_buf=result_buf)
        end
        CUDA.synchronize()

        GC.gc(); CUDA.reclaim()
        mem_after = CUDA.available_memory()

        mem_delta = abs(Int(mem_after) - Int(mem_before))
        @test mem_delta < 1_000_000  # < 1MB tolerance

        println("  Memory delta: $(mem_delta ÷ 1024) KB (should be < 1000 KB) ✓")
    end

    #===========================================================================#
    # Test 5: Batch version
    #===========================================================================#
    @testset "Batch version" begin
        n = 14
        N = 1 << n
        n_valid = N ÷ 2
        batch_size = 4

        Random.seed!(456)
        Ez = randn(Float32, N)
        Ez_gpu = CuArray(Ez)

        # Create batch of states
        states = randn(ComplexF32, N, batch_size)
        for i in 1:batch_size
            states[:, i] ./= sqrt(sum(abs2, @view states[:, i]))
        end
        states_gpu = CuArray(states)

        init_indices = [0, 50, 100, 150]
        result_buf = CUDA.zeros(Float64, 1)

        # Compute batch
        metrics_batch = compute_mh_metrics_batch_gpu(states_gpu, Ez_gpu, init_indices, n_valid, 1.0; result_buf=result_buf)

        @test length(metrics_batch) == batch_size

        # Verify against individual calls
        for i in 1:batch_size
            state_col = @view states_gpu[:, i]
            metrics_single = compute_mh_metrics_gpu(state_col, Ez_gpu, init_indices[i], n_valid, 1.0)

            @test metrics_batch[i].self_proposal_prob ≈ metrics_single.self_proposal_prob rtol=1e-6
            @test metrics_batch[i].effective_accept_rate ≈ metrics_single.effective_accept_rate rtol=1e-6
        end

        println("  Batch version (batch=$batch_size): matches individual calls ✓")
    end

    #===========================================================================#
    # Test 6: Float64 state (if supported)
    #===========================================================================#
    @testset "Float64 precision" begin
        n = 12
        N = 1 << n
        n_valid = N ÷ 2

        Random.seed!(789)
        Ez = randn(Float64, N)
        state = randn(ComplexF64, N)
        state ./= sqrt(sum(abs2, state))

        Ez_gpu = CuArray(Ez)
        state_gpu = CuArray(state)

        cpu_metrics = compute_metrics_from_state(state, Ez, 0, n_valid, 1.0)
        gpu_metrics = compute_mh_metrics_gpu(state_gpu, Ez_gpu, 0, n_valid, 1.0)

        # Float64 should give higher precision
        @test gpu_metrics.effective_accept_rate ≈ cpu_metrics.effective_accept_rate rtol=1e-10
        println("  Float64 precision: rtol=1e-10 ✓")
    end

end

println("\n=== All GPU MH Acceptance tests passed! ===")
