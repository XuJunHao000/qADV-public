# test_exact_trotter_preupload_gpu.jl
# Test pre-uploaded CuVector{T} constructor for GPUExactTrotterEvolution
#
# Key insight: The two constructors compute alpha differently when alpha < 0:
# - CPU constructor: Float64 accumulation (high precision)
# - GPU constructor: T-precision GPU reduction (e.g., Float32)
#
# For fair comparison, we either:
# 1. Pass identical alpha explicitly, OR
# 2. Test auto-alpha separately, acknowledging precision differences

using Test
using CUDA
using qADV

const CUDAExt = Base.get_extension(qADV, :qADVCUDAExt)
const GPUTrotter = CUDAExt.GPUExactTrotterEvolution

"""Compute alpha in Float64 on CPU for reproducible results."""
function compute_alpha_f64(Ez::AbstractVector, n_qubits::Int)
    N = 1 << n_qubits
    norm_prob = sqrt(sum(abs2, Float64.(Ez)))
    norm_mix = sqrt(Float64(n_qubits * N))
    norm_prob > 1e-9 ? norm_mix / norm_prob : 1.0
end

@testset "GPUExactTrotterEvolution Pre-upload" begin

    @testset "Identical alpha → identical results" begin
        # When passing the same alpha, both constructors should produce identical results
        n_qubits = 14
        N = 1 << n_qubits
        Ez = randn(Float64, N)
        gamma, dt = 0.5, 0.1
        trotter_steps = 10

        # Compute alpha on CPU in Float64
        alpha = compute_alpha_f64(Ez, n_qubits)

        # CPU constructor with explicit alpha
        te_cpu = GPUTrotter(n_qubits, Ez; gamma=gamma, dt=dt, alpha=alpha)

        # GPU constructor with same alpha
        Ez_gpu = CuArray(Float32.(Ez))
        te_gpu = GPUTrotter(n_qubits, Ez_gpu; gamma=gamma, dt=dt, alpha=alpha)

        # Alpha should be identical (stored as Float32)
        @test te_cpu.alpha == te_gpu.alpha

        # Evolution results should be identical
        state_cpu = qADV.evolve(te_cpu, 0; trotter_steps=trotter_steps)
        state_gpu = qADV.evolve(te_gpu, 0; trotter_steps=trotter_steps)

        @test Array(state_cpu) ≈ Array(state_gpu) rtol=1e-6
    end

    @testset "Auto-alpha precision difference" begin
        # Document that auto-alpha differs between constructors
        n_qubits = 14
        N = 1 << n_qubits
        Ez = randn(Float64, N)
        gamma, dt = 0.5, 0.1

        # CPU constructor: auto-alpha in Float64
        te_cpu = GPUTrotter(n_qubits, Ez; gamma=gamma, dt=dt)

        # GPU constructor: auto-alpha in Float32 GPU reduction
        Ez_gpu = CuArray(Float32.(Ez))
        te_gpu = GPUTrotter(n_qubits, Ez_gpu; gamma=gamma, dt=dt)

        # Alpha values may differ slightly due to precision
        # This is expected behavior, not a bug
        alpha_diff = abs(Float64(te_cpu.alpha) - Float64(te_gpu.alpha))
        @test alpha_diff < 1e-3  # Should be small but not zero

        # Results still approximately equal (small n_qubits)
        state_cpu = qADV.evolve(te_cpu, 0; trotter_steps=10)
        state_gpu = qADV.evolve(te_gpu, 0; trotter_steps=10)
        @test Array(state_cpu) ≈ Array(state_gpu) rtol=1e-4
    end

    @testset "Pre-upload reuse with explicit alpha" begin
        n_qubits = 12
        N = 1 << n_qubits
        Ez = randn(Float64, N)
        Ez_gpu = CuArray(Float32.(Ez))
        alpha = compute_alpha_f64(Ez, n_qubits)

        # Create multiple engines from same pre-uploaded Ez
        te_a = GPUTrotter(n_qubits, Ez_gpu; gamma=0.3, dt=0.1, alpha=alpha)
        te_b = GPUTrotter(n_qubits, Ez_gpu; gamma=0.7, dt=0.05, alpha=alpha)

        # Both should work correctly
        state_a = qADV.evolve(te_a, 0; trotter_steps=5)
        state_b = qADV.evolve(te_b, 0; trotter_steps=5)

        # States should differ (different gamma/dt)
        @test !isapprox(Array(state_a), Array(state_b); rtol=1e-3)

        # Each should match CPU constructor with same parameters
        te_a_cpu = GPUTrotter(n_qubits, Ez; gamma=0.3, dt=0.1, alpha=alpha)
        state_a_cpu = qADV.evolve(te_a_cpu, 0; trotter_steps=5)
        @test Array(state_a) ≈ Array(state_a_cpu) rtol=1e-6
    end

    @testset "Length validation" begin
        n_qubits = 10
        Ez_wrong = CuArray(randn(Float32, 512))  # Wrong size (should be 1024)

        @test_throws ErrorException GPUTrotter(n_qubits, Ez_wrong; gamma=0.5, dt=0.1)
    end

    @testset "Edge case: Ez all zeros" begin
        # When Ez ≈ 0, alpha should fallback to 1.0
        n_qubits = 10
        N = 1 << n_qubits
        Ez_zeros = zeros(Float32, N)
        Ez_gpu = CuArray(Ez_zeros)

        te = GPUTrotter(n_qubits, Ez_gpu; gamma=0.5, dt=0.1)
        @test te.alpha ≈ 1.0f0

        # Should still evolve without error
        state = qADV.evolve(te, 0; trotter_steps=5)
        @test sum(abs2, state) ≈ 1.0 rtol=1e-5  # Normalization preserved
    end

    @testset "Edge case: n_qubits = 1" begin
        n_qubits = 1
        Ez = randn(Float64, 2)
        Ez_gpu = CuArray(Float32.(Ez))
        alpha = compute_alpha_f64(Ez, n_qubits)

        te_cpu = GPUTrotter(n_qubits, Ez; alpha=alpha, gamma=0.5, dt=0.1)
        te_gpu = GPUTrotter(n_qubits, Ez_gpu; alpha=alpha, gamma=0.5, dt=0.1)

        state_cpu = qADV.evolve(te_cpu, 0; trotter_steps=5)
        state_gpu = qADV.evolve(te_gpu, 0; trotter_steps=5)

        @test Array(state_cpu) ≈ Array(state_gpu) rtol=1e-6
    end

    @testset "Float64 precision consistency" begin
        n_qubits = 10
        N = 1 << n_qubits
        Ez = randn(Float64, N)
        alpha = compute_alpha_f64(Ez, n_qubits)

        # CPU constructor with Float64 precision
        te_cpu = GPUTrotter(n_qubits, Ez; gamma=0.5, dt=0.1, alpha=alpha, precision=Float64)

        # GPU constructor with Float64 CuVector
        Ez_gpu_f64 = CuArray(Float64.(Ez))
        te_gpu = GPUTrotter(n_qubits, Ez_gpu_f64; gamma=0.5, dt=0.1, alpha=alpha)

        # Type check
        @test eltype(te_cpu.phase_z_half) == Complex{Float64}
        @test eltype(te_gpu.phase_z_half) == Complex{Float64}

        # Results should be identical
        state_cpu = qADV.evolve(te_cpu, 0; trotter_steps=5)
        state_gpu = qADV.evolve(te_gpu, 0; trotter_steps=5)

        @test Array(state_cpu) ≈ Array(state_gpu) rtol=1e-10
    end

end

println("All pre-upload tests passed!")
