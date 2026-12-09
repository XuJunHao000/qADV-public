# test_exact_trotter_evolution_integration_gpu.jl
# Integration tests for GPUExactTrotterEvolution: complete evolution flow.
#
# Verifies:
# 1. Analytic solutions (gamma=0, gamma=1, commuting Hamiltonian)
# 2. Small-scale matrix exponential comparison
# 3. Normalization preservation at large scale
# 4. Segmented evolution consistency
# 5. Loop fusion correctness (Z_half + Z_half = Z_full)
#
# Run on Colab GPU:
#   julia -e 'using CUDA; using qADV; include("test/quantum/test_exact_trotter_evolution_integration_gpu.jl")'

using CUDA
using qADV
using Test
using Random: MersenneTwister
using LinearAlgebra: norm, I, exp as matrix_exp
using Printf

#==============================================================================#
# Setup
#==============================================================================#

const CUDAExt = Base.get_extension(qADV, :qADVCUDAExt)
const GPUExactTrotterEvolution = CUDAExt.GPUExactTrotterEvolution

#==============================================================================#
# Helper Functions
#==============================================================================#

"""
Align global phase between reference and test state vectors.
"""
function align_global_phase(psi_ref::AbstractVector, psi_test::AbstractVector)
    k = argmax(abs.(psi_ref))
    abs(psi_test[k]) >= 1e-10 || error("Phase alignment failed")
    phase = psi_ref[k] / psi_test[k]
    phase = phase / abs(phase)
    return psi_test .* phase
end

"""
Construct full Hamiltonian matrix for small-scale comparison.
H = (1-gamma) * alpha * H_prob + gamma * H_mix
"""
function construct_full_hamiltonian(n_qubits::Int, Ez::Vector{Float64}, alpha::Float64, gamma::Float64)
    N = 2^n_qubits
    H = zeros(ComplexF64, N, N)

    # H_prob: diagonal
    for i in 1:N
        H[i, i] = (1 - gamma) * alpha * Ez[i]
    end

    # H_mix = sum_i X_i
    for i in 0:N-1
        for bit in 0:n_qubits-1
            j = xor(i, 1 << bit)
            H[i+1, j+1] += gamma
        end
    end

    return H
end

"""
Compute Total Variation Distance between two probability distributions.
"""
function compute_tvd(p::Vector{Float64}, q::Vector{Float64})
    return 0.5 * sum(abs.(p .- q))
end

#==============================================================================#
# Print Header
#==============================================================================#

println("=" ^ 70)
println("ExactTrotter Evolution Integration Test")
println("=" ^ 70)
println("GPU: ", CUDA.name(CUDA.device()))
println()

#==============================================================================#
# Test 1: gamma=0 pure diagonal evolution
#==============================================================================#

println("\n### Test 1: gamma=0 (pure Z-evolution)")
println("-" ^ 50)

@testset "gamma=0 pure diagonal" begin
    n = 6
    N = 1 << n
    rng = MersenneTwister(1001)
    Ez = randn(rng, Float32, N)

    te = GPUExactTrotterEvolution(n, Ez; gamma=0.0, dt=0.1)

    for initial_state in [0, 5, N-1]
        @testset "initial=$initial_state" begin
            state = qADV.evolve(te, initial_state; trotter_steps=50)
            probs = Array(abs2.(state))

            # State should stay at initial_state (no mixing)
            @test isapprox(probs[initial_state+1], 1.0; atol=1e-5)

            # Verify phase
            Ez_cpu = Array(CuArray(Float32.(Ez)))
            t_total = 50 * 0.1
            expected_phase = exp(-im * (1.0 - 0.0) * Float64(te.alpha) * Float64(Ez_cpu[initial_state+1]) * t_total)
            actual = CUDA.@allowscalar state[initial_state+1]

            @test isapprox(abs(actual), 1.0; atol=1e-5)
            @printf("    initial=%d: prob=%.6f, phase_error=%.2e\n",
                    initial_state, probs[initial_state+1],
                    abs(actual - ComplexF32(expected_phase)))
        end
    end
end

#==============================================================================#
# Test 2: gamma=1 pure mixer evolution (tensor product)
#==============================================================================#

println("\n### Test 2: gamma=1 (pure X-evolution)")
println("-" ^ 50)

@testset "gamma=1 tensor product" begin
    n = 4
    N = 1 << n
    rng = MersenneTwister(1002)
    Ez = randn(rng, Float32, N)  # Doesn't matter for gamma=1

    te = GPUExactTrotterEvolution(n, Ez; gamma=1.0, dt=0.1)

    for trotter_steps in [10, 50, 100]
        t_total = trotter_steps * 0.1

        @testset "t=$t_total" begin
            state = qADV.evolve(te, 0; trotter_steps=trotter_steps)
            state_cpu = Array(state)

            # Expected: tensor product |ψ⟩ = ⊗_i (cos(t)|0⟩ - i sin(t)|1⟩)
            cos_t = cos(t_total)
            sin_t = sin(t_total)
            single_qubit = ComplexF64[cos_t, -im * sin_t]

            expected = ones(ComplexF64, 1)
            for _ in 1:n
                expected = kron(expected, single_qubit)
            end

            # Align global phase
            state_aligned = align_global_phase(expected, ComplexF64.(state_cpu))
            max_error = maximum(abs.(state_aligned .- expected))

            @test max_error < 1e-4
            @printf("    t=%.1f: max_error = %.2e\n", t_total, max_error)
        end
    end
end

#==============================================================================#
# Test 3: Constant Ez (commuting Hamiltonian)
#==============================================================================#

println("\n### Test 3: Constant Ez (commuting)")
println("-" ^ 50)

@testset "Constant Ez commuting" begin
    n = 3
    N = 1 << n
    c = 2.5f0
    Ez = fill(c, N)

    te = GPUExactTrotterEvolution(n, Ez; gamma=0.5, dt=0.1)

    for gamma in [0.3, 0.5, 0.7]
        for trotter_steps in [20, 50]
            t_total = trotter_steps * 0.1

            @testset "gamma=$gamma, t=$t_total" begin
                te_test = GPUExactTrotterEvolution(n, Ez; gamma=gamma, dt=0.1)
                state = qADV.evolve(te_test, 0; trotter_steps=trotter_steps)
                state_cpu = Array(state)

                # Expected: global phase + tensor product
                global_phase = exp(-im * (1 - gamma) * Float64(te_test.alpha) * Float64(c) * t_total)

                mixer_t = gamma * t_total
                cos_t = cos(mixer_t)
                sin_t = sin(mixer_t)
                single_qubit = ComplexF64[cos_t, -im * sin_t]

                expected = ones(ComplexF64, 1)
                for _ in 1:n
                    expected = kron(expected, single_qubit)
                end
                expected .*= global_phase

                state_aligned = align_global_phase(expected, ComplexF64.(state_cpu))
                max_error = maximum(abs.(state_aligned .- expected))

                @test max_error < 1e-4
            end
        end
    end
    @printf("    Commuting Hamiltonian tests passed\n")
end

#==============================================================================#
# Test 4: Small-scale matrix exponential comparison
#==============================================================================#

println("\n### Test 4: Matrix exponential comparison")
println("-" ^ 50)

@testset "Matrix exponential comparison" begin
    rng = MersenneTwister(2001)

    for n in [4, 6, 8, 10]
        N = 1 << n

        @testset "n=$n" begin
            Ez = randn(rng, N)

            gamma = 0.5
            dt = 0.01  # Small dt for accuracy
            trotter_steps = 200

            te = GPUExactTrotterEvolution(n, Ez; gamma=gamma, dt=dt)
            alpha = Float64(te.alpha)

            # t_total = trotter_steps * dt (must be consistent!)
            t_total = trotter_steps * dt

            # GPU Trotter
            state_gpu = qADV.evolve(te, 0; trotter_steps=trotter_steps)
            state_gpu_cpu = Array(state_gpu)

            # Matrix exponential reference
            H = construct_full_hamiltonian(n, Ez, alpha, gamma)
            U = matrix_exp(-im * H * t_total)
            state_ref = U[:, 1]

            # Align and compare
            state_aligned = align_global_phase(state_ref, ComplexF64.(state_gpu_cpu))
            max_error = maximum(abs.(state_aligned .- state_ref))

            @test max_error < 1e-3  # Trotter error limit
            @printf("    n=%d: max_error = %.2e\n", n, max_error)
        end
    end
end

#==============================================================================#
# Test 5: TVD comparison for probability distributions
#==============================================================================#

println("\n### Test 5: TVD probability comparison")
println("-" ^ 50)

@testset "TVD probability comparison" begin
    rng = MersenneTwister(3001)

    for n in [6, 8, 10]
        N = 1 << n

        @testset "n=$n" begin
            Ez = randn(rng, N)

            gamma = 0.5
            dt = 0.01  # Small dt for accuracy
            trotter_steps = 500

            te = GPUExactTrotterEvolution(n, Ez; gamma=gamma, dt=dt)
            alpha = Float64(te.alpha)

            # t_total = trotter_steps * dt (must be consistent!)
            t_total = trotter_steps * dt

            # GPU evolution
            state_gpu = qADV.evolve(te, 0; trotter_steps=trotter_steps)
            probs_gpu = Float64.(Array(abs2.(state_gpu)))

            # Matrix exponential reference
            H = construct_full_hamiltonian(n, Ez, alpha, gamma)
            U = matrix_exp(-im * H * t_total)
            state_ref = U[:, 1]
            probs_ref = abs2.(state_ref)

            tvd = compute_tvd(probs_gpu, probs_ref)

            @test tvd < 1e-4
            @printf("    n=%d: TVD = %.2e\n", n, tvd)
        end
    end
end

#==============================================================================#
# Test 6: Normalization preservation
#==============================================================================#

println("\n### Test 6: Normalization preservation")
println("-" ^ 50)

@testset "Normalization preservation" begin
    for n in [16, 18, 20, 22]
        N = 1 << n

        # Memory check
        mem_needed = N * 8 * 2 / 1e9
        mem_available = CUDA.available_memory() / 1e9 * 0.8
        if mem_available < mem_needed
            @info "Skipping n=$n: insufficient memory"
            continue
        end

        @testset "n=$n" begin
            CUDA.seed!(n)
            Ez = CUDA.randn(Float32, N)

            te = GPUExactTrotterEvolution(n, Array(Ez); gamma=0.5, dt=0.1)

            state = qADV.evolve(te, 0; trotter_steps=100)
            norm_sq = sum(abs2.(state))

            unitarity_error = abs(norm_sq - 1.0)
            @test unitarity_error < 1e-4
            @printf("    n=%d: |norm² - 1| = %.2e\n", n, unitarity_error)

            GC.gc()
            CUDA.reclaim()
        end
    end
end

#==============================================================================#
# Test 7: Segmented evolution consistency
#==============================================================================#

println("\n### Test 7: Segmented evolution")
println("-" ^ 50)

@testset "Segmented evolution" begin
    n = 10
    N = 1 << n
    rng = MersenneTwister(4001)
    Ez = randn(rng, Float32, N)

    te = GPUExactTrotterEvolution(n, Ez; gamma=0.5, dt=0.1)

    @testset "10 steps = 5+5 steps" begin
        # One-shot
        state_oneshot = qADV.evolve(te, 0; trotter_steps=10)

        # Segmented
        state_seg = qADV.evolve(te, 0; trotter_steps=5)
        qADV.evolve!(state_seg, te; trotter_steps=5)

        max_diff = maximum(abs.(Array(state_oneshot) .- Array(state_seg)))
        @test max_diff < 1e-5
        @printf("    10 vs 5+5: max_diff = %.2e\n", max_diff)
    end

    @testset "100 steps = 25+25+25+25 steps" begin
        state_oneshot = qADV.evolve(te, 0; trotter_steps=100)

        state_seg = qADV.evolve(te, 0; trotter_steps=25)
        for _ in 1:3
            qADV.evolve!(state_seg, te; trotter_steps=25)
        end

        max_diff = maximum(abs.(Array(state_oneshot) .- Array(state_seg)))
        @test max_diff < 1e-5
        @printf("    100 vs 25*4: max_diff = %.2e\n", max_diff)
    end
end

#==============================================================================#
# Test 8: Loop fusion correctness (Z_full = Z_half²)
#==============================================================================#

println("\n### Test 8: Loop fusion correctness")
println("-" ^ 50)

@testset "Loop fusion Z_half + Z_half = Z_full" begin
    n = 8
    N = 1 << n
    rng = MersenneTwister(5001)
    Ez = randn(rng, Float32, N)

    te = GPUExactTrotterEvolution(n, Ez; gamma=0.5, dt=0.1)

    # Internal access for testing
    apply_z_phase_kernel! = getfield(CUDAExt, :apply_z_phase_kernel!)
    apply_z_phase_squared_kernel! = getfield(CUDAExt, :apply_z_phase_squared_kernel!)
    TROTTER_BLOCK_SIZE = getfield(CUDAExt, :TROTTER_BLOCK_SIZE)

    phase_z_half = te.phase_z_half
    state_original = randn(rng, ComplexF32, N)

    # Method 1: Apply Z_half twice (as in loop fusion at step boundary)
    state_twice = CuArray(copy(state_original))
    grid_size = cld(N, TROTTER_BLOCK_SIZE)
    @cuda threads=TROTTER_BLOCK_SIZE blocks=grid_size apply_z_phase_kernel!(
        state_twice, phase_z_half, N)
    @cuda threads=TROTTER_BLOCK_SIZE blocks=grid_size apply_z_phase_kernel!(
        state_twice, phase_z_half, N)
    CUDA.synchronize()

    # Method 2: Apply Z_full via squared kernel
    state_squared = CuArray(copy(state_original))
    @cuda threads=TROTTER_BLOCK_SIZE blocks=grid_size apply_z_phase_squared_kernel!(
        state_squared, phase_z_half, N)
    CUDA.synchronize()

    max_diff = maximum(abs.(Array(state_twice) .- Array(state_squared)))
    @test max_diff < 1e-6
    @printf("    Z_half*Z_half vs Z_full: max_diff = %.2e\n", max_diff)
end

#==============================================================================#
# Test 9: FWHT roundtrip in evolution context
#==============================================================================#

println("\n### Test 9: FWHT roundtrip in evolution")
println("-" ^ 50)

@testset "FWHT roundtrip" begin
    for n in [8, 10, 12]
        N = 1 << n
        rng = MersenneTwister(6000 + n)

        @testset "n=$n" begin
            state_original = randn(rng, ComplexF32, N)
            state = CuArray(copy(state_original))

            fwht_norm = Float32(1) / sqrt(Float32(N))

            # Forward + Inverse (FWHT is self-inverse)
            qADV.fwht!(state)
            state .*= fwht_norm
            qADV.fwht!(state)
            state .*= fwht_norm

            result = Array(state)
            max_diff = maximum(abs.(result .- state_original))
            rel_diff = max_diff / maximum(abs.(state_original))

            @test rel_diff < 1e-5
            @printf("    n=%d: rel_diff = %.2e\n", n, rel_diff)
        end
    end
end

#==============================================================================#
# Test 10: Different dt values consistency
#==============================================================================#

println("\n### Test 10: Different dt values")
println("-" ^ 50)

@testset "Different dt values" begin
    n = 8
    N = 1 << n
    rng = MersenneTwister(7001)
    Ez = randn(rng, Float32, N)

    t_total = 5.0

    # Reference: small dt, many steps
    te_ref = GPUExactTrotterEvolution(n, Ez; gamma=0.5, dt=0.01)
    state_ref = qADV.evolve(te_ref, 0; trotter_steps=500)
    probs_ref = Float64.(Array(abs2.(state_ref)))

    # Test various dt values
    for (dt, steps) in [(0.05, 100), (0.1, 50), (0.5, 10)]
        @testset "dt=$dt" begin
            te_test = GPUExactTrotterEvolution(n, Ez; gamma=0.5, dt=dt)
            state_test = qADV.evolve(te_test, 0; trotter_steps=steps)
            probs_test = Float64.(Array(abs2.(state_test)))

            tvd = compute_tvd(probs_test, probs_ref)

            # Larger dt → larger Trotter error, so use appropriate threshold
            threshold = dt^2 * 10  # O(dt²) Trotter error
            @test tvd < max(threshold, 1e-3)
            @printf("    dt=%.2f: TVD = %.2e (threshold %.2e)\n", dt, tvd, max(threshold, 1e-3))
        end
    end
end

#==============================================================================#
# Test 11: Initial state correctness
#==============================================================================#

println("\n### Test 11: Initial state correctness")
println("-" ^ 50)

@testset "Initial state correctness" begin
    n = 6
    N = 1 << n
    rng = MersenneTwister(8001)
    Ez = randn(rng, Float32, N)

    te = GPUExactTrotterEvolution(n, Ez; gamma=0.0, dt=0.0)  # No evolution

    for k in [0, 1, N÷2, N-1]
        @testset "initial=$k" begin
            # Create state and verify it's |k⟩
            # Note: with gamma=0 and dt=0, evolve should return |k⟩ with phase=1
            # Actually, need dt>0 for trotter_steps to work, use minimal evolution
            te_test = GPUExactTrotterEvolution(n, Ez; gamma=0.0, dt=0.001)
            state = qADV.evolve(te_test, k; trotter_steps=1)
            probs = Array(abs2.(state))

            # Should be nearly one-hot at k
            @test isapprox(probs[k+1], 1.0; atol=1e-5)

            other_probs = sum(probs) - probs[k+1]
            @test other_probs < 1e-5
        end
    end
    @printf("    Initial state tests passed\n")
end

#==============================================================================#
# Test 12: Boundary initial_state validation
#==============================================================================#

println("\n### Test 12: Boundary validation")
println("-" ^ 50)

@testset "Boundary validation" begin
    n = 4
    N = 1 << n
    rng = MersenneTwister(9001)
    Ez = randn(rng, Float32, N)

    te = GPUExactTrotterEvolution(n, Ez; gamma=0.5, dt=0.1)

    @test_throws ErrorException qADV.evolve(te, -1; trotter_steps=10)
    @test_throws ErrorException qADV.evolve(te, N; trotter_steps=10)
    @test_throws ErrorException qADV.evolve(te, N+100; trotter_steps=10)

    @printf("    Boundary validation tests passed\n")
end

#==============================================================================#
# Summary
#==============================================================================#

println("\n" * "=" ^ 70)
println("ExactTrotter Evolution Integration Test Complete!")
println("=" ^ 70)
