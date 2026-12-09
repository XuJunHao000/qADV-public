# test/test_exact_trotter_gpu_full.jl
# Comprehensive GPU tests for ExactTrotter module
# Based on docs/ExactTrotter_CPU_GPU_test_design.md
#
# Tests cover all 9 components (G0-G8):
# - G0: GPUExactTrotterEvolution constructor
# - G1: apply_z_phase_kernel!
# - G2: apply_x_phase_kernel!
# - G3: qADV.evolve! (GPU Trotter main evolution)
# - G4: qADV.evolve (initial state + evolve!)
# - G5: compute_alpha_gpu
# - G6: block_sum_kernel!
# - G7: inblock_sample_kernel!
# - G8: qADV.sample (two-stage sampling)
#
# Run on Colab GPU:
#   julia -e 'using CUDA; using qADV; include("test/quantum/test_exact_trotter_gpu_full.jl")'

using CUDA
using qADV
using Test
using JSON
using Random: MersenneTwister
using LinearAlgebra: norm, exp as matrix_exp
using Distributions: Chisq, cdf
using Printf

#==============================================================================#
# Setup: Access Extension Module and Internal Functions
#==============================================================================#

const CUDAExt = Base.get_extension(QBridge, :QBridgeCUDAExt)
const GPUExactTrotterEvolution = CUDAExt.GPUExactTrotterEvolution

# Access internal kernel functions for white-box testing
const apply_z_phase_kernel! = getfield(CUDAExt, :apply_z_phase_kernel!)
const apply_x_phase_kernel! = getfield(CUDAExt, :apply_x_phase_kernel!)
const block_sum_kernel! = getfield(CUDAExt, :block_sum_kernel!)
const inblock_sample_kernel! = getfield(CUDAExt, :inblock_sample_kernel!)
const compute_alpha_gpu = getfield(CUDAExt, :compute_alpha_gpu)
const TROTTER_BLOCK_SIZE = getfield(CUDAExt, :TROTTER_BLOCK_SIZE)
const SAMPLING_BLOCK_SIZE = getfield(CUDAExt, :SAMPLING_BLOCK_SIZE)
const SAMPLING_THREADS = getfield(CUDAExt, :SAMPLING_THREADS)

#==============================================================================#
# Helper Functions
#==============================================================================#

"""
Align global phase between reference and test state vectors.
Returns aligned test vector such that it matches reference up to numerical error.
Throws error if alignment point has near-zero amplitude (indicates problem).
"""
function align_global_phase(psi_ref::AbstractVector, psi_test::AbstractVector)
    k = argmax(abs.(psi_ref))
    abs(psi_test[k]) >= 1e-10 || error("Phase alignment failed: test amplitude at max-ref index is near-zero ($(abs(psi_test[k]))). This indicates a fundamental mismatch, not a phase difference.")
    phase = psi_ref[k] / psi_test[k]
    phase = phase / abs(phase)  # Normalize to unit phase
    return psi_test .* phase
end

"""
Construct full Hamiltonian matrix for small-scale exact comparison.
H = (1-gamma) * alpha * H_prob + gamma * H_mix
"""
function construct_full_hamiltonian(n_qubits::Int, Ez::Vector{Float64}, alpha::Float64, gamma::Float64)
    N = 2^n_qubits
    H = zeros(ComplexF64, N, N)

    # H_prob: diagonal in Z-basis
    for i in 1:N
        H[i, i] = (1 - gamma) * alpha * Ez[i]
    end

    # H_mix = sum_i X_i: off-diagonal via bit flip
    for i in 0:N-1
        for bit in 0:n_qubits-1
            j = xor(i, 1 << bit)
            H[i+1, j+1] += gamma
        end
    end

    return H
end

"""
Chi-squared goodness-of-fit test for sampling distribution.
Returns (chi2_statistic, p_value).
Throws error if insufficient valid bins (< 10 bins with expected >= 5).
"""
function chi_squared_test(samples::Vector{Int}, probs::Vector{Float64})
    N = length(probs)
    n_samples = length(samples)

    observed = zeros(Int, N)
    for s in samples
        observed[s+1] += 1
    end
    expected = probs .* n_samples

    # Filter bins with expected >= 5 (chi-squared assumption)
    valid = expected .>= 5
    n_valid = sum(valid)

    # Strict: error if insufficient valid bins instead of soft skip
    n_valid >= 10 || error("Chi-squared test requires >= 10 valid bins (expected >= 5), got $n_valid. Increase n_samples or use a more spread distribution.")

    chi2 = sum((observed[valid] .- expected[valid]).^2 ./ expected[valid])
    df = n_valid - 1
    p_value = 1 - cdf(Chisq(df), chi2)

    return chi2, p_value
end

"""
Compute Total Variation Distance between two probability distributions.
TVD = (1/2) * Σ|p_i - q_i|
"""
function compute_tvd_exact(probs_gpu::Vector{Float64}, probs_ref::Vector{Float64})
    length(probs_gpu) == length(probs_ref) || error("Distribution length mismatch")
    return 0.5 * sum(abs.(probs_gpu .- probs_ref))
end

#==============================================================================#
# Print Header
#==============================================================================#

println("=" ^ 70)
println("ExactTrotter GPU Comprehensive Test")
println("Based on docs/ExactTrotter_CPU_GPU_test_design.md")
println("=" ^ 70)
println("GPU: ", CUDA.name(CUDA.device()))
println("Memory: ", round(CUDA.total_memory() / 1e9, digits=2), " GB")
println()

#==============================================================================#
# Section 1: G0 Constructor Tests
#==============================================================================#

println("\n### Section 1: G0 Constructor Tests")
println("-" ^ 50)

@testset "G0: GPUExactTrotterEvolution Constructor" begin

    @testset "Test 0.1: Ez length validation" begin
        n = 4
        N = 2^n
        rng = MersenneTwister(1001)

        # Correct length should work
        Ez_correct = randn(rng, Float32, N)
        te = GPUExactTrotterEvolution(n, Ez_correct)
        @test te.N == N

        # Wrong length should error
        Ez_short = randn(rng, Float32, N - 1)
        Ez_long = randn(rng, Float32, N + 1)

        @test_throws ErrorException GPUExactTrotterEvolution(n, Ez_short)
        @test_throws ErrorException GPUExactTrotterEvolution(n, Ez_long)
    end

    @testset "Test 0.2: alpha analytic solution (n=2)" begin
        n = 2
        N = 2^n
        Ez = Float32[1.0, 2.0, 3.0, 4.0]

        # Manual calculation:
        # norm_prob = sqrt(1^2 + 2^2 + 3^2 + 4^2) = sqrt(30)
        # norm_mix = sqrt(n * N) = sqrt(2 * 4) = sqrt(8)
        # alpha = norm_mix / norm_prob = sqrt(8/30)
        expected_alpha = Float32(sqrt(8.0 / 30.0))

        te = GPUExactTrotterEvolution(n, Ez)

        @test isapprox(te.alpha, expected_alpha; atol=1e-6)
    end

    @testset "Test 0.3: data type conversion" begin
        n = 4
        N = 2^n
        rng = MersenneTwister(1003)

        # Float64 input
        Ez_f64 = randn(rng, N)
        te_f64 = GPUExactTrotterEvolution(n, Ez_f64)
        @test eltype(te_f64.Ez_gpu) == Float32
        @test all(isapprox.(Array(te_f64.Ez_gpu), Float32.(Ez_f64); atol=1e-6))

        # Int input
        Ez_int = collect(1:N)
        te_int = GPUExactTrotterEvolution(n, Ez_int)
        @test eltype(te_int.Ez_gpu) == Float32
        @test all(isapprox.(Array(te_int.Ez_gpu), Float32.(Ez_int); atol=1e-6))
    end
end

#==============================================================================#
# Section 2: G1 apply_z_phase_kernel! Tests
#==============================================================================#

println("\n### Section 2: G1 apply_z_phase_kernel! Tests")
println("-" ^ 50)

@testset "G1: apply_z_phase_kernel!" begin

    @testset "Test 1.1: single element analytic" begin
        n = 2
        N = 2^n
        Ez = CuArray(Float32[1.0, 2.0, 3.0, 4.0])
        factor = Float32(π / 3)

        # Initial state |00⟩
        state = CUDA.zeros(ComplexF32, N)
        CUDA.@allowscalar state[1] = ComplexF32(1.0)

        # Apply Z-phase kernel
        grid_size = cld(N, TROTTER_BLOCK_SIZE)
        @cuda threads=TROTTER_BLOCK_SIZE blocks=grid_size apply_z_phase_kernel!(state, Ez, factor, N)
        CUDA.synchronize()

        # Expected: state[1] = exp(i * factor * Ez[1]) = exp(i * π/3 * 1)
        expected = exp(im * factor * 1.0f0)
        result = CUDA.@allowscalar state[1]

        @test isapprox(result, expected; atol=1e-6)
    end

    @testset "Test 1.2: random vector analytic" begin
        n = 8
        N = 2^n
        rng = MersenneTwister(42)

        # Random state and Ez
        state_cpu = randn(rng, ComplexF32, N)
        Ez_cpu = randn(rng, Float32, N)
        factor = Float32(0.7)

        state_gpu = CuArray(state_cpu)
        Ez_gpu = CuArray(Ez_cpu)

        # Apply kernel
        grid_size = cld(N, TROTTER_BLOCK_SIZE)
        @cuda threads=TROTTER_BLOCK_SIZE blocks=grid_size apply_z_phase_kernel!(state_gpu, Ez_gpu, factor, N)
        CUDA.synchronize()

        # CPU reference: element-wise exp(i * factor * Ez) * state
        expected_cpu = state_cpu .* exp.(im .* factor .* Ez_cpu)
        result_cpu = Array(state_gpu)

        max_error = maximum(abs.(result_cpu .- expected_cpu))
        @test max_error < 1e-5
    end
end

#==============================================================================#
# Section 3: G2 apply_x_phase_kernel! Tests
#==============================================================================#

println("\n### Section 3: G2 apply_x_phase_kernel! Tests")
println("-" ^ 50)

@testset "G2: apply_x_phase_kernel!" begin

    @testset "Test 2.1: Hamming weight boundary" begin
        n = 3
        N = 2^n
        factor = Float32(0.5)

        # Test z=0 (popcount=0) → eigenvalue = n - 2*0 = 3
        state0 = CUDA.zeros(ComplexF32, N)
        CUDA.@allowscalar state0[1] = ComplexF32(1.0)  # |000⟩

        grid_size = cld(N, TROTTER_BLOCK_SIZE)
        @cuda threads=TROTTER_BLOCK_SIZE blocks=grid_size apply_x_phase_kernel!(state0, factor, n, N)
        CUDA.synchronize()

        expected0 = exp(im * factor * Float32(n))
        result0 = CUDA.@allowscalar state0[1]
        @test isapprox(result0, expected0; atol=1e-6)

        # Test z=7 (popcount=3) → eigenvalue = n - 2*3 = -3
        state7 = CUDA.zeros(ComplexF32, N)
        CUDA.@allowscalar state7[8] = ComplexF32(1.0)  # |111⟩

        @cuda threads=TROTTER_BLOCK_SIZE blocks=grid_size apply_x_phase_kernel!(state7, factor, n, N)
        CUDA.synchronize()

        expected7 = exp(im * factor * Float32(-n))
        result7 = CUDA.@allowscalar state7[8]
        @test isapprox(result7, expected7; atol=1e-6)
    end

    @testset "Test 2.2: full analytic comparison" begin
        n = 4
        N = 2^n
        rng = MersenneTwister(123)
        factor = Float32(0.3)

        state_cpu = randn(rng, ComplexF32, N)
        state_gpu = CuArray(state_cpu)

        # Apply kernel
        grid_size = cld(N, TROTTER_BLOCK_SIZE)
        @cuda threads=TROTTER_BLOCK_SIZE blocks=grid_size apply_x_phase_kernel!(state_gpu, factor, n, N)
        CUDA.synchronize()

        # CPU reference
        expected_cpu = similar(state_cpu)
        for i in 0:N-1
            hw = count_ones(i)
            eigenvalue = Float32(n - 2 * hw)
            expected_cpu[i+1] = state_cpu[i+1] * exp(im * factor * eigenvalue)
        end

        result_cpu = Array(state_gpu)
        max_error = maximum(abs.(result_cpu .- expected_cpu))
        @test max_error < 1e-5
    end
end

#==============================================================================#
# Section 4: G3 evolve! Analytic Tests
#==============================================================================#

println("\n### Section 4: G3 evolve! Analytic Tests")
println("-" ^ 50)

@testset "G3: evolve! Analytic Solutions" begin

    @testset "Test 3.1: gamma=0 pure diagonal" begin
        # gamma=0: only H_prob, state stays in |initial⟩ with phase change
        n = 4
        N = 2^n
        rng = MersenneTwister(3001)
        Ez = randn(rng, Float32, N)
        te = GPUExactTrotterEvolution(n, Ez)

        for initial_state in [0, 5, N-1]
            for t_total in [1.0, 5.0, 10.0]
                state = qADV.evolve(te, initial_state;
                    t_total=t_total, gamma=0.0, trotter_steps=10)

                probs = Array(abs2.(state))

                # Should be one-hot at initial_state (Float32 precision limit ~1e-5)
                @test isapprox(probs[initial_state+1], 1.0; atol=1e-5)

                # Verify phase
                total_phase = -(1.0 - 0.0) * Float64(te.alpha) * Float64(Ez[initial_state+1]) * t_total
                expected_amplitude = exp(im * total_phase)
                actual = CUDA.@allowscalar state[initial_state+1]

                @test isapprox(actual, ComplexF32(expected_amplitude); atol=1e-5)
            end
        end
    end

    @testset "Test 3.2: gamma=1 pure Mixer (tensor product)" begin
        # gamma=1: H = H_mix = Σ X_i, which factorizes as ⊗ exp(-i t X_i)
        # Each qubit: |0⟩ → cos(t)|0⟩ - i*sin(t)|1⟩
        n = 4
        N = 2^n
        rng = MersenneTwister(3002)
        Ez = randn(rng, Float32, N)  # Doesn't matter for gamma=1
        te = GPUExactTrotterEvolution(n, Ez)

        for t_total in [0.0, 1.0, π/4, 2.0]
            state = qADV.evolve(te, 0;  # Start from |00...0⟩
                t_total=t_total, gamma=1.0, trotter_steps=10)
            state_cpu = Array(state)

            # Compute expected tensor product state
            cos_t = cos(t_total)
            sin_t = sin(t_total)
            single_qubit = ComplexF64[cos_t, -im * sin_t]

            expected = ones(ComplexF64, 1)
            for _ in 1:n
                expected = kron(expected, single_qubit)
            end

            # Align global phase and compare
            state_aligned = align_global_phase(expected, ComplexF64.(state_cpu))
            max_error = maximum(abs.(state_aligned .- expected))

            @test max_error < 1e-4
        end
    end

    @testset "Test 3.2b: constant Ez commuting Hamiltonian" begin
        # When Ez = constant, H_prob = c * I, so [H_prob, H_mix] = 0
        # U = exp(-i (1-γ)αc t) * exp(-i γ H_mix t)
        n = 3
        N = 2^n
        c = 2.5f0
        Ez = fill(c, N)
        te = GPUExactTrotterEvolution(n, Ez)

        for gamma in [0.3, 0.5, 0.7]
            for t_total in [1.0, 3.0]
                state = qADV.evolve(te, 0;
                    t_total=t_total, gamma=gamma, trotter_steps=20)
                state_cpu = Array(state)

                # Expected: global phase from H_prob + tensor product from H_mix
                global_phase = exp(-im * (1 - gamma) * Float64(te.alpha) * Float64(c) * t_total)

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

    @testset "Test 3.2c: n=1 single qubit full matrix" begin
        # n=1: 2x2 Hamiltonian, closed-form exp(-iHt)
        n = 1
        N = 2
        Ez = Float64[0.5, -0.3]

        te = GPUExactTrotterEvolution(n, Ez)
        alpha = Float64(te.alpha)

        for gamma in [0.2, 0.5, 0.8]
            for t_total in [0.5, 1.0, 2.0]
                for initial_state in [0, 1]
                    # GPU result
                    state_gpu = qADV.evolve(te, initial_state;
                        t_total=t_total, gamma=gamma, trotter_steps=50)
                    state_gpu_cpu = Array(state_gpu)

                    # Full matrix reference
                    H = construct_full_hamiltonian(n, Ez, alpha, gamma)
                    U = matrix_exp(-im * H * t_total)
                    state_ref = U[:, initial_state+1]

                    state_aligned = align_global_phase(state_ref, ComplexF64.(state_gpu_cpu))
                    max_error = maximum(abs.(state_aligned .- state_ref))

                    @test max_error < 1e-4
                end
            end
        end
    end

    @testset "Test 3.3: small-scale full matrix comparison (n<=10)" begin
        rng = MersenneTwister(456)

        for n in [4, 6, 8, 10]
            N = 2^n
            Ez = randn(rng, N)

            te = GPUExactTrotterEvolution(n, Ez)
            alpha = Float64(te.alpha)

            gamma = 0.5
            t_total = 2.0
            initial_state = 0

            # GPU result with many Trotter steps for convergence
            state_gpu = qADV.evolve(te, initial_state;
                t_total=t_total, gamma=gamma, trotter_steps=100)
            state_gpu_cpu = Array(state_gpu)

            # Full matrix reference
            H = construct_full_hamiltonian(n, Ez, alpha, gamma)
            U = matrix_exp(-im * H * t_total)
            state_ref = U[:, initial_state+1]

            state_aligned = align_global_phase(state_ref, ComplexF64.(state_gpu_cpu))
            max_error = maximum(abs.(state_aligned .- state_ref))

            @test max_error < 1e-4
            @printf("    n=%2d: max_error = %.2e\n", n, max_error)
        end
    end

    @testset "Test 3.4: segmented evolution consistency" begin
        n = 8
        N = 2^n
        rng = MersenneTwister(3004)
        Ez = randn(rng, Float32, N)
        te = GPUExactTrotterEvolution(n, Ez)

        t1, t2 = 5.0, 5.0
        t_total = t1 + t2
        gamma = 0.5
        steps_total = 100

        # One-shot evolution
        state_oneshot = qADV.evolve(te, 0;
            t_total=t_total, gamma=gamma, trotter_steps=steps_total)

        # Segmented evolution
        state_seg = qADV.evolve(te, 0;
            t_total=t1, gamma=gamma, trotter_steps=steps_total÷2)
        qADV.evolve!(state_seg, te;
            delta_t=t2, gamma=gamma, trotter_steps=steps_total÷2)

        oneshot_cpu = Array(state_oneshot)
        seg_cpu = Array(state_seg)

        max_error = maximum(abs.(oneshot_cpu .- seg_cpu))
        @test max_error < 1e-5
    end

    @testset "Test 3.5: FWHT round-trip identity" begin
        n = 12
        N = 2^n
        rng = MersenneTwister(789)

        state_original = CuArray(randn(rng, ComplexF32, N))
        state = copy(state_original)

        fwht_norm = 1.0f0 / sqrt(Float32(N))

        # Forward FWHT + scale
        qADV.fwht!(state)
        state .*= fwht_norm

        # Inverse FWHT + scale
        qADV.fwht!(state)
        state .*= fwht_norm

        # Should recover original - use relative norm error
        diff_norm = norm(Array(state) .- Array(state_original))
        orig_norm = norm(Array(state_original))
        relative_error = diff_norm / orig_norm
        @test relative_error < 1e-5
    end
end

#==============================================================================#
# Section 5: G4 evolve Boundary Tests
#==============================================================================#

println("\n### Section 5: G4 evolve Boundary Tests")
println("-" ^ 50)

@testset "G4: evolve Boundary" begin

    @testset "Test 4.1: initial state range check" begin
        n = 4
        N = 2^n
        rng = MersenneTwister(4001)
        Ez = randn(rng, Float32, N)
        te = GPUExactTrotterEvolution(n, Ez)

        # Out of range should error
        @test_throws ErrorException qADV.evolve(te, -1; t_total=1.0)
        @test_throws ErrorException qADV.evolve(te, N; t_total=1.0)
    end

    @testset "Test 4.2: initial state correctness" begin
        n = 6
        N = 2^n
        rng = MersenneTwister(4002)
        Ez = randn(rng, Float32, N)
        te = GPUExactTrotterEvolution(n, Ez)

        for k in [0, 1, N÷2, N-1]
            # gamma=0, t=0 should give exactly |k⟩
            state = qADV.evolve(te, k; t_total=0.0, gamma=0.0, trotter_steps=1)
            state_cpu = Array(state)

            # Should be one-hot at k
            expected = zeros(ComplexF32, N)
            expected[k+1] = ComplexF32(1.0)

            @test all(isapprox.(state_cpu, expected; atol=1e-6))
        end
    end
end

#==============================================================================#
# Section 6: G5 compute_alpha_gpu Tests
#==============================================================================#

println("\n### Section 6: G5 compute_alpha_gpu Tests")
println("-" ^ 50)

@testset "G5: compute_alpha_gpu" begin

    @testset "Test 5.1: GPU/CPU consistency" begin
        n = 12
        N = 2^n
        rng = MersenneTwister(111)

        Ez_cpu = randn(rng, Float32, N)
        Ez_gpu = CuArray(Ez_cpu)

        alpha_gpu = compute_alpha_gpu(Ez_gpu, n)

        # CPU calculation
        norm_prob = sqrt(sum(abs2, Ez_cpu))
        norm_mix = sqrt(Float32(n * N))
        alpha_cpu = norm_mix / norm_prob

        @test isapprox(alpha_gpu, alpha_cpu; atol=1e-5)
    end

    @testset "Test 5.2: zero norm boundary" begin
        n = 8
        N = 2^n

        Ez_zero = CUDA.zeros(Float32, N)
        alpha = compute_alpha_gpu(Ez_zero, n)

        @test alpha == 1.0f0
    end
end

#==============================================================================#
# Section 7: Large-Scale Precision and Stability Tests
#==============================================================================#

println("\n### Section 7: Large-Scale Precision Tests")
println("-" ^ 50)

@testset "Large-Scale Precision" begin

    @testset "Unitarity preservation (n=22/24/26/28/29)" begin
        rng_seed = 7001
        for n in [22, 24, 26, 28, 29]
            N = 1 << n
            mem_needed = N * 4 * 2 / 1e9  # state(c32) + Ez(f32)
            mem_available = CUDA.available_memory() / 1e9 * 0.8

            # n=29 is a hard requirement per design doc - must fail if insufficient memory
            mem_available >= mem_needed || error("Insufficient GPU memory for n=$n: need $(round(mem_needed, digits=2)) GB, available $(round(mem_available, digits=2)) GB. n=29 is a hard requirement.")

            # Use deterministic seed for each n
            CUDA.seed!(rng_seed + n)
            Ez = CUDA.randn(Float32, N)
            te = GPUExactTrotterEvolution(n, Array(Ez))

            state = qADV.evolve(te, 0; t_total=10.0, gamma=0.5, trotter_steps=50)
            norm_sq = sum(abs2.(state))

            unitarity_error = abs(norm_sq - 1.0)
            @test unitarity_error < 1e-4
            @printf("    n=%2d: |norm² - 1| = %.2e\n", n, unitarity_error)

            GC.gc()
            CUDA.reclaim()
        end
    end

    @testset "Float32 error curve (U-shape, n=18)" begin
        n = 18
        N = 2^n
        rng = MersenneTwister(222)
        Ez = randn(rng, N)

        te = GPUExactTrotterEvolution(n, Ez)
        alpha = Float64(te.alpha)

        t_total = 1.0
        gamma = 0.5

        # Reference: many steps
        state_ref = qADV.evolve(te, 0;
            t_total=t_total, gamma=gamma, trotter_steps=2000)
        state_ref_cpu = Array(state_ref)

        println("\n  Float32 error curve (n=18, t=1.0):")
        println("  steps | error")
        println("  " * "-" ^ 25)

        errors = Float64[]
        steps_list = [10, 20, 40, 80, 160, 320, 640, 1280]

        for steps in steps_list
            state = qADV.evolve(te, 0;
                t_total=t_total, gamma=gamma, trotter_steps=steps)
            state_cpu = Array(state)

            error = maximum(abs.(state_cpu .- state_ref_cpu))
            push!(errors, error)
            @printf("  %5d | %.2e\n", steps, error)
        end

        # Verify U-shape: error should decrease then increase
        min_idx = argmin(errors)
        @test min_idx > 1 && min_idx < length(errors)  # Minimum not at endpoints
    end

    @testset "Evolution time scaling (t=1,5,10,20)" begin
        n = 16
        N = 2^n
        rng = MersenneTwister(7003)
        Ez = randn(rng, Float32, N)
        te = GPUExactTrotterEvolution(n, Ez)

        for t_total in [1.0, 5.0, 10.0, 20.0]
            state = qADV.evolve(te, 0;
                t_total=t_total, gamma=0.5, trotter_steps=100)
            norm_sq = sum(abs2.(state))
            unitarity_error = abs(norm_sq - 1.0)

            @test unitarity_error < 1e-4
            @printf("    t=%5.1f: |norm² - 1| = %.2e\n", t_total, unitarity_error)
        end
    end
end

#==============================================================================#
# Section 8: G6/G7/G8 GPU Sampling Tests
#==============================================================================#

println("\n### Section 8: GPU Sampling Tests")
println("-" ^ 50)

@testset "GPU Sampling (G6/G7/G8)" begin

    @testset "Test 6.1: probability normalization" begin
        n = 10
        N = 2^n
        rng = MersenneTwister(8001)
        Ez = randn(rng, Float32, N)
        te = GPUExactTrotterEvolution(n, Ez)

        state = qADV.evolve(te, 0; t_total=5.0, gamma=0.5, trotter_steps=50)

        # Call block_sum_kernel! directly
        K = SAMPLING_BLOCK_SIZE
        B = cld(N, K)
        weights = CUDA.zeros(Float64, B)

        shmem_size = SAMPLING_THREADS * sizeof(Float64)
        @cuda threads=SAMPLING_THREADS blocks=B shmem=shmem_size block_sum_kernel!(
            weights, state, K, N)
        CUDA.synchronize()

        total_weight = sum(Array(weights))
        @test isapprox(total_weight, 1.0; atol=1e-5)
    end

    @testset "Test 6.2: extreme distribution (|z0⟩)" begin
        n = 10
        N = 2^n
        rng = MersenneTwister(8002)
        Ez = randn(rng, Float32, N)
        te = GPUExactTrotterEvolution(n, Ez)

        # gamma=0: state stays at |0⟩
        state = qADV.evolve(te, 0; t_total=1.0, gamma=0.0, trotter_steps=10)
        samples = qADV.sample(state, 1000)

        # All samples should be 0
        ratio = count(==(0), samples) / 1000
        @test ratio == 1.0
    end

    @testset "Test 6.3: chi-squared test (n=10, 50000 samples)" begin
        n = 10
        N = 2^n
        rng = MersenneTwister(333)
        Ez = randn(rng, Float32, N)
        te = GPUExactTrotterEvolution(n, Ez)

        state = qADV.evolve(te, 0; t_total=5.0, gamma=0.5, trotter_steps=50)
        probs = Array(abs2.(state))

        samples = qADV.sample(state, 50000; rng=MersenneTwister(444))
        chi2, p_value = chi_squared_test(samples, Float64.(probs))

        # No soft skip - chi_squared_test errors on insufficient bins
        @test p_value > 0.01
        @printf("    χ² = %.2f, p-value = %.4f\n", chi2, p_value)
    end

    @testset "Test 6.4: RNG reproducibility" begin
        n = 10
        N = 2^n
        rng = MersenneTwister(8004)
        Ez = randn(rng, Float32, N)
        te = GPUExactTrotterEvolution(n, Ez)

        state = qADV.evolve(te, 0; t_total=5.0, gamma=0.5, trotter_steps=50)

        rng1 = MersenneTwister(42)
        rng2 = MersenneTwister(42)

        samples1 = qADV.sample(state, 100; rng=rng1)
        samples2 = qADV.sample(state, 100; rng=rng2)

        @test samples1 == samples2
    end

    @testset "Test 6.5: block_sum_kernel! white-box (random state)" begin
        # G6: Random state → GPU block_sum → CPU block sum → per-block comparison
        # This verifies parallel reduction correctness with multiple elements per block
        n = 16
        N = 2^n
        K = SAMPLING_BLOCK_SIZE
        B = cld(N, K)

        rng = MersenneTwister(6005)
        state_cpu = randn(rng, ComplexF32, N)
        state_gpu = CuArray(state_cpu)

        # GPU block sums
        weights_gpu = CUDA.zeros(Float64, B)
        shmem_size = SAMPLING_THREADS * sizeof(Float64)
        @cuda threads=SAMPLING_THREADS blocks=B shmem=shmem_size block_sum_kernel!(
            weights_gpu, state_gpu, K, N)
        CUDA.synchronize()
        weights_gpu_cpu = Array(weights_gpu)

        # CPU reference: per-block sum of |amplitude|²
        weights_ref = zeros(Float64, B)
        for b in 1:B
            block_start = (b - 1) * K + 1
            block_end = min(b * K, N)
            for i in block_start:block_end
                weights_ref[b] += Float64(abs2(state_cpu[i]))
            end
        end

        # Per-block comparison
        for b in 1:B
            err = abs(weights_gpu_cpu[b] - weights_ref[b])
            @test err < 1e-5 * max(weights_ref[b], 1e-10)
        end

        # Also verify total sum matches
        total_gpu = sum(weights_gpu_cpu)
        total_ref = sum(weights_ref)
        @test abs(total_gpu - total_ref) < 1e-5 * total_ref
    end

    @testset "Test 7.1: inblock_sample_kernel! white-box" begin
        # G7: Direct white-box test of inblock_sample_kernel!
        # Construct a block with known probability distribution and verify sampling

        n = 14  # Small enough for single block test
        N = 2^n
        K = SAMPLING_BLOCK_SIZE

        # Create state: only first 4 elements have equal probability
        # probs = [0.25, 0.25, 0.25, 0.25, 0, 0, ...]
        state = CUDA.zeros(ComplexF32, N)
        CUDA.@allowscalar state[1] = ComplexF32(0.5)  # |amp|² = 0.25
        CUDA.@allowscalar state[2] = ComplexF32(0.5)
        CUDA.@allowscalar state[3] = ComplexF32(0.5)
        CUDA.@allowscalar state[4] = ComplexF32(0.5)

        # Test block 1 (block_idx=1)
        result = CUDA.zeros(Int32, 1)
        shmem_size = K * sizeof(Float64)

        # Test with u_local values that should select each of the 4 states
        # CDF: [0.25, 0.5, 0.75, 1.0]
        test_cases = [
            (0.1, 0),   # u=0.1 < 0.25 → index 0
            (0.3, 1),   # u=0.3 < 0.50 → index 1
            (0.6, 2),   # u=0.6 < 0.75 → index 2
            (0.9, 3),   # u=0.9 < 1.00 → index 3
        ]

        for (u_local, expected_idx) in test_cases
            @cuda threads=SAMPLING_THREADS blocks=1 shmem=shmem_size inblock_sample_kernel!(
                result, state, Int32(1), Int32(K), Float64(u_local), Int32(N))
            CUDA.synchronize()
            actual = CUDA.@allowscalar result[1]
            @test actual == expected_idx
        end
    end

    @testset "Test 6.6: sparse/empty block boundary" begin
        n = 16
        N = 2^n
        K = SAMPLING_BLOCK_SIZE
        B = cld(N, K)

        # Scenario A: first 5 blocks empty, probability in block 6
        state_a = CUDA.zeros(ComplexF32, N)
        block6_start = 5 * K
        CUDA.@allowscalar state_a[block6_start + 1] = ComplexF32(1.0)

        samples_a = qADV.sample(state_a, 100; rng=MersenneTwister(555))
        @test all(samples_a .== block6_start)

        # Scenario B: only idx=4096 and idx=4097 have non-zero
        state_b = CUDA.zeros(ComplexF32, N)
        CUDA.@allowscalar state_b[4097] = ComplexF32(1.0 / sqrt(2.0f0))
        CUDA.@allowscalar state_b[4098] = ComplexF32(1.0 / sqrt(2.0f0))

        samples_b = qADV.sample(state_b, 1000; rng=MersenneTwister(666))
        unique_samples = unique(samples_b)
        @test Set(unique_samples) == Set([4096, 4097])

        # Frequency should be approximately 50:50
        ratio = count(==(4096), samples_b) / 1000
        @test 0.4 < ratio < 0.6
    end

    @testset "Exact TVD vs CPU reference (threshold 1e-4)" begin
        # Per design doc: use abs2(evolve(state)) vs CPU expm reference, threshold 1e-4
        # This is the core accuracy test for GPU evolution correctness
        # Note: For t=5.0, need ~500 Trotter steps to achieve 1e-4 TVD (see U-shape curve)
        rng = MersenneTwister(9001)

        for n in [6, 8, 10]
            N = 2^n
            Ez = randn(rng, N)

            te = GPUExactTrotterEvolution(n, Ez)
            alpha = Float64(te.alpha)

            gamma = 0.5
            t_total = 5.0
            initial_state = 0

            # GPU evolution → probability distribution
            # Use 500 steps for t=5.0 to achieve Trotter error < 1e-4
            state_gpu = qADV.evolve(te, initial_state;
                t_total=t_total, gamma=gamma, trotter_steps=500)
            probs_gpu = Float64.(Array(abs2.(state_gpu)))

            # CPU reference: full matrix exponential
            H = construct_full_hamiltonian(n, Ez, alpha, gamma)
            U = matrix_exp(-im * H * t_total)
            state_ref = U[:, initial_state+1]
            probs_ref = abs2.(state_ref)

            # Exact TVD between GPU and CPU distributions
            tvd = compute_tvd_exact(probs_gpu, probs_ref)

            @test tvd < 1e-4
            @printf("    n=%2d: TVD = %.2e\n", n, tvd)
        end
    end
end

#==============================================================================#
# Section 9: Golden Data Regression Tests
#==============================================================================#

println("\n### Section 9: Golden Data Regression")
println("-" ^ 50)

const GOLDEN_DATA_PATH = joinpath(@__DIR__, "..", "golden_data", "exact_trotter_gpu_golden.json")

# Fixed test configuration for reproducibility (must be outside testset for const)
const GOLDEN_CONFIG = (
    n = 10,
    seed = 42,
    gamma = 0.5,
    t_total = 5.0,
    trotter_steps = 500,  # Match TVD test for consistency
    initial_state = 0,
)

@testset "Golden Data Regression" begin

    function generate_golden_data()
        rng = MersenneTwister(GOLDEN_CONFIG.seed)
        N = 2^GOLDEN_CONFIG.n
        Ez = randn(rng, N)

        te = GPUExactTrotterEvolution(GOLDEN_CONFIG.n, Ez)

        state = qADV.evolve(te, GOLDEN_CONFIG.initial_state;
            t_total=GOLDEN_CONFIG.t_total,
            gamma=GOLDEN_CONFIG.gamma,
            trotter_steps=GOLDEN_CONFIG.trotter_steps)

        probs = Float64.(Array(abs2.(state)))

        return Dict(
            "config" => Dict(
                "n" => GOLDEN_CONFIG.n,
                "seed" => GOLDEN_CONFIG.seed,
                "gamma" => GOLDEN_CONFIG.gamma,
                "t_total" => GOLDEN_CONFIG.t_total,
                "trotter_steps" => GOLDEN_CONFIG.trotter_steps,
                "initial_state" => GOLDEN_CONFIG.initial_state,
            ),
            "Ez" => Ez,
            "alpha" => Float64(te.alpha),
            "probs" => probs,
            "norm_sq" => sum(probs),
        )
    end

    if isfile(GOLDEN_DATA_PATH)
        # Load and verify against golden data
        golden = JSON.parsefile(GOLDEN_DATA_PATH)

        # Use stored Ez from golden data (NOT regenerated)
        # Julia RNG differs between versions (1.10 vs 1.11), so we must use stored values
        Ez = Float64.(golden["Ez"])

        te = GPUExactTrotterEvolution(GOLDEN_CONFIG.n, Ez)

        state = qADV.evolve(te, GOLDEN_CONFIG.initial_state;
            t_total=GOLDEN_CONFIG.t_total,
            gamma=GOLDEN_CONFIG.gamma,
            trotter_steps=GOLDEN_CONFIG.trotter_steps)

        probs_current = Float64.(Array(abs2.(state)))
        probs_golden = Float64.(golden["probs"])

        # Verify alpha matches
        alpha_error = abs(Float64(te.alpha) - golden["alpha"])
        @test alpha_error < 1e-6

        # Verify probability distribution matches
        # Tolerance 1e-5 allows for cross-GPU Float32 precision differences
        # (e.g., golden generated on T4, test on RTX 5000 Ada)
        tvd = compute_tvd_exact(probs_current, probs_golden)
        @test tvd < 1e-5

        @printf("    Golden data verified: TVD = %.2e, alpha_err = %.2e\n", tvd, alpha_error)
    else
        # Generate golden data
        golden = generate_golden_data()

        # Ensure directory exists
        mkpath(dirname(GOLDEN_DATA_PATH))

        # Write golden data
        open(GOLDEN_DATA_PATH, "w") do f
            JSON.print(f, golden, 2)
        end

        println("    Golden data generated: $GOLDEN_DATA_PATH")
        @info "Golden data generated. Re-run tests to verify against it."
    end
end

#==============================================================================#
# Summary
#==============================================================================#

println("\n" * "=" ^ 70)
println("ExactTrotter GPU Comprehensive Test Complete!")
println("=" ^ 70)
