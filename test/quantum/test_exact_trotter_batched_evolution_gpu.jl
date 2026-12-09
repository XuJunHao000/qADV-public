# test_exact_trotter_batched_evolution_gpu.jl
# Tests for batched Trotter evolution GPU operations.
#
# Test strategy:
#   1. CPU golden data: Pure Julia Trotter evolution as ground truth
#   2. GPU single-state: Verify batched matches single-state GPU
#   3. Mathematical properties: Normalization, unitarity
#   4. Boundary conditions: Various n values and batch sizes

using Test
using CUDA
using qADV

const GPUTrotter = Base.get_extension(qADV, :qADVCUDAExt).GPUExactTrotterEvolution

#==============================================================================#
# CPU Reference Implementation (Pure Julia, no C library dependency)
#==============================================================================#

"""
Pure Julia CPU Trotter evolution for testing.
Implements second-order symmetric Trotter: Z_half → FWHT → X → FWHT → Z_half
"""
function cpu_trotter_evolve!(state::Vector{ComplexF32}, Ez::Vector{Float32},
                              n_qubits::Int, gamma::Float32, dt::Float32,
                              trotter_steps::Int)
    N = length(state)

    # Compute alpha
    norm_prob = sqrt(sum(abs2, Ez))
    norm_mix = sqrt(Float32(n_qubits * N))
    alpha = norm_prob > 1f-9 ? norm_mix / norm_prob : 1f0

    # Pre-compute phases
    factor_z_half = -(1f0 - gamma) * alpha * dt / 2f0
    factor_x = -gamma * dt
    fwht_norm = 1f0 / sqrt(Float32(N))

    # Phase vectors
    phase_z_half = [exp(im * factor_z_half * Ez[i]) for i in 1:N]

    # H_mix eigenvalues: n_qubits - 2 * popcount(i-1)
    hmix_eigenvalues = [Float32(n_qubits - 2 * count_ones(UInt32(i-1))) for i in 1:N]

    # Evolution
    # Initial Z_half
    state .*= phase_z_half

    for step in 1:trotter_steps
        # FWHT Z→X with norm
        fwht!(state)
        state .*= fwht_norm

        # X-phase
        for i in 1:N
            phase_angle = factor_x * hmix_eigenvalues[i]
            state[i] *= exp(im * phase_angle)
        end

        # FWHT X→Z with norm
        fwht!(state)
        state .*= fwht_norm

        # Z-phase
        if step < trotter_steps
            # Z_full = Z_half²
            state .*= phase_z_half .* phase_z_half
        else
            state .*= phase_z_half
        end
    end

    state
end

@testset "Batched Trotter Evolution GPU" begin

    #==========================================================================#
    # 1. CPU Golden Data Verification (Pure Julia Ground Truth)
    #==========================================================================#

    @testset "CPU golden data: batched evolve! n=$n" for n in [8, 10, 12]
        N = 1 << n
        batch = 4
        gamma = 0.5f0
        dt = 0.1f0
        trotter_steps = 10

        Ez = randn(Float32, N)
        te = GPUTrotter(n, Ez; gamma=Float64(gamma), dt=Float64(dt))

        # Initial states
        init_indices = [0, 1, N÷2, N-1]

        # GPU batched evolution
        states_gpu = CUDA.zeros(ComplexF32, N, batch)
        for (i, idx) in enumerate(init_indices)
            CUDA.@allowscalar states_gpu[idx+1, i] = 1f0
        end
        qADV.evolve!(states_gpu, te; trotter_steps=trotter_steps)
        result_gpu = Array(states_gpu)

        # CPU reference evolution
        for (i, idx) in enumerate(init_indices)
            state_cpu = zeros(ComplexF32, N)
            state_cpu[idx+1] = 1f0
            cpu_trotter_evolve!(state_cpu, Ez, n, gamma, dt, trotter_steps)

            @test result_gpu[:, i] ≈ state_cpu rtol=1e-4
        end
    end

    @testset "CPU golden data: random initial states n=$n" for n in [8, 10]
        N = 1 << n
        batch = 3
        gamma = 0.3f0
        dt = 0.05f0
        trotter_steps = 5

        Ez = randn(Float32, N)
        te = GPUTrotter(n, Ez; gamma=Float64(gamma), dt=Float64(dt))

        # Random normalized initial states
        states_cpu_init = [randn(ComplexF32, N) for _ in 1:batch]
        for s in states_cpu_init
            s ./= sqrt(sum(abs2, s))
        end

        # GPU batched
        states_gpu = CuArray(hcat(states_cpu_init...))
        qADV.evolve!(states_gpu, te; trotter_steps=trotter_steps)
        result_gpu = Array(states_gpu)

        # CPU reference
        for i in 1:batch
            state_cpu = copy(states_cpu_init[i])
            cpu_trotter_evolve!(state_cpu, Ez, n, gamma, dt, trotter_steps)
            @test result_gpu[:, i] ≈ state_cpu rtol=1e-4
        end
    end

    #==========================================================================#
    # 2. Mathematical Properties
    #==========================================================================#

    @testset "Normalization preserved n=$n steps=$steps" for n in [10, 12, 14], steps in [5, 10, 20]
        N = 1 << n
        batch = 4

        Ez = randn(Float32, N)
        te = GPUTrotter(n, Ez; gamma=0.5, dt=0.1)

        # Basis states
        states = CUDA.zeros(ComplexF32, N, batch)
        for i in 1:batch
            CUDA.@allowscalar states[i, i] = 1f0
        end

        qADV.evolve!(states, te; trotter_steps=steps)

        for i in 1:batch
            col = Array(states[:, i])
            norm_sq = sum(abs2, col)
            @test norm_sq ≈ 1.0 rtol=1e-5
        end
    end

    @testset "Normalization preserved: random initial states" begin
        n = 12
        N = 1 << n
        batch = 5

        Ez = randn(Float32, N)
        te = GPUTrotter(n, Ez; gamma=0.5, dt=0.1)

        # Random normalized states
        states_cpu = randn(ComplexF32, N, batch)
        for i in 1:batch
            states_cpu[:, i] ./= sqrt(sum(abs2, states_cpu[:, i]))
        end
        states = CuArray(states_cpu)

        qADV.evolve!(states, te; trotter_steps=20)

        for i in 1:batch
            col = Array(states[:, i])
            norm_sq = sum(abs2, col)
            @test norm_sq ≈ 1.0 rtol=1e-5
        end
    end

    #==========================================================================#
    # 3. GPU Single-State Consistency
    #==========================================================================#

    @testset "GPU consistency: batched vs single-state n=$n" for n in [10, 12, 14]
        N = 1 << n
        batch = 4
        trotter_steps = 10

        Ez = randn(Float32, N)
        te = GPUTrotter(n, Ez; gamma=0.5, dt=0.1)

        init_indices = [0, 1, N÷2, N-1]

        # Batched
        states_batched = CUDA.zeros(ComplexF32, N, batch)
        for (i, idx) in enumerate(init_indices)
            CUDA.@allowscalar states_batched[idx+1, i] = 1f0
        end
        qADV.evolve!(states_batched, te; trotter_steps=trotter_steps)

        # Single-state
        states_single = [qADV.evolve(te, idx; trotter_steps=trotter_steps) for idx in init_indices]

        for i in 1:batch
            @test Array(states_batched[:, i]) ≈ Array(states_single[i]) rtol=1e-4
        end
    end

    #==========================================================================#
    # 4. Boundary N Values
    #==========================================================================#

    @testset "Boundary N: n=$n" for n in [9, 10, 11]
        # n=9:  N=512,  pure block-level FWHT
        # n=10: N=1024, exactly FWHT_BLOCK_SIZE
        # n=11: N=2048, first cross-block level
        N = 1 << n
        batch = 3
        trotter_steps = 5

        Ez = randn(Float32, N)
        te = GPUTrotter(n, Ez; gamma=0.5, dt=0.1)

        init_indices = [0, N÷2, N-1]

        # Batched
        states_batched = CUDA.zeros(ComplexF32, N, batch)
        for (i, idx) in enumerate(init_indices)
            CUDA.@allowscalar states_batched[idx+1, i] = 1f0
        end
        qADV.evolve!(states_batched, te; trotter_steps=trotter_steps)

        # Single-state
        for (i, idx) in enumerate(init_indices)
            expected = qADV.evolve(te, idx; trotter_steps=trotter_steps)
            @test Array(states_batched[:, i]) ≈ Array(expected) rtol=1e-4
        end
    end

    #==========================================================================#
    # 5. Cross-Block FWHT (Large N)
    #==========================================================================#

    @testset "Cross-block FWHT n=$n" for n in [12, 14, 16]
        N = 1 << n
        batch = 3
        trotter_steps = 10

        Ez = randn(Float32, N)
        te = GPUTrotter(n, Ez; gamma=0.5, dt=0.1)

        init_indices = [0, 100, N-1]

        states_batched = CUDA.zeros(ComplexF32, N, batch)
        for (i, idx) in enumerate(init_indices)
            CUDA.@allowscalar states_batched[idx+1, i] = 1f0
        end
        qADV.evolve!(states_batched, te; trotter_steps=trotter_steps)

        states_single = [qADV.evolve(te, idx; trotter_steps=trotter_steps) for idx in init_indices]

        for i in 1:batch
            @test Array(states_batched[:, i]) ≈ Array(states_single[i]) rtol=1e-4
        end
    end

    #==========================================================================#
    # 6. Batch Size Edge Cases
    #==========================================================================#

    @testset "Batch size edge cases" begin
        n = 10
        N = 1 << n
        Ez = randn(Float32, N)
        te = GPUTrotter(n, Ez; gamma=0.5, dt=0.1)

        # batch = 1
        states_batch1 = CUDA.zeros(ComplexF32, N, 1)
        CUDA.@allowscalar states_batch1[1, 1] = 1f0
        qADV.evolve!(states_batch1, te; trotter_steps=5)
        expected = qADV.evolve(te, 0; trotter_steps=5)
        @test Array(states_batch1[:, 1]) ≈ Array(expected) rtol=1e-4

        # Large batch = 16
        batch = 16
        states_large = CUDA.zeros(ComplexF32, N, batch)
        for i in 1:batch
            CUDA.@allowscalar states_large[i, i] = 1f0
        end
        qADV.evolve!(states_large, te; trotter_steps=5)

        for i in 1:batch
            expected = qADV.evolve(te, i-1; trotter_steps=5)
            @test Array(states_large[:, i]) ≈ Array(expected) rtol=1e-4
        end
    end

    #==========================================================================#
    # 7. Different Parameter Values
    #==========================================================================#

    @testset "Parameter variation: gamma=$gamma dt=$dt" for (gamma, dt) in [(0.1, 0.05), (0.5, 0.1), (0.9, 0.2)]
        n = 10
        N = 1 << n
        batch = 3
        trotter_steps = 10

        Ez = randn(Float32, N)
        te = GPUTrotter(n, Ez; gamma=gamma, dt=dt)

        init_indices = [0, N÷2, N-1]

        states_batched = CUDA.zeros(ComplexF32, N, batch)
        for (i, idx) in enumerate(init_indices)
            CUDA.@allowscalar states_batched[idx+1, i] = 1f0
        end
        qADV.evolve!(states_batched, te; trotter_steps=trotter_steps)

        for (i, idx) in enumerate(init_indices)
            expected = qADV.evolve(te, idx; trotter_steps=trotter_steps)
            @test Array(states_batched[:, i]) ≈ Array(expected) rtol=1e-4
        end
    end

    #==========================================================================#
    # 8. Error Handling
    #==========================================================================#

    @testset "Error handling" begin
        n = 10
        N = 1 << n
        Ez = randn(Float32, N)
        te = GPUTrotter(n, Ez; gamma=0.5, dt=0.1)

        # Dimension mismatch
        states = CUDA.zeros(ComplexF32, N÷2, 4)
        @test_throws ErrorException qADV.evolve!(states, te; trotter_steps=1)
    end

end
