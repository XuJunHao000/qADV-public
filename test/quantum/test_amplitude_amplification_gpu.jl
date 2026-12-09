# test_amplitude_amplification_gpu.jl
# GPU tests for AmplitudeAmplification.
#
# Verification layers:
#   G1. GPU Q-iteration bit-exact matches CPU for identical prep+oracle.
#   G2. GPU matches matrix Q^k for small n (reference implementation).
#   G3. Total marked-subspace probability matches analytic sin²((2k+1)θ_a).
#   G4. Uniform-prep GPU AA matches GPU Grover (if we also had that dispatched).
#   G5. Hamming-ball prep GPU matches CPU.
#
# Run (requires CUDA):
#   cd qADV && julia --project=. -e 'using CUDA; include("test/quantum/test_amplitude_amplification_gpu.jl")'

using Test
using qADV
using CUDA
using LinearAlgebra
using Random: MersenneTwister

@assert CUDA.functional() "CUDA not functional — skipping GPU tests"

function build_Q_matrix(n::Int, marked_indices::Vector{Int}, psi::Vector{ComplexF64})
    N = 1 << n
    Schi = Diagonal(ComplexF64[i - 1 in marked_indices ? -1.0 : 1.0 for i in 1:N])
    R = 2 * (psi * psi') - Matrix{ComplexF64}(I, N, N)
    R * Schi
end

@testset "AmplitudeAmplification GPU" begin

#==============================================================================#
# G1. GPU aa_iterate! matches CPU bit-exact (up to FP)
#==============================================================================#
@testset "G1: GPU vs CPU identical state evolution (uniform prep)" begin
    for n in [4, 6, 8]
        N = 2^n
        M = 3
        Ez = zeros(N); for i in 1:M; Ez[i] = -1.0; end

        aa_cpu = AmplitudeAmplification(n, Ez, -0.5; mode=:state_vector,
                                         backend=:cpu, rng=MersenneTwister(1))
        aa_gpu = AmplitudeAmplification(n, Ez, -0.5; mode=:state_vector,
                                         backend=:gpu, rng=MersenneTwister(1))

        for k in [0, 1, 3, 7]
            state_cpu = aa_search(aa_cpu; iterations=k)
            state_gpu = Array(aa_search_gpu(aa_gpu; iterations=k))
            @test isapprox(state_cpu, state_gpu; atol=1e-10)
        end
    end
end

#==============================================================================#
# G2. GPU matches matrix Q^k reference
#==============================================================================#
@testset "G2: GPU Q^k matches explicit matrix" begin
    n = 4; N = 2^n
    marked = [3, 7]
    Ez = zeros(N); for m in marked; Ez[m + 1] = -1.0; end

    aa_gpu = AmplitudeAmplification(n, Ez, -0.5; mode=:state_vector,
                                     backend=:gpu, rng=MersenneTwister(1))
    Q = build_Q_matrix(n, aa_gpu.marked_indices, aa_gpu.psi)

    for k in 0:5
        state_jl = Array(aa_search_gpu(aa_gpu; iterations=k))
        state_ref = (Q^k) * aa_gpu.psi
        @test isapprox(state_jl, state_ref; atol=1e-9)
    end
end

#==============================================================================#
# G3. Success probability matches analytic
#==============================================================================#
@testset "G3: P(marked) matches sin²((2k+1)θ_a) — Hamming ball prep" begin
    n = 5; N = 2^n
    z0 = 0; d = 2
    marked = Int[i for i in 0:N-1 if count_ones(xor(i, z0)) == 1]
    Ez = fill(1.0, N); for m in marked; Ez[m + 1] = -1.0; end

    aa_gpu = AmplitudeAmplification(n, Ez, 0.0;
        prepare! = prepare_hamming_ball!, prepare_args = (z0, d, n),
        mode=:state_vector, backend=:gpu, rng=MersenneTwister(1))

    for k in 0:aa_gpu.k_opt + 1
        state = Array(aa_search_gpu(aa_gpu; iterations=k))
        p_state = sum(abs2(state[m + 1]) for m in aa_gpu.marked_indices)
        p_analytic = aa_success_probability(aa_gpu, k)
        @test isapprox(p_state, p_analytic; atol=1e-10)
    end
end

#==============================================================================#
# G4. Hamming ball prep CPU vs GPU
#==============================================================================#
@testset "G4: Hamming ball prep — GPU state ≈ CPU state" begin
    n = 6; N = 2^n
    z0 = 13; d = 2
    marked = [0, 5, 11, 14]
    Ez = fill(1.0, N); for m in marked; Ez[m + 1] = -1.0; end

    aa_cpu = AmplitudeAmplification(n, Ez, 0.0;
        prepare! = prepare_hamming_ball!, prepare_args = (z0, d, n),
        mode=:state_vector, backend=:cpu, rng=MersenneTwister(42))
    aa_gpu = AmplitudeAmplification(n, Ez, 0.0;
        prepare! = prepare_hamming_ball!, prepare_args = (z0, d, n),
        mode=:state_vector, backend=:gpu, rng=MersenneTwister(42))

    for k in [0, 1, 2, 5]
        state_cpu = aa_search(aa_cpu; iterations=k)
        state_gpu = Array(aa_search_gpu(aa_gpu; iterations=k))
        @test isapprox(state_cpu, state_gpu; atol=1e-10)
    end
end

end

println("\nAll AmplitudeAmplification GPU tests passed!")
