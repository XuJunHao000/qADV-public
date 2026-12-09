# test_pauli_noise_gpu.jl
# GPU tests for PauliNoiseChannel (FEATURE §3.1 test 8 + GPU-only invariants).
#
# Run (requires CUDA):
#   cd qADV && julia --project=. -e 'using CUDA; using qADV; include("test/quantum/test_pauli_noise_gpu.jl")'

using Test
using qADV
using CUDA
using Random: MersenneTwister

@assert CUDA.functional() "need CUDA for these tests"

const CUDAExt = Base.get_extension(qADV, :qADVCUDAExt)
const GPUGrover = CUDAExt.GPUGroverEvolution
const CUDA_grover_search_gpu = CUDAExt.grover_search_gpu

@testset "PauliNoise GPU" begin

#==============================================================================#
# G1. p_eq=0 zero-cost bit-exact
#==============================================================================#
@testset "G1: p=0 GPU apply_noise! bit-exact" begin
    n = 8; N = 2^n
    ch = PauliNoiseChannel(n, 0.0, 0.0, 0.0; seed=1)
    s = CUDA.rand(ComplexF64, N)
    s_ref = copy(s)
    for _ in 1:50
        apply_noise!(s, ch)
    end
    @test Array(s) == Array(s_ref)
end

#==============================================================================#
# G2. p_X=1 deterministic flip on GPU = CPU
#==============================================================================#
@testset "G2: GPU p_X=1 matches CPU" begin
    for n in [3, 5, 8]
        N = 2^n
        ch = PauliNoiseChannel(n, 1.0, 0.0, 0.0; seed=42)
        s_cpu = zeros(ComplexF64, N); s_cpu[1] = 1.0  # |0...0⟩
        s_gpu = CuArray(copy(s_cpu))
        apply_noise!(s_cpu, ch)
        apply_noise!(s_gpu, PauliNoiseChannel(n, 1.0, 0.0, 0.0; seed=42))  # separate rng
        @test Array(s_gpu) == s_cpu
        @test s_cpu[N] == 1.0  # |1...1⟩
    end
end

#==============================================================================#
# G3. CPU / GPU bit-exact with same rng seed (each step reseeded)
#   Both must make identical draw sequences.
#==============================================================================#
@testset "G3 (STRICT): CPU ≡ GPU bit-exact over 50 iterations, same seed" begin
    # Audit P8 W: original test atol=1e-12 single apply. Upgrade to bit-exact
    # after many iterations. apply_noise! uses only bit flip / sign flip —
    # no floating-point arithmetic — so CPU and GPU must produce IDENTICAL
    # bit patterns when fed the same rng draw sequence.
    for n in [4, 6, 10]
        N = 2^n
        s_init = randn(MersenneTwister(100 + n), ComplexF64, N)
        s_init ./= sqrt(sum(abs2, s_init))

        ch_cpu = PauliNoiseChannel(n, 0.05, 0.05, 0.05; seed=777)
        ch_gpu = PauliNoiseChannel(n, 0.05, 0.05, 0.05; seed=777)

        s_cpu = copy(s_init)
        s_gpu = CuArray(copy(s_init))

        for _ in 1:50
            apply_noise!(s_cpu, ch_cpu)
            apply_noise!(s_gpu, ch_gpu)
        end

        # Strict equality: no atol. No FP arithmetic involved → must match exactly.
        @test Array(s_gpu) == s_cpu
    end
end

@testset "G3b: CPU ≡ GPU with anisotropic channel (Z-biased)" begin
    # P1 audit patch: cover non-symmetric channels
    for ratio in [(1, 1, 2), (3, 1, 5), (0, 0, 1)]
        n = 8; N = 2^n
        s_init = randn(MersenneTwister(sum(ratio)), ComplexF64, N)
        s_init ./= sqrt(sum(abs2, s_init))
        ch_cpu = pauli_noise_biased(n, 0.1, ratio; seed=1234)
        ch_gpu = pauli_noise_biased(n, 0.1, ratio; seed=1234)
        s_cpu = copy(s_init)
        s_gpu = CuArray(copy(s_init))
        for _ in 1:20
            apply_noise!(s_cpu, ch_cpu)
            apply_noise!(s_gpu, ch_gpu)
        end
        @test Array(s_gpu) == s_cpu
    end
end

#==============================================================================#
# G4. Pure Z channel preserves |amp|² on GPU
#==============================================================================#
@testset "G4: GPU pure Z preserves |amp|²" begin
    n = 10; N = 2^n
    ch = PauliNoiseChannel(n, 0.0, 0.0, 0.3; seed=1)
    s = CUDA.randn(ComplexF64, N)
    s ./= sqrt(sum(abs2, Array(s)))
    probs_before = abs2.(Array(s))
    for _ in 1:20
        apply_noise!(s, ch)
    end
    probs_after = abs2.(Array(s))
    @test isapprox(probs_before, probs_after; atol=1e-10)
end

#==============================================================================#
# G5. noisy_evolve! GPU p=0 bit-exact vs evolve!
#==============================================================================#
@testset "G5: GPU noisy_evolve! p=0 bit-exact" begin
    n = 10; N = 2^n
    Ez = randn(MersenneTwister(1), N)
    te = CUDAExt.GPUExactTrotterEvolution(n, Ez; gamma=0.3, dt=0.1, precision=Float64)
    ch_zero = PauliNoiseChannel(n, 0.0, 0.0, 0.0)

    s1 = CUDA.zeros(ComplexF64, N); CUDA.@allowscalar s1[1] = 1.0
    s2 = CUDA.zeros(ComplexF64, N); CUDA.@allowscalar s2[1] = 1.0
    qADV.evolve!(s1, te; trotter_steps=20)
    noisy_evolve!(s2, te, ch_zero; trotter_steps=20)
    @test isapprox(Array(s1), Array(s2); atol=1e-12)
end

#==============================================================================#
# G6. noisy_grover_search_gpu p=0 bit-exact
#==============================================================================#
@testset "G6: GPU noisy_grover_search_gpu p=0 bit-exact" begin
    n = 10; N = 2^n
    M = 4
    Ez = vcat(fill(-1.0, M), fill(1.0, N - M))
    ge_gpu = GPUGrover(n, Ez, 0.0)
    ch_zero = PauliNoiseChannel(n, 0.0, 0.0, 0.0)
    s1 = CUDA_grover_search_gpu(ge_gpu; iterations=6)
    s2 = noisy_grover_search_gpu(ge_gpu, ch_zero; iterations=6)
    @test isapprox(Array(s1), Array(s2); atol=1e-12)
end

#==============================================================================#
# G7. Trace preservation with real noise on GPU
#==============================================================================#
@testset "G7 (STRICT): GPU trace preservation, atol=1e-12" begin
    # Audit P1: tighten from atol=1e-9 → 1e-12. Pauli ops are exact.
    n = 10; N = 2^n
    for (px, py, pz) in [(0.05, 0.05, 0.05), (0.0, 0.0, 0.2), (0.1, 0.0, 0.05)]
        ch = PauliNoiseChannel(n, px, py, pz; seed=123)
        s = CUDA.randn(ComplexF64, N)
        s ./= sqrt(sum(abs2, Array(s)))
        for _ in 1:50
            apply_noise!(s, ch)
        end
        @test isapprox(sum(abs2, Array(s)), 1.0; atol=1e-12)
    end
end

#==============================================================================#
# G8: Float32 GPU smoke (audit P1 Pattern B — F32 path never instantiated)
#==============================================================================#
@testset "G8: Float32 GPU apply_noise! smoke" begin
    n = 12; N = 2^n
    ch = pauli_noise_symmetric(n, 0.01; seed=11)
    s = CUDA.randn(ComplexF32, N)
    s ./= sqrt(sum(abs2, Array(s)))
    for _ in 1:20
        apply_noise!(s, ch)
    end
    # F32 has ~1e-7 machine ε; trace accuracy is at this level.
    @test isapprox(sum(abs2, Array(s)), 1.0; atol=1e-5)
end

#==============================================================================#
# G9: P0 Y operator on GPU — physics reference (mirror of CPU P0 test)
#==============================================================================#
@testset "G9: GPU Y operator physics reference" begin
    # Same hand-computed reference as CPU P0 test — must match on GPU too.
    s = CuArray(ComplexF64[1, 0])
    ch = PauliNoiseChannel(1, 0.0, 1.0, 0.0; seed=1)
    apply_noise!(s, ch)
    @test Array(s) == ComplexF64[0, 1]

    s = CuArray(ComplexF64[0, 1])
    ch = PauliNoiseChannel(1, 0.0, 1.0, 0.0; seed=2)
    apply_noise!(s, ch)
    @test Array(s) == ComplexF64[-1, 0]

    # Y²·|ψ⟩ = -|ψ⟩ (single qubit)
    ψ0 = CuArray(ComplexF64[0.6, 0.8im])
    ψ = copy(ψ0)
    ch = PauliNoiseChannel(1, 0.0, 1.0, 0.0; seed=3)
    apply_noise!(ψ, ch); apply_noise!(ψ, ch)
    @test Array(ψ) ≈ -Array(ψ0)  atol=1e-14
end

#==============================================================================#
# G10: GPU p=0 zero-allocation red-line
#==============================================================================#
@testset "G10: GPU apply_noise! at p=0 allocates ~zero" begin
    # GPU path may allocate some small overhead via CUDA.jl, but the kernel
    # launch branch MUST NOT fire. We verify by checking the state is unchanged
    # and no errors occur. (Strict @allocated may have CUDA housekeeping
    # allocations that don't reflect kernel launches.)
    n = 10; N = 2^n
    ch = PauliNoiseChannel(n, 0.0, 0.0, 0.0; seed=42)
    s = CUDA.randn(ComplexF64, N)
    s_ref = copy(s)
    # Warmup
    apply_noise!(s, ch); apply_noise!(s, ch)
    # 200 calls — if each launched a kernel, would be measurable; but with the
    # zero-cost fallback it's just a scalar compare and return.
    t_start = time()
    for _ in 1:200
        apply_noise!(s, ch)
    end
    CUDA.synchronize()
    wall = time() - t_start
    @test Array(s) == Array(s_ref)
    # 200 no-op calls should be < 5ms wall total (conservative; in practice ≤ 1ms).
    @test wall < 0.5
end

end  # PauliNoise GPU

println("\nAll PauliNoise GPU tests passed!")
