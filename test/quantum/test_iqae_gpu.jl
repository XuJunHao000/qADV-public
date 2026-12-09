# test_iqae_gpu.jl
# GPU tests for IterativeQuantumAmplitudeEstimation.
#
# Verification strategy:
#   G1. GPU state vector bit-exact-equivalent to CPU up to FP precision
#       (grover_search_gpu vs grover_search for identical ge/E0).
#   G2. GPU-mode IQAE recovers true a within ε (same as CPU).
#   G3. CPU vs GPU IQAE: identical rng seed → statistically close (not bit-exact
#       because sampling path differs: CPU uses sample() on ComplexF64 host state,
#       GPU uses CDF+inverse on host-pulled |amp|² — same math, same rng, identical).
#
# Run (requires CUDA):
#   cd qADV && julia --project=. -e 'using CUDA; include("test/quantum/test_iqae_gpu.jl")'

using Test
using qADV
using CUDA
using Random: MersenneTwister

@assert CUDA.functional() "CUDA not functional — skipping GPU tests"

const CUDAExt = Base.get_extension(qADV, :qADVCUDAExt)
const GPUGrover = CUDAExt.GPUGroverEvolution
const grover_search_gpu = CUDAExt.grover_search_gpu
const grover_iterate_gpu! = CUDAExt.grover_iterate_gpu!

@testset "IQAE GPU" begin

#==============================================================================#
# G1. GPU grover state vs CPU grover state (bit-exact up to FP)
#==============================================================================#
@testset "G1: GPU grover_search state ≈ CPU state" begin
    for n in [5, 8, 10]
        N = 2^n
        M = max(1, round(Int, N / 8))
        Ez = vcat(fill(-1.0, M), fill(1.0, N - M))

        ge_cpu = GroverEvolution(n, Ez; E0=0.0)
        # Need to access internal CUDA extension type
        ge_gpu = GPUGrover(n, Ez, 0.0)

        for k in [0, 1, 3, 10]
            state_cpu = grover_search(ge_cpu; iterations=k)
            state_gpu_dev = grover_search_gpu(ge_gpu; iterations=k)
            state_gpu = Array(state_gpu_dev)
            @test length(state_cpu) == length(state_gpu)
            # Both should be in the same 2D subspace — all marked equal, all unmarked equal.
            # Compare amplitude magnitude on marked vs unmarked groups.
            p_cpu_marked = sum(abs2(state_cpu[i + 1]) for i in 0:M-1)
            p_gpu_marked = sum(abs2(state_gpu[i + 1]) for i in 0:M-1)
            @test isapprox(p_cpu_marked, p_gpu_marked; atol=1e-10)
            # Overall state vector match
            @test isapprox(state_cpu, state_gpu; atol=1e-10)
        end
    end
end

#==============================================================================#
# G2. GPU IQAE recovers true a
#==============================================================================#
@testset "G2: GPU IQAE recovers true a" begin
    for (n, M_true) in [(10, 16), (12, 4)]
        N = 2^n
        Ez = vcat(fill(-1.0, M_true), fill(1.0, N - M_true))
        a_true = M_true / N
        iqae = IterativeQuantumAmplitudeEstimation(
            n, Ez, 0.0;
            schedule=IQAESchedule(epsilon_target=0.01, alpha=0.05,
                                   n_shots_per_round=300, T_max=15),
            mode=:state_vector, backend=:gpu,
            rng=MersenneTwister(n * 100)
        )
        result = run_iqae!(iqae; max_queries=10^6)
        @test result.a_lo - 1e-8 <= a_true <= result.a_hi + 1e-8
        if result.reason == :precision_reached
            @test abs(result.a_hat - a_true) <= 0.02
        end
    end
end

#==============================================================================#
# G3. CPU vs GPU IQAE — statistical agreement
#==============================================================================#
@testset "G3: CPU vs GPU IQAE agree statistically" begin
    # Both paths receive Binomial(n_shots, p_exact) internally. Same rng should
    # therefore produce the same sample counts per round. In practice the
    # sampling discretization (direct Binomial on host vs CDF draw from GPU state)
    # differ in how the uniform draws are consumed, so we compare CIs rather
    # than bit-exact.
    n = 8; N = 2^n; M = 8
    Ez = vcat(fill(-1.0, M), fill(1.0, N - M))
    a_true = M / N

    iqae_cpu = IterativeQuantumAmplitudeEstimation(
        n, Ez, 0.0;
        schedule=IQAESchedule(epsilon_target=0.01, n_shots_per_round=200, T_max=12),
        mode=:state_vector, backend=:cpu, rng=MersenneTwister(555)
    )
    r_cpu = run_iqae!(iqae_cpu; max_queries=10^6)

    iqae_gpu = IterativeQuantumAmplitudeEstimation(
        n, Ez, 0.0;
        schedule=IQAESchedule(epsilon_target=0.01, n_shots_per_round=200, T_max=12),
        mode=:state_vector, backend=:gpu, rng=MersenneTwister(555)
    )
    r_gpu = run_iqae!(iqae_gpu; max_queries=10^6)

    @test r_cpu.a_lo - 1e-8 <= a_true <= r_cpu.a_hi + 1e-8
    @test r_gpu.a_lo - 1e-8 <= a_true <= r_gpu.a_hi + 1e-8
    # Estimates should agree within combined CI widths.
    max_hw = max((r_cpu.a_hi - r_cpu.a_lo), (r_gpu.a_hi - r_gpu.a_lo))
    @test abs(r_cpu.a_hat - r_gpu.a_hat) <= 2 * max_hw + 0.02
end

@testset "G4: GPU handles degenerate r=0 / r=N" begin
    n = 5; N = 2^n
    Ez_empty = fill(1.0, N)
    # r=0 — no marked states. GPU handle still valid.
    iqae0 = IterativeQuantumAmplitudeEstimation(
        n, Ez_empty, 0.0;
        schedule=IQAESchedule(epsilon_target=0.05, n_shots_per_round=100, T_max=6),
        mode=:state_vector, backend=:gpu, rng=MersenneTwister(1))
    r0 = run_iqae!(iqae0)
    @test r0.a_lo <= 1e-6

    Ez_all = fill(-1.0, N)
    iqaeN = IterativeQuantumAmplitudeEstimation(
        n, Ez_all, 0.0;
        schedule=IQAESchedule(epsilon_target=0.05, n_shots_per_round=200, T_max=10),
        mode=:state_vector, backend=:gpu, rng=MersenneTwister(1))
    rN = run_iqae!(iqaeN)
    # r=N → true a=1, θ_true=π/2. IQAE must produce CI bracketing a=1
    # (substantive check — replaces earlier tautological `a_hi ≥ 0`).
    @test rN.a_hi <= 1.0 + 1e-8
    @test rN.a_lo >= 1.0 - 5 * 0.05  # a_lo within 5ε_target of truth
end

end  # @testset

println("\nAll IQAE GPU tests passed!")
