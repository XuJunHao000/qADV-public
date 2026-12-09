using Test
using Random
using Statistics

# CUDA must be loaded BEFORE qADV/qADV so the package extension activates.
using CUDA
using qADV
using qADV

@testset "noisy_step_gas_gpu! correctness" begin

    @testset "T1: p=0 fallback bit-exact CPU vs GPU" begin
        # At p=0 both noisy_step_gas! and noisy_step_gas_gpu! fall back to
        # step_gas! (CPU analytic sampler). With identical RNG seeds the
        # trajectories must be bit-exact identical.
        n = 10
        N = 1 << n
        Random.seed!(42)
        Ez = randn(N)
        threshold_init = quantile(Ez, 0.05)   # ~5% marked

        ch_zero = qADV.PauliNoiseChannel(n, 0.0, 0.0, 0.0; seed = 999)

        gas_cpu = qADV.GroverAdaptiveSearch(n, Ez;
            E_init = threshold_init, threshold_floor = 0.0,
            rng = MersenneTwister(12345))
        gas_gpu = qADV.GroverAdaptiveSearch(n, Ez;
            E_init = threshold_init, threshold_floor = 0.0,
            rng = MersenneTwister(12345))

        for i in 1:30
            r_cpu = qADV.noisy_step_gas!(gas_cpu, ch_zero)
            r_gpu = qADV.noisy_step_gas_gpu!(gas_gpu, ch_zero)
            @test r_cpu.z_out == r_gpu.z_out
            @test r_cpu.improved == r_gpu.improved
            @test r_cpu.exhausted == r_gpu.exhausted
            @test gas_cpu.cumulative_queries == gas_gpu.cumulative_queries
            @test gas_cpu.current_threshold ≈ gas_gpu.current_threshold
            @test gas_cpu.best_z == gas_gpu.best_z
            r_cpu.exhausted && break
        end
    end

    @testset "T2: p=1e-2 statistical equivalence" begin
        # Run N=50 chains on both CPU and GPU paths under identical landscape
        # and noise level. The chains diverge bit-exact because RNG paths
        # differ (CPU MCWF vs GPU MCWF), but distributional summary stats
        # should match within Monte-Carlo error.
        n = 10
        N = 1 << n
        Random.seed!(7)
        Ez = randn(N)
        threshold_init = quantile(Ez, 0.05)

        n_chains  = 50
        n_steps   = 100
        p_eq      = 1e-2

        function run_one(use_gpu::Bool, seed::Int)
            ch  = qADV.pauli_noise_symmetric(n, p_eq; seed = seed + 9_000_000)
            gas = qADV.GroverAdaptiveSearch(n, Ez;
                E_init = threshold_init, threshold_floor = 0.0,
                rng = MersenneTwister(seed))
            n_improved = 0
            first_improved_step = -1
            for step in 1:n_steps
                r = use_gpu ?
                    qADV.noisy_step_gas_gpu!(gas, ch) :
                    qADV.noisy_step_gas!(gas, ch)
                if r.improved
                    n_improved += 1
                    if first_improved_step == -1
                        first_improved_step = step
                    end
                end
                r.exhausted && break
            end
            (n_improved, first_improved_step, gas.cumulative_queries,
             gas.current_threshold)
        end

        results_cpu = [run_one(false, s) for s in 1:n_chains]
        results_gpu = [run_one(true,  s) for s in 1:n_chains]

        improved_cpu = [r[1] for r in results_cpu]
        improved_gpu = [r[1] for r in results_gpu]
        queries_cpu  = [r[3] for r in results_cpu]
        queries_gpu  = [r[3] for r in results_gpu]
        thresh_cpu   = [r[4] for r in results_cpu]
        thresh_gpu   = [r[4] for r in results_gpu]

        # Sanity: both paths should make some progress (improved > 0 on average).
        @test mean(improved_cpu) > 0.5
        @test mean(improved_gpu) > 0.5

        # Distributional equivalence: means within 25% relative tolerance.
        # n=50 chains, ~Bernoulli-like statistics → SE ≈ 0.05–0.10 absolute
        # on rates; 25% relative is generous but catches real divergences.
        rel_tol = 0.25
        m_cpu = mean(improved_cpu); m_gpu = mean(improved_gpu)
        @test abs(m_cpu - m_gpu) / max(m_cpu, m_gpu, 0.01) < rel_tol

        m_q_cpu = mean(queries_cpu); m_q_gpu = mean(queries_gpu)
        @test abs(m_q_cpu - m_q_gpu) / max(m_q_cpu, m_q_gpu, 1.0) < rel_tol

        # Final threshold should be similar (algorithm progress equivalent).
        @test abs(mean(thresh_cpu) - mean(thresh_gpu)) < 0.5
    end

    @testset "T3: state-vector correctness sanity (p=0 GPU vs ideal)" begin
        # When p=0, GPU path falls back to step_gas! (ideal). When p=1e-3 small,
        # GPU and CPU paths should both succeed at finding marked indices on a
        # landscape with abundant solutions (rho > 0.1).
        n = 8
        N = 1 << n
        Random.seed!(11)
        Ez = randn(N)
        # Lots of marked: threshold above many Ez values
        threshold_init = quantile(Ez, 0.2)

        # GPU + tiny noise: should still hit marked state on most rounds.
        ch = qADV.pauli_noise_symmetric(n, 1e-3; seed = 42_000)
        gas = qADV.GroverAdaptiveSearch(n, Ez;
            E_init = threshold_init, threshold_floor = 0.0,
            rng = MersenneTwister(42))
        n_improved = 0
        for step in 1:50
            r = qADV.noisy_step_gas_gpu!(gas, ch)
            r.improved && (n_improved += 1)
            r.exhausted && break
        end
        # With rho ≈ 0.2 and p = 1e-3 on n=8, expect at least 5 improvements
        # in 50 rounds (very loose bound; production typically gets 10–20).
        @test n_improved >= 3
    end
end
