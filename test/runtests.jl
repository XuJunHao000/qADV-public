using Test
using qADV

@testset "qADV.jl" begin

    @testset "Perturbation functions" begin
        # XOR perturbation
        @test apply_perturbation(0b1010, 0b0011) == 0b1001
        @test apply_perturbation(0, 5) == 5

        # Hamming distance and weight
        @test hamming_distance(0b1010, 0b0011) == 2  # XOR = 0b1001, 2 bits
        @test hamming_weight(0b1111) == 4
        @test hamming_weight(0) == 0
    end

    @testset "Artificial classifiers" begin
        # Hamming threshold classifier
        classifier, meta = create_hamming_threshold_classifier(8, 2)
        @test classifier(0) == 1  # 0 bits <= 2
        @test classifier(0b11) == 1  # 2 bits <= 2
        @test classifier(0b111) == 0  # 3 bits > 2
        @test meta.type == "hamming_threshold"
        @test meta.n_qubits == 8
    end

    @testset "Classical MH samplers" begin
        # Simple energy function: solutions have low energy
        solution_set = Set([1, 2, 3])
        energy_func = create_energy_function_from_classifier(
            x -> x in solution_set ? 1 : 0;
            barrier_energy=10.0
        )
        @test energy_func(1) == 0.0  # solution
        @test energy_func(100) == 10.0  # non-solution

        # LocalMH sampler runs
        sampler = LocalMHSampler(8, energy_func; temperature=1.0, seed=42)
        result = run_chain!(sampler, 0, 100; solution_set=solution_set)
        @test length(result.samples) == 100
        @test result.accept_rate >= 0.0
        @test result.accept_rate <= 1.0
    end

    @testset "Core attack metrics" begin
        samples = [1, 2, 3, 4, 5, 1, 2, 3]
        solution_set = Set([1, 2, 3])

        asr = compute_attack_success_rate(samples, solution_set)
        @test asr == 3/3  # 3 unique solutions found out of 3 total solutions

        # Verify ASR counts unique solutions, not repeated visits
        repeated_samples = [1, 1, 1, 1, 1]  # same solution visited 5 times
        big_solution_set = Set([1, 2, 3, 4, 5])
        @test compute_attack_success_rate(repeated_samples, big_solution_set) == 1/5  # only 1 unique out of 5

        n_unique = compute_unique_solution_count(samples, solution_set)
        @test n_unique == 3  # unique: 1, 2, 3

        af = compute_advantage_factor(0.8, 0.4)
        @test af == 2.0

        af_inf = compute_advantage_factor(0.5, 0.0)
        @test af_inf == Inf

        # First hit time
        hit_time = compute_first_hit_time(samples, solution_set)
        @test hit_time == 1  # first sample is solution

        hit_time_none = compute_first_hit_time([100, 200], solution_set)
        @test hit_time_none === nothing

        # Success vs budget curve
        first_hit_times = Union{Int, Nothing}[1, 5, 10, nothing, 3]
        curve = compute_success_vs_budget_curve(first_hit_times, 1:10)
        @test curve[1] == 1/5  # only run 1 succeeded at budget 1
        @test curve[5] == 3/5  # runs 1, 3, 5 succeeded at budget 5
        @test curve[10] == 4/5  # runs 1, 2, 3, 5 succeeded at budget 10

        # Conditional hit statistics
        stats = compute_conditional_hit_statistics(first_hit_times)
        @test stats["n_success"] == 4
        @test stats["n_total"] == 5
    end

    @testset "Bitcount classifier" begin
        classifier = create_bitcount_classifier(5)
        @test classifier(0b0000) == 0  # 0 ones
        @test classifier(0b0011) == 2  # 2 ones
        @test classifier(0b1111) == 4  # 4 ones
        @test classifier(0b11111) == 0  # 5 ones % 5 = 0
    end

    @testset "Experiment config" begin
        config = ExperimentConfig(
            n_classes = 5,
            bits_per_dim = 10,
            source_class = 0,
            target_class = 2
        )
        validate(config)

        breakpoints = generate_breakpoints(config)
        @test length(breakpoints) == 4  # n_classes - 1

        energy_vec = generate_energy_vector(config)
        @test length(energy_vec) == 5
        @test energy_vec[1] == config.resonance_energy  # source
        @test energy_vec[3] == config.resonance_energy  # target
        @test energy_vec[2] == config.barrier_energy  # other
    end

    @testset "Energy landscape presets" begin
        # Detuning landscape
        En = create_detuning_landscape(5, 0, 2; delta=0.0, barrier_energy=10.0)
        @test En[1] == 0.0  # source
        @test En[3] == 0.0  # target
        @test En[2] == 10.0  # barrier

        # Uniform spacing
        En2 = create_uniform_spacing_landscape(5, 1, 3)
        @test En2[2] == En2[4]  # source resonates with target

        # Flat (negative control)
        En3 = create_flat_landscape(5; energy=5.0)
        @test all(e == 5.0 for e in En3)
    end

    @testset "Piecewise constant model" begin
        model = PiecewiseConstantModel(
            [-1.0, 1.0],  # 2 breakpoints
            [0.0, 1.0, 2.0],  # 3 values
            (-2.0, 2.0)
        )
        @test evaluate(model, -1.5) == 0.0  # first region
        @test evaluate(model, 0.0) == 1.0   # middle region
        @test evaluate(model, 1.5) == 2.0   # last region

        # dimension and get_global_minimum
        @test dimension(model) == 1
        pos, val = get_global_minimum(model)
        @test val == 0.0  # minimum value
        @test length(pos) == 1
    end

    @testset "Cluster output metrics" begin
        samples = [10, 1, 2, 1, 3, 20, 2, 4, 30, 5]
        solution_set = Set([1, 2, 3, 4, 5])
        first_hit = 2  # index of first solution (value 1)

        pdr = compute_post_hit_discovery_rate(samples, solution_set, first_hit; window_L=5)
        @test pdr > 0.0

        phd = compute_post_hit_diversity(samples, solution_set, first_hit; window_L=5)
        @test phd >= 0.0

        bi = compute_burstiness_index(samples, solution_set, first_hit; window_L=8, short_window=2)
        @test bi >= 1.0
    end

end

# Sparse-RS sampler tests live in their own file (paper-faithful single-pixel L0).
include("test_sparse_rs_sampler.jl")

# HB-Classical sampler tests (Sequential walker — apple-to-apple classical
# counterpart to HBAA).
include("test_hb_classical_sampler.jl")

# vanilla Grover sampler tests (Fixed-k* i.i.d. Grover with two-stage QPE
# counting + retry-until-marked).
include("test_vanilla_grover_sampler.jl")

# vanilla Grover paper-claim strength guards (REPORT/DESIGN 2026-04-28).
# Tests A1–A14 (excl. A10 — needs sampler API) close the audit gap on
# App. C.1–C.3 claims S1–S15.
include("test_vanilla_grover_audit.jl")

# HBAA paper-claim strength guards (REPORT/DESIGN 2026-04-28).
# Tests H1–H14 close the audit gap on App. structured-aa + hbaa-production
# claims H1–H19 (HP1–HP6 pipeline integration in
# test_hbaa_pipeline_integration.jl, NOT in this runtests).
include("test_hbaa_audit.jl")

# GAS-BBHT sampler tests (Dürr-Høyer 1996 + Boyer-Brassard-Høyer-Tapp 1998
# adaptive Grover minimization).
include("test_gas_bbht_sampler.jl")

# GAS-BBHT pipeline integration: run_neurips_pipeline / 9-column CSV schema /
# oracle-honest accounting invariants per DESIGN §6.5.
include("test_gas_bbht_pipeline_integration.jl")

# GAS-BBHT-BH sampler tests (Bulger 2005 quantum basin hopping — Hamming-1
# best-neighbor steepest-descent + GAS-BBHT quantum jump).
include("test_gas_bbht_bh_sampler.jl")

# Quench-BH sampler tests (Frobenius-normalised Hamiltonian, Layden 2023
# Nature mode — Hamming-1 best-neighbor hill-climb + quench jump).
include("test_quench_bh_sampler.jl")

# Quench-T-BH sampler tests (threshold + transverse-field direct mode —
# Hamming-1 best-neighbor hill-climb on binary landscape + quench jump).
include("test_quench_t_bh_sampler.jl")

# Core primitives are part of this package and tested in the same environment.
include("quantum/runtests.jl")
include("test_benchmark_metadata.jl")
