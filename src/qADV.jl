"""
qADV - Quantum Adversarial Level-Set Sampling

Quantum-enhanced level-set sampling for adversarial examples and energy landscape exploration.

Includes encoding, quantum evolution, quantum counting, and state diagnostics in this package.
"""
module qADV

using Random
using Statistics
using JSON
using Combinatorics

# Integrated quantum algorithms and diagnostics

# Core algorithms (quantum_core_algorithms/)
include("quantum_core_algorithms/Encoding.jl")
include("quantum_core_algorithms/Energy.jl")
include("quantum_core_algorithms/EnergyCache.jl")
include("quantum_core_algorithms/FWHT.jl")          # Fast Walsh-Hadamard Transform
include("quantum_core_algorithms/ExactTrotter.jl")  # C backend with OpenMP
include("quantum_core_algorithms/QuantumCounting.jl")        # Gao 2022 PRR §II.D quantum counting (PE on Grover)
include("quantum_core_algorithms/GroverAnalytic.jl") # Exact analytic Grover formulas (uses QuantumCounting)
include("quantum_core_algorithms/GroverEvolution.jl") # C backend full state-vector Grover
include("quantum_core_algorithms/GroverAdaptiveSearch.jl") # Dürr-Høyer + BBHT adaptive search
include("quantum_core_algorithms/AmplitudeAmplification.jl") # Brassard 2002 AA (generalized Grover from non-uniform |ψ⟩)
include("quantum_core_algorithms/IQAE.jl")                   # Grinko 2021 IQAE (quantum counting w/o QFT)
include("quantum_core_algorithms/PauliNoise.jl")             # Anisotropic Pauli channel (NISQ MCWF) — must precede SequentialHammingBallAA which references PauliNoiseChannel in signatures
include("quantum_core_algorithms/SequentialHammingBallAA.jl") # P2 HBAA: always-update walker + cached counting
include("quantum_core_algorithms/AverageMHAcceptance.jl")  # MH acceptance rate metrics
include("quantum_state_diagnostic_tools/HyperCubeProbability.jl")

# Diagnostic Tools (quantum_state_diagnostic_tools/)
include("quantum_state_diagnostic_tools/klocal_threshold.jl")
include("quantum_state_diagnostic_tools/HyperBallProbabilityAnalysis.jl")
include("quantum_state_diagnostic_tools/IsoEnergyTunneling.jl")
include("quantum_state_diagnostic_tools/HyperparameterSweepByAverageMHAcceptance.jl")
include("quantum_state_diagnostic_tools/ClassicalBaselineMH.jl")
include("quantum_state_diagnostic_tools/HammingShellProbability.jl")
include("quantum_state_diagnostic_tools/WKBResonanceDiagnostic.jl")
include("quantum_state_diagnostic_tools/KrylovExactEvolution.jl")

# Benchmark Functions (only double_well)
include("benchmark_test_functions/double_well.jl")

# Encoding exports
export ParameterEncoder, ParamConfig
export encode, decode, decode_batch
export gray_encode, gray_decode, gray_decode_scalar
export n_params

# Energy exports
export ContinuousEnergy, DiscreteEnergy, ClassifierEnergy
export compute_energy, build_energy_vector
export bayesian_energy
export ComputeBackend, CPUBackend, GPUBackend, gpu_available

# EnergyCache exports
export CacheEntry, CacheConfig, LRUCache
export cached_energy_vector, clear!, clear_disk!
export make_fullspace_key, make_subspace_key, grid_fixed_dims
export create_subspace_encoder, create_subspace_energy

# FWHT exports
export fwht!, fwht
export k_local_decomposition, reconstruct_from_klocal

# ExactTrotter exports
export ExactTrotterEvolution
export ThresholdTrotterEvolution, update_threshold, compute_threshold_alpha
export direct_field_coeffs, B_perp_from_c
export get_a_z, get_a_x
export evolve!  # In-place evolution with pre-computed phases
export evolve   # Convenience wrapper (GPU extension provides implementation)
export compute_alpha
export sample

# GroverAnalytic exports
export GroverAnalytic, GroverAnalytic_with_counting
export p_match, p_match_optimal, sample_grover
export quantum_counting_pmf, estimate_r_from_b

# GroverEvolution exports
export GroverEvolution, grover_iterate!, grover_search

# GroverAdaptiveSearch exports
export BBHTSchedule, next_m!, reset!
export GroverAdaptiveSearch, step_gas!, run_gas!
export GroverAdaptiveSearchWithLocalSearch, step_gas_bh!, run_gas_bh!

# AmplitudeAmplification exports (Brassard 2002)
export AmplitudeAmplification, AmplitudeAmplification_with_counting
export aa_iterate!, aa_search, aa_sample, aa_search_gpu
export aa_success_probability, aa_optimal_iterations
export prepare_uniform!, prepare_hamming_ball!

# Stub for GPU extension dispatch (actual implementation in ext/qADVCUDAExt.jl)
function aa_search_gpu end
function noisy_grover_search_gpu end
function noisy_step_gas_gpu! end

# IQAE exports (Grinko 2021)
export IQAESchedule, IterativeQuantumAmplitudeEstimation
export step_iqae!, run_iqae!, decide_detection
export AmplitudeEstimate
export find_next_k, chernoff_ci, clopper_pearson_ci, update_theta_from_p

# QuantumCounting exports (Gao 2022 PRR §II.D — PE on Grover operator)
export QuantumCountingPE, QuantumCountingResult
export quantum_counting_attempt
export pe_pmf, pe_pmf_state_vector, sample_pe_outcome, sample_pmf
export reconstruct_theta, bhmt_precision_bound
export gao_default_p, adaptive_counting_p, counting_oracle_cost

# SequentialHammingBallAA exports (P2 HBAA: always-update walker)
export SequentialHammingBallAA, sequential_hb_step!, run_sequential_hbaa!
export enumerate_hamming_ball, enumerate_hamming_ball!
export analytic_sample_one, recompute_ball_state!

# PauliNoise exports (anisotropic single-qubit Pauli channel under MCWF)
export PauliNoiseChannel
export pauli_noise_symmetric, pauli_noise_pure_dephasing, pauli_noise_biased
export apply_noise!, noisy_evolve!, noisy_grover_search, noisy_step_gas!
export noisy_step_gas_bh!, noisy_run_gas_bh!
export noisy_grover_search_gpu
export noisy_step_gas_gpu!
export noisy_aa_search, noisy_iqae!
export p_match_with_noise

# Function stub for GPU extension (implemented in ExactTrotter_GPU.jl)
function evolve end

# AverageMHAcceptance exports (GPU functions are internal, not exported)
export ProposalMetrics
export compute_metrics_from_state

# HyperparameterSweep exports
export SweepResults
export hyperparameter_sweep_mh_acceptance
export hyperparameter_sweep_mh_acceptance_gpu
export save_sweep_results_csv, find_optimal_params
export compute_alpha_from_valid

# ClassicalBaselineMH exports
export classical_baseline_mh_metrics
export save_classical_baseline, load_classical_baseline
export compute_uniform_random_metrics, compute_hamming1_metrics
export mh_accept_prob, get_hamming1_neighbors

# HyperCubeProbability exports
export compute_hypercube_probability
export compute_hypercube_probability_discrete

# HyperBallProbabilityAnalysis exports
export compute_p_hyper_ball_bruteforce
export compute_p_hyper_ball_dimension_block
export compute_p_hyper_ball_sampling
export compute_p_hyper_ball_box_bounds
export verify_hyper_ball_bounds
export decode_bitstring, encode_physical

# IsoEnergyTunneling exports
export iso_energy_metrics, iso_energy_phase_diagram
export build_iso_energy_set, random_initial_states, auto_epsilon

# HammingShellProbability exports
export hamming_shell_probability, hamming_shell_probabilities
export marked_transfer_probability, survival_probability

# WKBResonanceDiagnostic exports
export wkb_phase_center, wkb_phase_target
export nearest_resonance_n, resonance_diagnostic, resonance_table

# KrylovExactEvolution exports
export build_threshold_hamiltonian_sparse, krylov_expm_evolution, krylov_expm_observables

# Benchmark Test Functions exports (only double_well)
export DoubleWellParams, double_well, double_well_minimum, make_double_well
export DoubleWellBarrierParams, double_well_barrier, double_well_barrier_minima, make_double_well_barrier

# Adversarial perturbations, classifiers, samplers, and metrics
include("perturbation/adversarial_perturbation.jl")
include("artificial_classifiers/artificial_binary_classifiers.jl")
include("samplers/classical_mh_samplers.jl")
include("samplers/sparse_rs_sampler.jl")
include("samplers/vanilla_grover_sampler.jl")
include("samplers/gas_bbht_sampler.jl")
include("samplers/noisy_structured_aa_sampler.jl")
include("samplers/hbaa_sampler.jl")
include("samplers/hb_classical_sampler.jl")
include("samplers/quench_bh_sampler.jl")
include("samplers/quench_t_bh_sampler.jl")
include("samplers/gas_bbht_bh_sampler.jl")
include("metrics/core_attack_metrics.jl")
include("metrics/mechanistic_diagnostics.jl")
include("metrics/cluster_output_metrics.jl")

# Modules using the integrated quantum core
include("classifiers/bitcount_classifier.jl")
include("classifiers/breakpoint_classifier.jl")
include("samplers/resonance_sampler.jl")
include("experiment/config.jl")

# Utility modules
include("piecewise_constant_model.jl")
include("energy_landscape_presets.jl")

# ============================================================================
# Exports: Perturbation
# ============================================================================
export apply_perturbation, is_attack_successful
export enumerate_solutions, compute_solution_density
export hamming_distance, hamming_weight

# ============================================================================
# Exports: Artificial Classifiers
# ============================================================================
export ClassifierMetadata
export create_random_threshold_classifier
export create_clustered_classifier
export create_hamming_threshold_classifier

# ============================================================================
# Exports: Classical MH Samplers
# ============================================================================
export SamplerResult, ProposalInfo
export LocalMHSampler, UniformMHSampler, ParallelTemperingSampler
export SparseRSSampler, sparse_rs_p_schedule
export VanillaGroverSampler, GASBBHTSampler, oracle_costs_per_step
export HBAASampler, run_hbaa_sampler!
export HBClassicalSampler, run_hb_classical!
export classical_hb_step!
export NoisyStructuredAASampler, oracle_cost_per_sample
export run_chain!, create_energy_function_from_classifier

# ============================================================================
# Exports: Metrics
# ============================================================================
export compute_attack_success_rate, compute_unique_solution_count
export compute_advantage_factor, compute_efficiency_ratio
export compute_first_hit_time
export compute_good_proposal_rate
export compute_hamming_distance_distribution, compute_energy_difference_distribution
export compute_post_hit_discovery_rate, compute_post_hit_diversity
export compute_burstiness_index
export compute_success_vs_budget_curve, compute_conditional_hit_statistics

# ============================================================================
# Exports: Classifiers
# ============================================================================
export create_bitcount_classifier
export create_breakpoint_classifier
export create_virtual_breakpoint_config

# ============================================================================
# Exports: Resonance Sampler
# ============================================================================
export ResonanceSampler, MultiQueryConfig
export evolve_and_sample, run_multi_query_experiment, run_quantum_mh_chain
export run_quantum_mh_chain_gpu

# ============================================================================
# Exports: Quench-BH (Frobenius / Layden 2023 Nature mode)
# ============================================================================
export QuenchBHSampler, run_quench_bh_chain!, run_quench_bh_chain_gpu

# ============================================================================
# Exports: Quench-T-BH (threshold + transverse-field direct mode)
# ============================================================================
export QuenchTBHSampler, run_quench_t_bh_chain!, run_quench_t_bh_chain_gpu

# ============================================================================
# Exports: Basin Hopping GAS (Bulger 2005 quantum basin hopping)
# ============================================================================
export GASBBHTBHSampler, run_basin_hopping_gas!
export hamming1_steepest_descent

# ============================================================================
# Exports: Experiment Config
# ============================================================================
export ExperimentConfig
export validate, generate_breakpoints, generate_energy_vector

# ============================================================================
# Exports: Utility
# ============================================================================
export PiecewiseConstantModel, evaluate, dimension, get_global_minimum
export create_detuning_landscape, create_uniform_spacing_landscape
export create_flat_landscape, create_multi_target_landscape
export quantize_energy_landscape, binarize_energy_landscape, define_solution_set
export to_dict

end # module qADV
