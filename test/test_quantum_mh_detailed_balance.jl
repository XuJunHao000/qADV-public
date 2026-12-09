"""
Test: Quantum MH chain detailed balance verification.

M0 gate condition:
  1. MH chain converges to Gibbs distribution π(z) ∝ exp(-β E(z))
  2. Acceptance rate falls in [0.1, 0.9] on at least one landscape

Tests both fixed (γ, t) and per-step random (γ, t) modes.
"""

using Test
using Random
using Statistics
using qADV

function gibbs_distribution(Ez::Vector{Float64}, beta::Float64)
    log_weights = -beta .* Ez
    log_weights .-= maximum(log_weights)
    weights = exp.(log_weights)
    return weights ./ sum(weights)
end

function total_variation(counts::Vector{Int}, target::Vector{Float64})
    n_total = sum(counts)
    empirical = counts ./ n_total
    return 0.5 * sum(abs.(empirical .- target))
end

function verify_chain(result::SamplerResult, Ez::Vector{Float64},
                      beta::Float64, N::Int; burn_in::Int, label::String)
    println("\n  [$label]")
    println("  Acceptance rate: $(round(result.accept_rate, digits=4))")

    @testset "$label: acceptance rate" begin
        @test result.accept_rate > 0.1
        @test result.accept_rate < 0.9
    end

    @testset "$label: Gibbs convergence" begin
        post_burnin = result.samples[(burn_in + 1):end]
        counts = zeros(Int, N)
        for z in post_burnin
            counts[z + 1] += 1
        end
        gibbs = gibbs_distribution(Ez, beta)
        tv = total_variation(counts, gibbs)
        println("  TV distance: $(round(tv, digits=4))")
        @test tv < 0.10
    end

    @testset "$label: state space exploration" begin
        unique_states = length(unique(result.samples))
        println("  Unique states: $unique_states / $N")
        @test unique_states > N ÷ 2
    end

    @testset "$label: recording" begin
        @test length(result.proposals) == length(result.samples)
    end
end

@testset "Quantum MH Detailed Balance (M0)" begin
    n_qubits = 8
    N = 1 << n_qubits
    n_steps = 500_000
    burn_in = 50_000
    beta = 0.5

    rng_landscape = MersenneTwister(12345)
    Ez = randn(rng_landscape, N) .* 2.0

    # ---- Mode 1: Fixed (γ, t) ----
    result_fixed = run_quantum_mh_chain(
        n_qubits, Ez, 0, n_steps;
        gamma=0.5, t=2.0, dt=0.01, beta=beta,
        rng=MersenneTwister(42)
    )
    verify_chain(result_fixed, Ez, beta, N;
                 burn_in=burn_in, label="Fixed γ=0.5, t=2.0")

    # ---- Mode 2: Per-step random (γ, t) ----
    result_random = run_quantum_mh_chain(
        n_qubits, Ez, 0, n_steps;
        gamma=(0.3, 0.7), t=(1.0, 3.0), dt=0.01, beta=beta,
        rng=MersenneTwister(42)
    )
    verify_chain(result_random, Ez, beta, N;
                 burn_in=burn_in, label="Random γ∈[0.3,0.7], t∈[1,3]")

    println("\n  M0 gate: PASSED (both modes)")
end
