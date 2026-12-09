"""
Quantum resonance sampler using qADV.ExactTrotterEvolution.

This module provides the bridge between energy spectrum generation
and quantum time evolution sampling for QADV experiments.
"""

using Random: MersenneTwister, default_rng
using Statistics: mean, std


"""
    ResonanceSampler

Quantum resonance sampler using exact Trotter evolution.

This struct wraps ExactTrotterEvolution to perform quantum time evolution
on the energy landscape. It implements quantum tunneling through energy
barriers via resonance.

# Fields
- `te::ExactTrotterEvolution`: The qADV Trotter evolution backend
- `Ez::Vector{Float64}`: Energy spectrum vector
- `n_qubits::Int`: Number of qubits

# Example
```julia
n_qubits = 10
Ez = randn(2^n_qubits)
sampler = ResonanceSampler(n_qubits, Ez)

samples = evolve_and_sample(sampler, 2.0, 0.5, 1000; initial_state=0)
```
"""
struct ResonanceSampler
    te::ExactTrotterEvolution
    Ez::Vector{Float64}
    n_qubits::Int
end


"""
    ResonanceSampler(n_qubits, Ez; gamma=0.5, dt=0.01, num_threads=1)

Construct ResonanceSampler with energy spectrum.

# Arguments
- `n_qubits::Int`: Number of qubits (auto-inferred from Ez length if nothing)
- `Ez::Vector{Float64}`: Energy spectrum vector of length 2^n_qubits
- `gamma::Float64=0.5`: Default mixing parameter for evolution
- `dt::Float64=0.01`: Trotter single-step time
- `num_threads::Int=1`: OpenMP threads for C backend

# Example
```julia
# Explicit n_qubits
Ez = randn(2^12)
sampler = ResonanceSampler(12, Ez)

# Auto-infer n_qubits
sampler = ResonanceSampler(Ez)  # n_qubits = 12
```
"""
function ResonanceSampler(
    n_qubits::Integer,
    Ez::Vector{Float64};
    gamma::Float64 = 0.5,
    dt::Float64 = 0.01,
    num_threads::Int = 1
)
    N = 1 << n_qubits
    length(Ez) == N || throw(DimensionMismatch(
        "Ez length $(length(Ez)) != 2^$n_qubits = $N"
    ))

    te = ExactTrotterEvolution(n_qubits, Ez; gamma=gamma, dt=dt, num_threads=num_threads)

    return ResonanceSampler(te, Ez, n_qubits)
end

# Convenience constructor: auto-infer n_qubits from Ez length
function ResonanceSampler(
    Ez::Vector{Float64};
    gamma::Float64 = 0.5,
    dt::Float64 = 0.01,
    num_threads::Int = 1
)
    N = length(Ez)
    n_qubits = Int(log2(N))
    if 2^n_qubits != N
        error("Ez length ($N) must be a power of 2. Got closest: 2^$n_qubits=$(2^n_qubits)")
    end

    return ResonanceSampler(n_qubits, Ez; gamma=gamma, dt=dt, num_threads=num_threads)
end


"""
    evolve_and_sample(sampler, t, gamma, n_shots; initial_state=0, seed=nothing) -> Vector{Int}

Perform quantum time evolution and sample from the final state.

Physical Hamiltonian:
    H = Ez + gamma * sum_i sigma_x^(i)
    |ψ(t)⟩ = exp(-i H t) |initial_state⟩

Note: The `gamma` parameter here overrides the default gamma used during
ResonanceSampler construction by adjusting the number of Trotter steps.

# Arguments
- `sampler::ResonanceSampler`: Initialized sampler instance
- `t::Float64`: Total evolution time
- `gamma::Float64`: Transverse field strength (mixing parameter)
- `n_shots::Int`: Number of samples to draw
- `initial_state::Int=0`: Initial computational basis state (default 0)
- `seed::Union{Int, Nothing}=nothing`: Random seed for sampling

# Returns
- `Vector{Int}`: Sampled states (integers in range [0, 2^n_qubits - 1])
"""
function evolve_and_sample(
    sampler::ResonanceSampler,
    t::Real,
    gamma::Real,
    n_shots::Integer;
    initial_state::Integer = 0,
    seed::Union{Int, Nothing} = nothing
)::Vector{Int}
    N = sampler.te.N
    dt = sampler.te.dt

    # Compute number of Trotter steps from total time
    steps = max(1, round(Int, t / dt))

    # Create fresh Trotter evolution with specified gamma
    # (Re-creating is necessary because gamma affects phase vectors)
    te = ExactTrotterEvolution(
        sampler.n_qubits,
        sampler.Ez;
        gamma = Float64(gamma),
        dt = dt,
        num_threads = 1
    )

    # Initialize state vector at |initial_state⟩
    state = zeros(ComplexF64, N)
    state[initial_state + 1] = 1.0  # Julia is 1-indexed

    # Evolve
    evolve!(state, te; steps=steps)

    # Sample
    rng = seed === nothing ? default_rng() : MersenneTwister(seed)
    return sample(state, n_shots; rng=rng)
end


# Parameter spec: Float64 for fixed, Tuple{Float64,Float64} for per-step uniform random
const ParamSpec = Union{Float64, Tuple{Float64, Float64}}

# Draw a value from a ParamSpec
_draw(x::Float64, ::AbstractRNG) = x
_draw(x::Tuple{Float64, Float64}, rng::AbstractRNG) = x[1] + rand(rng) * (x[2] - x[1])


"""
    run_quantum_mh_chain(n_qubits, Ez, initial_state, n_steps; ...) -> SamplerResult

Quantum-proposed Metropolis-Hastings chain.

Each step: draw (γ, t) → build Trotter evolution → initialize |z⟩ →
evolve → measure → MH accept/reject.

The quantum proposal is symmetric for any fixed (γ, t) because H is real
symmetric, so P(z'|z; γ,t) = P(z|z'; γ,t). Varying (γ, t) per step does
not break detailed balance.

# Arguments
- `n_qubits::Integer`: Number of qubits
- `Ez::Vector{Float64}`: Energy per state, E(z) = Ez[z+1]
- `initial_state::Integer`: Starting state (0-indexed)
- `n_steps::Integer`: Number of MH steps
- `gamma`: Fixed `Float64` or range `(γ_min, γ_max)` sampled uniformly each step
- `t`: Fixed `Float64` or range `(t_min, t_max)` sampled uniformly each step
- `dt::Float64=0.01`: Trotter time step
- `beta::Float64=1.0`: Inverse temperature
- `solution_set`: Optional solution set for first-hit detection
- `rng`: Random number generator

# Examples
```julia
# Fixed parameters
run_quantum_mh_chain(8, Ez, 0, 10000; gamma=0.5, t=2.0)

# Per-step random parameters
run_quantum_mh_chain(8, Ez, 0, 10000; gamma=(0.3, 0.7), t=(1.0, 3.0))
```

# Returns
- `SamplerResult` with samples, accept_rate, proposals, first_hit_index
"""
function run_quantum_mh_chain(
    n_qubits::Integer,
    Ez::Vector{Float64},
    initial_state::Integer,
    n_steps::Integer;
    gamma::ParamSpec,
    t::ParamSpec,
    dt::Float64 = 0.01,
    beta::Float64 = 1.0,
    num_threads::Int = 1,
    solution_set::Union{Set{Int}, Nothing} = nothing,
    rng::AbstractRNG = default_rng()
)::SamplerResult
    N = 1 << n_qubits
    state_buf = zeros(ComplexF64, N)

    samples = Vector{Int}(undef, n_steps)
    proposals = ProposalInfo[]
    sizehint!(proposals, n_steps)

    current_z = Int(initial_state)
    current_E = Ez[current_z + 1]
    accept_count = 0
    first_hit_index = nothing

    # Incremental evolution: te depends only on gamma (not t).
    # - gamma fixed (Float64): build te once, reuse every step
    # - gamma random (Tuple): rebuild te only when gamma changes
    # - t only controls number of Trotter steps, never requires te rebuild
    gamma_fixed = gamma isa Float64
    if gamma_fixed
        te_cached = ExactTrotterEvolution(n_qubits, Ez; gamma=gamma, dt=dt, num_threads=num_threads)
    end

    t_fixed = t isa Float64
    if t_fixed
        steps_cached = max(1, round(Int, t / dt))
    end

    for step in 1:n_steps
        if gamma_fixed
            te = te_cached
        else
            γ_val = _draw(gamma, rng)
            te = ExactTrotterEvolution(n_qubits, Ez; gamma=γ_val, dt=dt, num_threads=num_threads)
        end

        if t_fixed
            trotter_steps = steps_cached
        else
            t_val = _draw(t, rng)
            trotter_steps = max(1, round(Int, t_val / dt))
        end

        # Quantum proposal: |current_z⟩ → evolve → measure
        fill!(state_buf, zero(ComplexF64))
        state_buf[current_z + 1] = one(ComplexF64)
        evolve!(state_buf, te; steps=trotter_steps)
        proposed_z = sample(state_buf, 1; rng=rng)[1]
        proposed_E = Ez[proposed_z + 1]

        push!(proposals, ProposalInfo(current_z, proposed_z, current_E, proposed_E))

        # MH accept/reject — symmetric for any fixed (γ, t) since H is real symmetric
        ΔE = proposed_E - current_E
        if ΔE <= 0.0 || rand(rng) < exp(-beta * ΔE)
            current_z = proposed_z
            current_E = proposed_E
            accept_count += 1
        end

        samples[step] = current_z

        if solution_set !== nothing && first_hit_index === nothing && current_z in solution_set
            first_hit_index = step
        end
    end

    accept_rate = accept_count / n_steps
    return SamplerResult(samples, accept_rate, proposals, first_hit_index)
end


"""
    MultiQueryConfig

Configuration for multi-round quantum sampling experiment.
"""
struct MultiQueryConfig
    n_queries::Int
    shots_per_query::Int
    t_range::Tuple{Float64, Float64}
    gamma_range::Tuple{Float64, Float64}
    random_seed::Union{Int, Nothing}
end


"""
    run_multi_query_experiment(sampler, config; verbose=true) -> Dict

Execute multi-round quantum sampling with random parameter selection.

This implements the QADV sampling strategy: instead of using a fixed (t, gamma),
we randomly sample parameters from specified ranges to avoid missing resonances
due to Rabi oscillation nodes.

# Arguments
- `sampler::ResonanceSampler`: Initialized sampler instance
- `config::MultiQueryConfig`: Configuration with n_queries, shots_per_query, etc.
- `verbose::Bool=true`: Print progress

# Returns
- Dict with keys:
  - `all_samples`: Vector of all sampled states
  - `aggregated_counts`: Dict mapping states to frequencies
  - `top_candidates`: Sorted vector of most frequent states
  - `params_used`: Vector of (t=..., gamma=...) NamedTuples
"""
function run_multi_query_experiment(
    sampler::ResonanceSampler,
    config::MultiQueryConfig;
    verbose::Bool = true
)::Dict{String, Any}
    # Initialize RNG
    rng = config.random_seed === nothing ? MersenneTwister() : MersenneTwister(config.random_seed)

    all_samples = Int[]
    params_used = NamedTuple{(:t, :gamma), Tuple{Float64, Float64}}[]
    sizehint!(all_samples, config.n_queries * config.shots_per_query)
    sizehint!(params_used, config.n_queries)

    if verbose
        println("\n🔄 Quantum Sampling Loop")
        println("   Total queries: $(config.n_queries)")
        println("   Shots per query: $(config.shots_per_query)")
        println("   Total samples: $(config.n_queries * config.shots_per_query)")
        println("   Parameter ranges:")
        println("     t ∈ [$(config.t_range[1]), $(config.t_range[2])]")
        println("     γ ∈ [$(config.gamma_range[1]), $(config.gamma_range[2])]")
    end

    for query_idx in 1:config.n_queries
        # Randomly sample evolution parameters
        t_param = config.t_range[1] + rand(rng) * (config.t_range[2] - config.t_range[1])
        gamma_param = config.gamma_range[1] + rand(rng) * (config.gamma_range[2] - config.gamma_range[1])

        push!(params_used, (t=t_param, gamma=gamma_param))

        # Progress update
        if verbose && (query_idx % 10 == 0 || query_idx == config.n_queries)
            println("   Query $query_idx/$(config.n_queries): t=$(round(t_param, digits=3)), γ=$(round(gamma_param, digits=3))")
        end

        # Generate sub-seed for this query
        query_seed = rand(rng, 0:typemax(Int32))

        # Execute quantum evolution and sampling
        samples = evolve_and_sample(
            sampler,
            t_param,
            gamma_param,
            config.shots_per_query;
            initial_state = 0,
            seed = query_seed
        )

        append!(all_samples, samples)
    end

    # Aggregate results
    aggregated_counts = Dict{Int, Int}()
    for s in all_samples
        aggregated_counts[s] = get(aggregated_counts, s, 0) + 1
    end

    # Get top candidates sorted by frequency
    sorted_pairs = sort(collect(aggregated_counts), by=x -> -x[2])
    top_candidates = [p[1] for p in sorted_pairs[1:min(100, length(sorted_pairs))]]

    if verbose
        t_values = [p.t for p in params_used]
        gamma_values = [p.gamma for p in params_used]

        println("\n📊 Parameter statistics:")
        println("   t: μ=$(round(mean(t_values), digits=3)), σ=$(round(std(t_values), digits=3)), range=[$(round(minimum(t_values), digits=3)), $(round(maximum(t_values), digits=3))]")
        println("   γ: μ=$(round(mean(gamma_values), digits=3)), σ=$(round(std(gamma_values), digits=3)), range=[$(round(minimum(gamma_values), digits=3)), $(round(maximum(gamma_values), digits=3))]")

        println("\n📈 Sampling statistics:")
        println("   Total samples collected: $(length(all_samples))")
        println("   Unique states sampled: $(length(aggregated_counts))")
        if !isempty(top_candidates)
            println("   Most frequent state: $(top_candidates[1]) (count: $(aggregated_counts[top_candidates[1]]))")
        end
    end

    return Dict{String, Any}(
        "all_samples" => all_samples,
        "aggregated_counts" => aggregated_counts,
        "top_candidates" => top_candidates,
        "params_used" => params_used
    )
end


# =============================================================================
# GPU entry point (extension-provided)
# =============================================================================

"""
    run_quantum_mh_chain_gpu(n_qubits, Ez, initial_state, n_steps;
                             gamma, t, dt=0.01, beta=1.0,
                             solution_set=nothing, rng=default_rng(),
                             precision=Float32)

GPU-accelerated variant of `run_quantum_mh_chain`. **The actual implementation
lives in the `qADVCUDAExt` package extension** (`ext/qADVCUDAExt.jl`) and is
only defined when `CUDA` is loaded:

    using CUDA
    using qADV

If called without `using CUDA` first, a helpful error is raised. Use the CPU
`run_quantum_mh_chain` when GPU isn't available.
"""
function run_quantum_mh_chain_gpu end
