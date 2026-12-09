"""
Classical Metropolis-Hastings samplers for baseline comparison.

Provides three MH variants for fair comparison with quantum sampling:
1. LocalMHSampler: flip 1 bit proposal (d_H = 1)
2. UniformMHSampler: uniform proposal over {0,1}^n
3. ParallelTemperingSampler: multi-temperature chains with periodic swaps

All samplers use the same energy function E(z) and return standardized SamplerResult.
"""

using Random


"""
    ProposalInfo

Record of a single MH proposal for H1 mechanistic diagnostics.
"""
struct ProposalInfo
    current_state::Int
    proposed_state::Int
    current_energy::Float64
    proposed_energy::Float64
end


"""
    SamplerResult

Standardized sampler output for all sampling methods.
Enables unified analysis across quantum and classical samplers.
"""
struct SamplerResult
    samples::Vector{Int}
    "List of sampled states (integers representing bit strings)"

    accept_rate::Float64
    "Acceptance rate of MH proposals"

    proposals::Vector{ProposalInfo}
    "List of proposals for H1 mechanistic diagnostics"

    first_hit_index::Union{Int, Nothing}
    "Index of first sample in solution set, or nothing if not found"
end


"""
    LocalMHSampler

Local Metropolis-Hastings sampler with single-bit flip proposals.

Proposal kernel: z' = z ⊻ eᵢ, where eᵢ is a random unit vector.
Hamming distance = 1, the most standard MCMC baseline.

Accept probability: min(1, exp(-(E(z') - E(z)) / T))
"""
mutable struct LocalMHSampler
    n_qubits::Int
    energy_func::Function
    temperature::Float64
    rng::AbstractRNG
end

function LocalMHSampler(
    n_qubits::Integer,
    energy_func::Function;
    temperature::Real = 1.0,
    seed::Integer = 42
)
    LocalMHSampler(n_qubits, energy_func, Float64(temperature), MersenneTwister(seed))
end


"""
    propose(sampler::LocalMHSampler, current_state) -> proposed_state

Propose new state by flipping one random bit.
"""
function propose(sampler::LocalMHSampler, current_state::Integer)::Int
    bit_to_flip = rand(sampler.rng, 0:(sampler.n_qubits - 1))
    return current_state ⊻ (1 << bit_to_flip)
end


"""
    accept(sampler::LocalMHSampler, delta_e) -> Bool

MH acceptance decision based on energy difference.
"""
function accept(sampler::LocalMHSampler, delta_e::Real)::Bool
    if delta_e <= 0
        return true
    end
    accept_prob = min(1.0, exp(-delta_e / sampler.temperature))
    return rand(sampler.rng) < accept_prob
end


"""
    run_chain!(sampler::LocalMHSampler, initial_state, n_steps; solution_set=nothing) -> SamplerResult

Run MH chain for n_steps.

# Arguments
- `sampler`: LocalMHSampler instance
- `initial_state`: Starting state
- `n_steps`: Number of MH steps
- `solution_set`: Optional solution set for first-hit detection

# Returns
- SamplerResult with samples, proposals, and statistics
"""
function run_chain!(
    sampler::LocalMHSampler,
    initial_state::Integer,
    n_steps::Integer;
    solution_set::Union{Set{Int}, Nothing} = nothing
)::SamplerResult
    samples = Int[]
    proposals = ProposalInfo[]
    current_state = initial_state
    current_energy = sampler.energy_func(current_state)
    accept_count = 0
    first_hit_index = nothing

    sizehint!(samples, n_steps)
    sizehint!(proposals, n_steps)

    for step in 1:n_steps
        # Propose
        proposed_state = propose(sampler, current_state)
        proposed_energy = sampler.energy_func(proposed_state)

        # Record proposal for H1 diagnostics
        push!(proposals, ProposalInfo(current_state, proposed_state, current_energy, proposed_energy))

        # Accept/reject
        delta_e = proposed_energy - current_energy
        if accept(sampler, delta_e)
            current_state = proposed_state
            current_energy = proposed_energy
            accept_count += 1
        end

        push!(samples, current_state)

        # Check first hit
        if solution_set !== nothing && first_hit_index === nothing && current_state in solution_set
            first_hit_index = step
        end
    end

    accept_rate = n_steps > 0 ? accept_count / n_steps : 0.0

    return SamplerResult(samples, accept_rate, proposals, first_hit_index)
end


"""
    UniformMHSampler

Uniform Metropolis-Hastings sampler with global uniform proposals.

Proposal kernel: z' ~ Uniform({0,1}^n)
Can jump to any distance, but "blindly" (ignores structure).
"""
mutable struct UniformMHSampler
    n_qubits::Int
    energy_func::Function
    temperature::Float64
    total_states::Int
    rng::AbstractRNG
end

function UniformMHSampler(
    n_qubits::Integer,
    energy_func::Function;
    temperature::Real = 1.0,
    seed::Integer = 42
)
    UniformMHSampler(
        n_qubits,
        energy_func,
        Float64(temperature),
        1 << n_qubits,
        MersenneTwister(seed)
    )
end


"""
    propose(sampler::UniformMHSampler) -> proposed_state

Propose uniformly random state.
"""
function propose(sampler::UniformMHSampler)::Int
    return rand(sampler.rng, 0:(sampler.total_states - 1))
end


"""
    accept(sampler::UniformMHSampler, delta_e) -> Bool

MH acceptance decision.
"""
function accept(sampler::UniformMHSampler, delta_e::Real)::Bool
    if delta_e <= 0
        return true
    end
    accept_prob = min(1.0, exp(-delta_e / sampler.temperature))
    return rand(sampler.rng) < accept_prob
end


"""
    run_chain!(sampler::UniformMHSampler, initial_state, n_steps; solution_set=nothing) -> SamplerResult

Run MH chain for n_steps.
"""
function run_chain!(
    sampler::UniformMHSampler,
    initial_state::Integer,
    n_steps::Integer;
    solution_set::Union{Set{Int}, Nothing} = nothing
)::SamplerResult
    samples = Int[]
    proposals = ProposalInfo[]
    current_state = initial_state
    current_energy = sampler.energy_func(current_state)
    accept_count = 0
    first_hit_index = nothing

    sizehint!(samples, n_steps)
    sizehint!(proposals, n_steps)

    for step in 1:n_steps
        # Propose
        proposed_state = propose(sampler)
        proposed_energy = sampler.energy_func(proposed_state)

        # Record proposal for H1 diagnostics
        push!(proposals, ProposalInfo(current_state, proposed_state, current_energy, proposed_energy))

        # Accept/reject
        delta_e = proposed_energy - current_energy
        if accept(sampler, delta_e)
            current_state = proposed_state
            current_energy = proposed_energy
            accept_count += 1
        end

        push!(samples, current_state)

        # Check first hit
        if solution_set !== nothing && first_hit_index === nothing && current_state in solution_set
            first_hit_index = step
        end
    end

    accept_rate = n_steps > 0 ? accept_count / n_steps : 0.0

    return SamplerResult(samples, accept_rate, proposals, first_hit_index)
end


"""
    ParallelTemperingSampler

Parallel Tempering (Replica Exchange) sampler.

Runs L chains at different temperatures T₁ < T₂ < ... < T_L.
Periodically attempts to swap states between adjacent temperature chains.

This is the strongest classical baseline for escaping local minima.
"""
mutable struct ParallelTemperingSampler
    n_qubits::Int
    energy_func::Function
    temperatures::Vector{Float64}
    n_replicas::Int
    swap_interval::Int
    rng::AbstractRNG
    samplers::Vector{LocalMHSampler}
end

function ParallelTemperingSampler(
    n_qubits::Integer,
    energy_func::Function,
    temperatures::Vector{<:Real};
    swap_interval::Integer = 10,
    seed::Integer = 42
)
    sorted_temps = sort(Float64.(temperatures))
    n_replicas = length(sorted_temps)

    # Create local MH sampler for each temperature
    samplers = [
        LocalMHSampler(n_qubits, energy_func; temperature=T, seed=seed + i - 1)
        for (i, T) in enumerate(sorted_temps)
    ]

    ParallelTemperingSampler(
        n_qubits,
        energy_func,
        sorted_temps,
        n_replicas,
        swap_interval,
        MersenneTwister(seed),
        samplers
    )
end


"""
    try_swap!(sampler::ParallelTemperingSampler, states, energies) -> swap_count

Attempt to swap states between adjacent temperature chains.
Returns number of successful swaps.
"""
function try_swap!(
    sampler::ParallelTemperingSampler,
    states::Vector{Int},
    energies::Vector{Float64}
)::Int
    swap_count = 0

    for i in 1:(sampler.n_replicas - 1)
        # Swap between chain i (lower T) and chain i+1 (higher T)
        T_low = sampler.temperatures[i]
        T_high = sampler.temperatures[i + 1]
        E_low = energies[i]
        E_high = energies[i + 1]

        # Metropolis criterion for replica exchange
        delta = (1 / T_low - 1 / T_high) * (E_high - E_low)
        if delta <= 0 || rand(sampler.rng) < min(1.0, exp(-delta))
            # Swap states
            states[i], states[i + 1] = states[i + 1], states[i]
            energies[i], energies[i + 1] = energies[i + 1], energies[i]
            swap_count += 1
        end
    end

    return swap_count
end


"""
    run_chain!(sampler::ParallelTemperingSampler, initial_state, n_steps; solution_set=nothing) -> SamplerResult

Run parallel tempering for n_steps.

Returns samples from the lowest temperature chain (most relevant for search).
"""
function run_chain!(
    sampler::ParallelTemperingSampler,
    initial_state::Integer,
    n_steps::Integer;
    solution_set::Union{Set{Int}, Nothing} = nothing
)::SamplerResult
    # Initialize all replicas at same state
    states = fill(initial_state, sampler.n_replicas)
    energies = fill(sampler.energy_func(initial_state), sampler.n_replicas)

    samples = Int[]  # From lowest T chain
    proposals = ProposalInfo[]
    accept_counts = zeros(Int, sampler.n_replicas)
    first_hit_index = nothing

    sizehint!(samples, n_steps)
    sizehint!(proposals, n_steps)

    for step in 1:n_steps
        # Each replica does one MH step
        for i in 1:sampler.n_replicas
            local_sampler = sampler.samplers[i]
            proposed = propose(local_sampler, states[i])
            proposed_energy = sampler.energy_func(proposed)

            # Record proposal from lowest T chain for H1 diagnostics
            if i == 1
                push!(proposals, ProposalInfo(states[i], proposed, energies[i], proposed_energy))
            end

            delta_e = proposed_energy - energies[i]
            if accept(local_sampler, delta_e)
                states[i] = proposed
                energies[i] = proposed_energy
                accept_counts[i] += 1
            end
        end

        # Record sample from lowest T chain
        push!(samples, states[1])

        # Check first hit from lowest T chain
        if solution_set !== nothing && first_hit_index === nothing && states[1] in solution_set
            first_hit_index = step
        end

        # Periodic swap attempts
        if step % sampler.swap_interval == 0
            try_swap!(sampler, states, energies)
        end
    end

    accept_rate = n_steps > 0 ? accept_counts[1] / n_steps : 0.0

    return SamplerResult(samples, accept_rate, proposals, first_hit_index)
end


"""
    create_energy_function_from_classifier(classifier_func; barrier_energy=10.0) -> energy_func

Create energy function from binary classifier.

Energy design:
- class 0 (non-solution) -> high energy (barrier)
- class 1 (solution) -> low energy (0)

# Arguments
- `classifier_func`: Binary classifier f: Integer -> {0, 1}
- `barrier_energy`: Energy for non-solutions

# Returns
- Energy function E: Integer -> Float64
"""
function create_energy_function_from_classifier(
    classifier_func::Function;
    barrier_energy::Real = 10.0
)::Function
    energy_vector = [Float64(barrier_energy), 0.0]  # [E_fail, E_success] at indices [1, 2]

    function energy_func(state::Integer)::Float64
        class_label = classifier_func(state)
        return energy_vector[class_label + 1]  # Julia is 1-indexed
    end

    return energy_func
end
