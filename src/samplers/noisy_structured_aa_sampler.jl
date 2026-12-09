"""
NoisyStructuredAASampler — HBAA under Pauli noise (MCWF unraveling).

Each "sample" runs MCWF single-trajectory: prepare |ψ⟩ = Hamming-ball
superposition, then alternately apply Q = (2|ψ⟩⟨ψ| − I) · S_χ and inject
single-qubit Pauli errors at rate `channel.p_eq` per qubit per
iteration. After k iterations measure.

qADV's `apply_noise!` implements the MCWF unraveling exactly — the
single trajectory is already a proper sample from the noisy density
matrix when averaged over many runs.

Used for NISQ noise-robustness experiments (not part of stage 1
benchmarks). Distinct from `HBAASampler`, which is the noise-free
production HBAA wrapper.

Oracle cost per sample = `max(1, k_star)` (k* phase-oracle calls in the
Q iterations; the post-measurement marked-check is folded into k* by
the noisy-AA cost convention here, since this sampler is used for
noise-physics study rather than oracle-honest budget comparison).
Noise injection itself does not consume oracle budget.
"""

using Random


# =============================================================================
# NoisyStructuredAASampler — HBAA under Pauli noise (MCWF)
# =============================================================================

"""
    NoisyStructuredAASampler

# Fields
- `n_qubits::Int`, `z0::Int`, `radius::Int`
- `solution_set::Vector{Int}` (0-indexed marked states globally)
- `psi0::Vector{ComplexF64}`: pre-prepared |ψ⟩ (Hamming ball uniform)
- `k_star::Int`: optimal number of Q iterations (computed from ideal case)
- `channel::PauliNoiseChannel`: noise channel (p_x, p_y, p_z per qubit per iter)
- `marked_indices::Vector{Int}` (0-indexed)
- `ball_size::Int`, `marked_in_ball::Int`
- `Ez_ref::Vector{Float64}`
- `rng::AbstractRNG`
"""
struct NoisyStructuredAASampler
    n_qubits::Int
    z0::Int
    radius::Int
    solution_set::Vector{Int}
    psi0::Vector{ComplexF64}
    k_star::Int
    channel::PauliNoiseChannel
    marked_indices::Vector{Int}
    ball_size::Int
    marked_in_ball::Int
    Ez_ref::Vector{Float64}
    rng::AbstractRNG
end

"""
    NoisyStructuredAASampler(n_qubits, Ez, z0, radius, channel; threshold=0.0, seed=42)

Construct a noisy HBAA sampler. `channel` is a PauliNoiseChannel.
Set `channel` to one with p_x = p_y = p_z = 0 for ideal reference (bit-exact).

Uses `:state_vector` mode internally; requires n ≤ 20 for practical memory.
"""
function NoisyStructuredAASampler(
    n_qubits::Integer,
    Ez::Vector{Float64},
    z0::Integer,
    radius::Integer,
    channel::PauliNoiseChannel;
    threshold::Float64 = 0.0,
    seed::Integer = 42,
)
    N = 1 << Int(n_qubits)
    length(Ez) == N || throw(DimensionMismatch(
        "Ez length $(length(Ez)) != 2^$n_qubits = $N"))
    0 <= Int(z0) < N || throw(ArgumentError("z0=$z0 out of range [0, $N)"))
    0 <= Int(radius) <= Int(n_qubits) || throw(ArgumentError(
        "radius in [0, $n_qubits], got $radius"))

    # Marked states globally
    marked = Int[i for i in 0:N-1 if Ez[i+1] <= threshold]

    # Prepare psi0 = Hamming ball uniform
    psi0 = zeros(ComplexF64, N)
    prepare_hamming_ball!(psi0, Int(z0), Int(radius), Int(n_qubits))

    # Count ball stats for diagnostics and compute k*
    marked_set = Set(marked)
    ball_size = 0
    marked_in_ball = 0
    z0_int = Int(z0)
    r = Int(radius)
    for i in 0:N-1
        if count_ones(xor(i, z0_int)) <= r
            ball_size += 1
            if i in marked_set
                marked_in_ball += 1
            end
        end
    end

    # Ideal-case k*: overlap a = M_d / |B_d|
    if marked_in_ball > 0 && ball_size > 0
        a = marked_in_ball / ball_size
        theta = asin(sqrt(a))
        k_star = max(0, round(Int, π / (4 * theta) - 0.5))
    else
        k_star = 0
    end

    NoisyStructuredAASampler(
        Int(n_qubits), Int(z0), Int(radius),
        marked, psi0, k_star, channel, marked,
        ball_size, marked_in_ball,
        Ez, MersenneTwister(Int(seed)),
    )
end

# Internal: apply one Q iteration = oracle S_χ + reflection about psi0
function _q_iterate!(state::Vector{ComplexF64},
                    marked_indices::Vector{Int},
                    psi0::Vector{ComplexF64})
    @inbounds for idx in marked_indices
        state[idx + 1] = -state[idx + 1]
    end
    a = zero(ComplexF64)
    @inbounds @simd for i in 1:length(state)
        a += conj(psi0[i]) * state[i]
    end
    two_a = 2 * a
    @inbounds @simd for i in 1:length(state)
        state[i] = two_a * psi0[i] - state[i]
    end
    return state
end

"""
    run_chain!(sampler::NoisyStructuredAASampler, initial_state, n_steps;
               solution_set=nothing) -> SamplerResult

Draw `n_steps` noisy Structured-AA samples. Each sample:
  1. state := copy(psi0)
  2. for k = 1..k_star: Q-iterate, then apply Pauli noise
  3. measure state → 1 sample

Oracle cost per sample = k_star (each Q has 1 oracle call). Noise is additional
and does not consume oracle budget.
"""
function run_chain!(
    sampler::NoisyStructuredAASampler,
    initial_state::Integer,
    n_steps::Integer;
    solution_set::Union{Set{Int}, Nothing} = nothing,
)::SamplerResult
    n = Int(n_steps)
    N = length(sampler.psi0)
    samples = Vector{Int}(undef, n)
    proposals = Vector{ProposalInfo}(undef, n)
    first_hit = nothing
    prev = Int(initial_state)
    prev_E = sampler.Ez_ref[prev + 1]
    state = similar(sampler.psi0)

    for step in 1:n
        # Fresh preparation per sample (AA is i.i.d.)
        copyto!(state, sampler.psi0)
        @inbounds for _ in 1:sampler.k_star
            _q_iterate!(state, sampler.marked_indices, sampler.psi0)
            apply_noise!(state, sampler.channel)
        end

        # Measure: standard computational-basis projective measurement
        z = qadv_sample(state, 1; rng=sampler.rng)[1]
        z_E = sampler.Ez_ref[z + 1]
        samples[step] = z
        proposals[step] = ProposalInfo(prev, z, prev_E, z_E)
        prev = z
        prev_E = z_E
        if solution_set !== nothing && first_hit === nothing && z in solution_set
            first_hit = step
        end
    end

    # Empirical hit rate (proxy for p_match under noise)
    accept_rate = if solution_set !== nothing
        count(z -> z in solution_set, samples) / n
    else
        0.0
    end
    return SamplerResult(samples, accept_rate, proposals, first_hit)
end

"""
    oracle_cost_per_sample(sampler::NoisyStructuredAASampler) -> Int

Same as `k_star`: each sample costs k_star phase-oracle calls (+ 1 measurement,
not counted as oracle).
"""
oracle_cost_per_sample(sampler::NoisyStructuredAASampler) = max(1, sampler.k_star)
