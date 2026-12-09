# hbaa_sampler.jl
# Thin qADV wrapper around qADV's SequentialHammingBallAA (FR §3.4).
# Provides a unified interface (`run_hbaa_sampler!`) for the NeurIPS
# production pipeline (FR §11), parallel to VanillaGroverSampler.

using Random: AbstractRNG, MersenneTwister

"""
    HBAASampler

Wraps a single HBAA chain. Drop-in for the production pipeline; trajectory
state lives inside `chain::SequentialHammingBallAA`.

# Fields
- `n_qubits::Int`, `radius::Int`, `Ez_ref::Vector{Float64}`, `threshold::Float64`
- `chain::SequentialHammingBallAA`: live trajectory state
- `seed::Int`
- `channel::Union{Nothing, PauliNoiseChannel}`: nothing = noiseless analytic
  closed-form Grover; PauliNoiseChannel = state-vector MCWF noisy AA
  (per-Q-iter + 1 prep noise injection per retry)
"""
mutable struct HBAASampler
    n_qubits::Int
    radius::Int
    Ez_ref::Vector{Float64}
    threshold::Float64
    chain::SequentialHammingBallAA
    seed::Int
    channel::Union{Nothing, PauliNoiseChannel}
end

"""
    HBAASampler(n_qubits, Ez, radius;
        threshold=0.0, z0_init=nothing, seed=42, channel=nothing)

Construct a fresh chain. `z0_init=nothing` ⇒ uniform random initial center.
Pass `channel::PauliNoiseChannel` to switch the inner Grover from analytic
closed-form to state-vector MCWF (NISQ benchmark mode).
"""
function HBAASampler(
    n_qubits::Integer,
    Ez::Vector{Float64},
    radius::Integer;
    threshold::Float64 = 0.0,
    z0_init::Union{Integer, Nothing} = nothing,
    seed::Integer = 42,
    channel::Union{Nothing, PauliNoiseChannel} = nothing,
)
    if channel !== nothing
        channel.n_qubits == Int(n_qubits) || throw(DimensionMismatch(
            "channel.n_qubits $(channel.n_qubits) != n_qubits $n_qubits"))
    end
    rng = MersenneTwister(Int(seed))
    chain = SequentialHammingBallAA(
        Int(n_qubits), Ez, threshold, Int(radius);
        z0_init = isnothing(z0_init) ? nothing : Int(z0_init),
        rng = rng,
    )
    HBAASampler(
        Int(n_qubits), Int(radius), Ez, threshold,
        chain, Int(seed), channel,
    )
end

"""
    run_hbaa_sampler!(sampler; budget) -> sampler

Run the wrapped chain until cumulative oracle ≥ `budget`. When the sampler's
channel is set, the inner Grover step uses state-vector MCWF noise.
"""
function run_hbaa_sampler!(
    sampler::HBAASampler;
    budget::Int,
)::HBAASampler
    run_sequential_hbaa!(sampler.chain; budget = budget,
                          channel = sampler.channel)
    sampler
end
