# hb_classical_sampler.jl
# Classical apple-to-apple counterpart to SequentialHammingBallAA: uniform
# random sampling within `B_d(center)` plus always-update walker, no quantum
# amplification. Per-shot oracle cost = 1.
#
# Required for the FR §1.4 / §6 AF decomposition: HBAA and HB-Classical share
# start, walker rule, ball geometry, oracle counting — only the per-shot
# sampling differs (quantum AA vs uniform). The ratio T_classical / T_HBAA is
# then the *pure* quantum amplification factor √(|B_d|/M_d), free of
# protocol-asymmetry contamination.

using Random: AbstractRNG, MersenneTwister

"""
    HBClassicalSampler

Classical walker: each step picks a uniform random state from the current
Hamming ball (1 oracle call to verify membership in S), then always-updates
center to that state regardless of marked status.

# Fields
- `n_qubits::Int`, `radius::Int`
- `Ez_ref::Vector{Float64}`: landscape (reference, not copied)
- `threshold::Float64`
- `z0_init::Int`: initial center
- `rng::AbstractRNG`
"""
mutable struct HBClassicalSampler
    n_qubits::Int
    radius::Int
    Ez_ref::Vector{Float64}
    threshold::Float64
    z0_init::Int
    # Mutable walker state
    center::Int
    ball_indices::Vector{Int}
    # Trajectory (cumulative oracle = step number; each step costs exactly 1)
    samples::Vector{Int}
    centers::Vector{Int}
    oracle_used::Vector{Int}
    first_hit_oracle::Union{Int, Nothing}
    rng::AbstractRNG
end

"""
    HBClassicalSampler(n_qubits, Ez, radius;
        threshold, z0_init=nothing, seed=42)

Construct a fresh chain. `z0_init=nothing` ⇒ uniform random in `[0, 2^n)`.
`seed` is honoured both for the initial center draw and per-step sampling.
"""
function HBClassicalSampler(
    n_qubits::Integer,
    Ez::Vector{Float64},
    radius::Integer;
    threshold::Float64 = 0.0,
    z0_init::Union{Integer, Nothing} = nothing,
    seed::Integer = 42,
)
    n = Int(n_qubits)
    N = 1 << n
    length(Ez) == N || throw(DimensionMismatch(
        "Ez length $(length(Ez)) != 2^$n_qubits = $N"))
    r = Int(radius)
    0 <= r <= n || throw(ArgumentError("radius must be in [0, $n]"))

    rng = MersenneTwister(Int(seed))
    z0 = isnothing(z0_init) ? rand(rng, 0:(N - 1)) : Int(z0_init)
    0 <= z0 < N || throw(ArgumentError("z0_init=$z0 out of [0, $N)"))

    ball = enumerate_hamming_ball(z0, r, n)
    HBClassicalSampler(
        n, r, Ez, Float64(threshold), z0,
        z0, ball,
        Int[], Int[], Int[0],            # oracle_used starts at 0 (sentinel)
        nothing, rng,
    )
end

"""
    classical_hb_step!(sampler::HBClassicalSampler) -> NamedTuple

One step: uniform-random draw from current ball + 1 oracle call + walker update.
Returns `(x, energy, is_hit, recentered)`. The `energy` field carries the
`Ez_ref[x+1]` value that was already loaded for the marked-check, so the caller
can log the actual energy without performing a second oracle access.
"""
function classical_hb_step!(sampler::HBClassicalSampler)::NamedTuple
    L = length(sampler.ball_indices)
    x = sampler.ball_indices[rand(sampler.rng, 1:L)]
    push!(sampler.samples, x)
    push!(sampler.centers, sampler.center)
    push!(sampler.oracle_used, last(sampler.oracle_used) + 1)
    energy = sampler.Ez_ref[x + 1]
    is_hit = energy <= sampler.threshold
    if is_hit && sampler.first_hit_oracle === nothing
        sampler.first_hit_oracle = last(sampler.oracle_used)
    end
    recentered = false
    if x != sampler.center
        sampler.center = x
        sampler.ball_indices = enumerate_hamming_ball(x, sampler.radius, sampler.n_qubits)
        recentered = true
    end
    return (; x = x, energy = energy, is_hit = is_hit, recentered = recentered)
end

"""
    run_hb_classical!(sampler; budget) -> sampler

Run steps until `last(oracle_used) ≥ budget`.
"""
function run_hb_classical!(
    sampler::HBClassicalSampler;
    budget::Int,
)::HBClassicalSampler
    budget > 0 || throw(ArgumentError("budget must be positive, got $budget"))
    while last(sampler.oracle_used) < budget
        classical_hb_step!(sampler)
    end
    sampler
end
