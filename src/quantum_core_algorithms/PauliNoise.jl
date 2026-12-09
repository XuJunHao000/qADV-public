# PauliNoise.jl
# Anisotropic single-qubit Pauli error channel under Monte Carlo Wave Function
# (MCWF) unraveling. Drop-in noise injector between discrete evolution steps
# (Trotter, Grover iteration, ...).
#
# Physical basis
#   Gottesman 1997 / Wallman-Emerson 2016: any Markovian local gate error is
#   equivalent under Pauli twirling to a Pauli channel. A 3-rate anisotropic
#   (p_X, p_Y, p_Z) therefore covers the worst-case for depolarizing,
#   dephasing, coherent-over-rotation, and (approximately) amplitude damping.
#
# References
#   Mølmer, Castin, Dalibard, JOSA B 10, 524 (1993) — MCWF method
#   Pablo-Norman, Ruiz-Altaba, PRA 61, 012301 (1999) — Grover-under-noise
#   Albash, Somma, npj QI 4, 39 (2018) — quantum MH robustness
#   Layden et al., Nature 619, 282 (2023) — NISQ quantum MH experiment
#
# API entry points
#   PauliNoiseChannel(n_qubits, p_x, p_y, p_z; seed)
#   pauli_noise_symmetric(n_qubits, p_total; seed)
#   pauli_noise_pure_dephasing(n_qubits, p_z; seed)
#   pauli_noise_biased(n_qubits, p_total, ratio_xyz; seed)
#   apply_noise!(state, channel)
#   noisy_evolve!(state, te, channel; trotter_steps)
#   noisy_grover_search(ge, channel; iterations)
#   noisy_step_gas!(gas, channel)
#   p_match_with_noise(g::GroverAnalytic, k, channel)

using Random: AbstractRNG, MersenneTwister, default_rng, rand

#==============================================================================#
# PauliNoiseChannel
#==============================================================================#

"""
    PauliNoiseChannel(n_qubits, p_x, p_y, p_z; seed=nothing)

Anisotropic single-qubit Pauli error channel. Between evolution steps, each
qubit independently draws one of `{I, X, Y, Z}` with probabilities
`(1-p_x-p_y-p_z, p_x, p_y, p_z)` and that Pauli is applied to the state vector
(MCWF single-trajectory semantics).

# Fields
- `n_qubits::Int`
- `p_x::Float64`, `p_y::Float64`, `p_z::Float64` — per-qubit per-step error rates
- `p_eq::Float64` — cached `p_x + p_y + p_z` (total error rate; 0 < p_eq ≤ 3/4)
- `rng::AbstractRNG` — MersenneTwister(seed) if seed given, else `default_rng()`

# Physical interpretation
`p_eq` is the "total per-qubit per-step error rate" used in decoherence
budgets. Symmetric depolarizing: `p_x = p_y = p_z = p_eq/3`. Pure dephasing:
`(0, 0, p_z)`. Ratio `(1, 1, 2)` is IBM Heron-like (Z bias ~2× from T₂* < 2T₁).

# Constraints
- each `p_α ≥ 0`
- `p_eq ≤ 0.75` (physical positivity; at `p_eq = 0.75` channel is fully mixing).
  Values above 0.5 are flagged with a `@warn`.

# Example
```julia
# Symmetric depolarizing, total p_eq = 1e-3
ch = PauliNoiseChannel(20, 1e-3/3, 1e-3/3, 1e-3/3; seed=42)
apply_noise!(state, ch)

# Pure dephasing
ch = PauliNoiseChannel(20, 0.0, 0.0, 1e-3; seed=42)
```
"""
struct PauliNoiseChannel
    n_qubits::Int
    p_x::Float64
    p_y::Float64
    p_z::Float64
    p_eq::Float64
    rng::AbstractRNG
end

function PauliNoiseChannel(
    n_qubits::Integer,
    p_x::Real,
    p_y::Real,
    p_z::Real;
    seed::Union{Integer, Nothing} = nothing,
)
    n_qubits >= 1 || throw(ArgumentError("n_qubits must be >= 1, got $n_qubits"))
    px, py, pz = Float64(p_x), Float64(p_y), Float64(p_z)
    (px >= 0 && py >= 0 && pz >= 0) || throw(ArgumentError(
        "each Pauli rate must be ≥ 0; got ($px, $py, $pz)"))
    p_eq = px + py + pz
    # Hard bound: p_eq ≤ 1.0 (CPTP requirement; at exactly 1.0 the identity branch
    # vanishes — every step is a Pauli gate). Test §3.1 1b uses p_x=1 as a sanity.
    p_eq <= 1.0 + 1e-12 || throw(ArgumentError(
        "p_eq = p_x + p_y + p_z must be ≤ 1.0 (CPTP limit); got $p_eq"))
    if p_eq >= 0.75
        @warn ("PauliNoiseChannel with p_eq = $p_eq ≥ 0.75 — fully-mixed fixed " *
               "point reached; result will be close to maximally mixed state.") maxlog=3
    elseif p_eq >= 0.5
        @warn "PauliNoiseChannel with p_eq = $p_eq ≥ 0.5 — state is rapidly randomized" maxlog=3
    end
    rng = seed === nothing ? default_rng() : MersenneTwister(Int(seed))
    PauliNoiseChannel(Int(n_qubits), px, py, pz, p_eq, rng)
end

"""
    pauli_noise_symmetric(n_qubits, p_total; seed=nothing) -> PauliNoiseChannel

Symmetric depolarizing: `p_x = p_y = p_z = p_total / 3`.
"""
pauli_noise_symmetric(n_qubits::Integer, p_total::Real; seed=nothing) =
    PauliNoiseChannel(n_qubits, p_total/3, p_total/3, p_total/3; seed=seed)

"""
    pauli_noise_pure_dephasing(n_qubits, p_z; seed=nothing) -> PauliNoiseChannel

Pure Z channel: `p_x = p_y = 0`, `p_z = p_z`.
"""
pauli_noise_pure_dephasing(n_qubits::Integer, p_z::Real; seed=nothing) =
    PauliNoiseChannel(n_qubits, 0.0, 0.0, p_z; seed=seed)

"""
    pauli_noise_biased(n_qubits, p_total, ratio_xyz; seed=nothing) -> PauliNoiseChannel

Arbitrary X/Y/Z ratio:
    (p_x, p_y, p_z) = ratio_xyz ./ sum(ratio_xyz) * p_total

# Example
```julia
# IBM Heron-like (Z-biased 2×)
pauli_noise_biased(20, 1e-3, (1, 1, 2))
```
"""
function pauli_noise_biased(
    n_qubits::Integer,
    p_total::Real,
    ratio_xyz::NTuple{3, <:Real};
    seed = nothing,
)
    s = sum(ratio_xyz)
    s > 0 || throw(ArgumentError("ratio_xyz must sum to a positive number"))
    p = Float64(p_total)
    rx = ratio_xyz[1] / s * p
    ry = ratio_xyz[2] / s * p
    rz = ratio_xyz[3] / s * p
    PauliNoiseChannel(n_qubits, rx, ry, rz; seed=seed)
end

#==============================================================================#
# CPU apply_noise! — core MCWF single-trajectory step
#==============================================================================#

"""
    apply_noise!(state, channel::PauliNoiseChannel) -> state

Apply one realization of the anisotropic Pauli channel to `state`, in-place.

For each qubit `i`, sample `e_i ∈ {I, X, Y, Z}` with probabilities
`(1-p_eq, p_x, p_y, p_z)` (where `p_eq = p_x + p_y + p_z`); apply
`σ_{e_i}^{(i)}` to the state vector.

# Red-line zero-cost fallback (FEATURE §5.10)
If `channel.p_eq == 0.0` the function returns immediately — no rng call, no
allocation, no work. This is load-bearing for upstream benchmarks.

# Operator actions
- `X_i`: swap amplitudes `state[j] <-> state[j ⊕ (1<<(i-1))]` (pairwise).
- `Z_i`: multiply `state[j] *= -1` where bit `i-1` of `j-1` is 1.
- `Y_i ≡ iXZ_i`: apply Z then X. Global phase `i` is dropped (MCWF single
  trajectory is only defined up to global phase — FEATURE §5.9).

# Complexity
O(N) per erring qubit. Expected erring qubits per call: `n · p_eq`.
"""
function apply_noise!(state::AbstractVector{T}, channel::PauliNoiseChannel) where {T <: Complex}
    # Red line: zero-cost fallback at p_eq == 0
    channel.p_eq == 0.0 && return state

    n = channel.n_qubits
    N = length(state)
    N == 1 << n || throw(DimensionMismatch(
        "state length $N != 2^$n = $(1 << n)"))

    p_x, p_y, p_z = channel.p_x, channel.p_y, channel.p_z
    rng = channel.rng

    @inbounds for i in 0:n-1
        u = rand(rng)
        # Decision tree: I, X, Y, Z
        if u < p_x
            _apply_x!(state, i, N)
        elseif u < p_x + p_y
            _apply_y!(state, i, N)
        elseif u < p_x + p_y + p_z
            _apply_z!(state, i, N)
        end
        # else: identity (no-op)
    end
    state
end

"""Swap amplitudes across bit-i in-place (X_i on qubit i)."""
@inline function _apply_x!(state::AbstractVector{<:Complex}, i::Int, N::Int)
    bit = 1 << i
    # Enumerate all pairs (j, j ⊕ bit) with j < j ⊕ bit
    # Iterate over blocks of size 2*bit; within each, swap the lower and upper half
    block = 2 * bit
    @inbounds for base in 0:block:N-1
        @simd for off in 0:bit-1
            a = base + off + 1          # 1-indexed low partner
            b = a + bit                 # 1-indexed high partner (bit flipped)
            state[a], state[b] = state[b], state[a]
        end
    end
    nothing
end

"""Multiply amplitudes where bit-i is 1 (Z_i on qubit i)."""
@inline function _apply_z!(state::AbstractVector{T}, i::Int, N::Int) where {T <: Complex}
    bit = 1 << i
    block = 2 * bit
    @inbounds for base in 0:block:N-1
        @simd for off in bit:block-1
            state[base + off + 1] = -state[base + off + 1]
        end
    end
    nothing
end

"""
Apply Y_i = iX_iZ_i to state.  Global phase i is dropped (FEATURE §5.9).

Order: Y_i |0⟩ = +i |1⟩ (sign on high), Y_i |1⟩ = -i |0⟩ (sign on low).
Dropping the ±i global phase, the operation is:
    a_low'  = -a_high
    a_high' = +a_low
This is X followed by Z applied to the low partner — but easier to write it
as one paired rewrite.
"""
@inline function _apply_y!(state::AbstractVector{T}, i::Int, N::Int) where {T <: Complex}
    bit = 1 << i
    block = 2 * bit
    @inbounds for base in 0:block:N-1
        @simd for off in 0:bit-1
            a = base + off + 1
            b = a + bit
            # Y|0⟩ = i|1⟩, Y|1⟩ = -i|0⟩. Dropping the ±i global phase per §5.9,
            # effective action is:  (s_a, s_b) → (-s_b, s_a).
            s_a = state[a]
            s_b = state[b]
            state[a] = -s_b
            state[b] = s_a
        end
    end
    nothing
end

#==============================================================================#
# noisy_evolve! — Trotter + noise interleaved
#==============================================================================#

"""
    noisy_evolve!(state, te::ExactTrotterEvolution, channel::PauliNoiseChannel;
                  trotter_steps=100) -> state

Interleave one Trotter step with one Pauli channel realization:
```
for s in 1:trotter_steps
    evolve!(state, te; steps=1)     # ideal Trotter step
    apply_noise!(state, channel)    # MCWF noise
end
```
If `channel.p_eq == 0.0`, delegates to `evolve!(state, te; steps=trotter_steps)`
for a single ccall (keeps the ideal path bit-exact AND fast per §5.10).
"""
function noisy_evolve!(
    state::AbstractVector{T},
    te::ExactTrotterEvolution,
    channel::PauliNoiseChannel;
    trotter_steps::Int = 100,
) where {T <: Complex}
    trotter_steps >= 0 || throw(ArgumentError(
        "trotter_steps must be ≥ 0, got $trotter_steps"))
    trotter_steps == 0 && return state

    # Zero-cost ideal fallback — one ccall, bit-exact.
    if channel.p_eq == 0.0
        return evolve!(state, te; steps=trotter_steps)
    end

    @inbounds for _ in 1:trotter_steps
        evolve!(state, te; steps=1)
        apply_noise!(state, channel)
    end
    state
end

"""
    noisy_evolve!(state, te::ThresholdTrotterEvolution, ch; trotter_steps) -> state

Delegates to `ExactTrotterEvolution` backend.
"""
function noisy_evolve!(
    state::AbstractVector{T},
    te::ThresholdTrotterEvolution,
    channel::PauliNoiseChannel;
    trotter_steps::Int = 100,
) where {T <: Complex}
    noisy_evolve!(state, te.inner, channel; trotter_steps=trotter_steps)
end

#==============================================================================#
# noisy_grover_search — iteration-by-iteration noise injection
#==============================================================================#

"""
    noisy_grover_search(ge::GroverEvolution, channel::PauliNoiseChannel;
                        iterations::Int, noisy_prep::Bool=true) -> Vector{ComplexF64}

Initialize to uniform superposition `|s⟩`, run `iterations` Grover iterations
with one Pauli channel realization after each iteration.

# State-preparation noise
If `noisy_prep == true` (default), one `apply_noise!` call is injected
immediately after preparation of `|s⟩` to model the cumulative Pauli-twirled
error of the Hadamard-layer prep circuit. This matches the per-iteration
noise budget convention: prep is treated as ≈ 1 Q-iter worth of error. Set
`noisy_prep=false` to study iteration-only noise (for ablation).

At `channel.p_eq == 0` this is bit-exact equivalent to `grover_search(ge;
iterations)` (single C call, no noise overhead).
"""
function noisy_grover_search(
    ge::GroverEvolution,
    channel::PauliNoiseChannel;
    iterations::Int,
    noisy_prep::Bool = true,
)::Vector{ComplexF64}
    iterations >= 0 || throw(ArgumentError("iterations must be ≥ 0"))
    # Fast path: ideal
    if channel.p_eq == 0.0
        return grover_search(ge; iterations=iterations)
    end
    # Noisy path: step by step
    state = grover_search(ge; iterations=0)  # initialize to |s⟩
    if noisy_prep
        apply_noise!(state, channel)         # prep noise: 1 Q-iter equivalent
    end
    @inbounds for _ in 1:iterations
        grover_iterate!(state, ge; iterations=1)
        apply_noise!(state, channel)
    end
    state
end

#==============================================================================#
# noisy_step_gas! — thin wrapper that injects channel into GAS inner Grover
#==============================================================================#

"""
    noisy_step_gas!(gas::GroverAdaptiveSearch, channel::PauliNoiseChannel) -> NamedTuple

Execute one GAS BBHT round with a noisy Grover sample: the inner Grover
`k_used` iterations are run with `apply_noise!` between iterations (so the
BBHT schedule sees the noisy success probability, not the ideal one).

At `channel.p_eq == 0.0` this is bit-exact to `step_gas!(gas)` (the ideal
Grover is re-used unmodified in that case). For non-zero `p_eq`, this
function builds its own state-vector `GroverEvolution` internally, so it
works regardless of how the underlying GAS struct is configured (the GAS
struct itself only owns the analytic sampling backend).
"""
function noisy_step_gas!(gas::GroverAdaptiveSearch, channel::PauliNoiseChannel)
    if channel.p_eq == 0.0
        return step_gas!(gas)
    end

    m = gas.schedule.m_current
    j = rand(gas.rng, 0:m-1)

    marked_indices = findall(e -> e < gas.current_threshold, gas.Ez) .- 1
    if isempty(marked_indices)
        round_idx = length(gas.trajectory) + 1
        entry = (round=round_idx, threshold=gas.current_threshold,
                 k_used=0, z_out=gas.best_z, improved=false,
                 cumulative_queries=gas.cumulative_queries)
        push!(gas.trajectory, entry)
        return (improved=false, z_out=gas.best_z, exhausted=true)
    end

    # Noisy Grover sample
    ge = GroverEvolution(gas.n_qubits, gas.Ez; E0=gas.current_threshold)
    state = noisy_grover_search(ge, channel; iterations=j)
    z_candidate = sample(state, 1; rng=gas.rng)[1]

    # Same measurement-aware accounting as step_gas!: j Grover iterations +
    # 1 marked-check (per DESIGN §6.5).
    gas.cumulative_queries += j + 1

    candidate_energy = gas.Ez[z_candidate + 1]
    improved = candidate_energy < gas.current_threshold
    if improved
        # Apply optional threshold floor (attack-enumeration mode), same as step_gas!.
        new_threshold = candidate_energy
        if gas.threshold_floor !== nothing && new_threshold < gas.threshold_floor
            new_threshold = gas.threshold_floor
        end
        gas.current_threshold = new_threshold
        gas.best_z = z_candidate
        gas.best_energy = candidate_energy
        reset!(gas.schedule)
    else
        next_m!(gas.schedule)
    end

    round_idx = length(gas.trajectory) + 1
    entry = (round=round_idx, threshold=gas.current_threshold,
             k_used=j, z_out=z_candidate, improved=improved,
             cumulative_queries=gas.cumulative_queries)
    push!(gas.trajectory, entry)

    (improved=improved, z_out=z_candidate, exhausted=false)
end

#==============================================================================#
# noisy_step_gas_bh! — GAS basin-hopping (Bulger 2005) under Pauli noise
#==============================================================================#

"""
    noisy_step_gas_bh!(gas_bh::GroverAdaptiveSearchWithLocalSearch,
                       channel::PauliNoiseChannel) -> NamedTuple

Execute one GAS+LS round with a noisy Grover sample. Mirror of
`step_gas_bh!` but the inner Grover `j` iterations run with
`noisy_grover_search` (state-vector MCWF, with prep-noise injection per
`noisy_grover_search` default).

The classical hill-climb (`local_search!`) is unchanged — basin-hopping's
classical leg is paper-defined as a perfect oracle query stream, only the
quantum leg sees Pauli noise.

At `channel.p_eq == 0.0` this is bit-exact equivalent to
`step_gas_bh!(gas_bh)`.

Oracle accounting matches `step_gas_bh!`: `j` Grover iterations + 1
marked-check on the quantum side, plus whatever `local_search!` reports.
"""
function noisy_step_gas_bh!(
    gas_bh::GroverAdaptiveSearchWithLocalSearch,
    channel::PauliNoiseChannel,
)
    if channel.p_eq == 0.0
        return step_gas_bh!(gas_bh)
    end

    gas = gas_bh.gas
    m = gas.schedule.m_current
    j = rand(gas.rng, 0:m-1)

    # Marked-first cache (matches step_gas_bh!).
    if gas.cached_threshold != gas.current_threshold
        _refresh_marked_first_cache!(gas)
    end
    r = gas.cached_r

    # No marked states: terminal.
    if r == 0
        round_idx = length(gas_bh.trajectory_bh) + 1
        entry = (round=round_idx, threshold=gas.current_threshold,
                 k_used=0, z_grover=gas.best_z, z_local=gas.best_z,
                 improved=false, cumulative_queries=gas.cumulative_queries,
                 cumulative_classical_queries=gas_bh.cumulative_classical_queries)::GASBHStepResult
        push!(gas_bh.trajectory_bh, entry)
        return (improved=false, z_grover=gas.best_z, z_local=gas.best_z, exhausted=true)
    end

    # Noisy Grover sample: state-vector MCWF (replaces _grover_sample_one analytic).
    ge = GroverEvolution(gas.n_qubits, gas.Ez; E0=gas.current_threshold)
    state = noisy_grover_search(ge, channel; iterations=j)
    z_grover = sample(state, 1; rng=gas.rng)[1]

    # j Grover iterations + 1 marked-check (matches step_gas_bh!).
    gas.cumulative_queries += j + 1

    grover_energy = gas.Ez[z_grover + 1]

    if grover_energy < gas.current_threshold
        # Grover hit → run classical local search (no noise on classical leg).
        z_local, n_classical = gas_bh.local_search!(z_grover)
        gas_bh.cumulative_classical_queries += n_classical
        local_energy = gas.Ez[z_local + 1]
        local_energy <= grover_energy || error(
            "local_search! violated hill-climb invariant: " *
            "input z_grover=$z_grover (E=$grover_energy) → output z_local=$z_local " *
            "(E=$local_energy). Callback must return a state with energy ≤ input energy.")

        new_threshold = local_energy
        if gas.threshold_floor !== nothing && new_threshold < gas.threshold_floor
            new_threshold = gas.threshold_floor
        end
        gas.current_threshold = new_threshold
        gas.best_z = z_local
        gas.best_energy = local_energy
        reset!(gas.schedule)
        improved = true
    else
        z_local = z_grover
        next_m!(gas.schedule)
        improved = false
    end

    round_idx = length(gas_bh.trajectory_bh) + 1
    entry = (round=round_idx, threshold=gas.current_threshold,
             k_used=j, z_grover=z_grover, z_local=z_local,
             improved=improved, cumulative_queries=gas.cumulative_queries,
             cumulative_classical_queries=gas_bh.cumulative_classical_queries)::GASBHStepResult
    push!(gas_bh.trajectory_bh, entry)

    (improved=improved, z_grover=z_grover, z_local=z_local, exhausted=false)
end

"""
    noisy_run_gas_bh!(gas_bh::GroverAdaptiveSearchWithLocalSearch,
                     channel::PauliNoiseChannel; budget::Int) -> NamedTuple

Run noisy GAS+LS until convergence or query budget exhausted. Mirror of
`run_gas_bh!`. Budget counts Grover oracle queries only (not classical).
"""
function noisy_run_gas_bh!(
    gas_bh::GroverAdaptiveSearchWithLocalSearch,
    channel::PauliNoiseChannel;
    budget::Int,
)
    gas = gas_bh.gas
    while gas.cumulative_queries < budget
        result = noisy_step_gas_bh!(gas_bh, channel)
        result.exhausted && break
    end

    (best_z = gas.best_z,
     best_energy = gas.best_energy,
     cumulative_queries = gas.cumulative_queries,
     cumulative_classical_queries = gas_bh.cumulative_classical_queries,
     n_rounds = length(gas_bh.trajectory_bh),
     found_global_min = gas.best_energy == minimum(gas.Ez))
end

#==============================================================================#
# noisy_aa_search — per-Q-iter noise for Amplitude Amplification
#==============================================================================#

"""
    noisy_aa_search(aa::AmplitudeAmplification, channel::PauliNoiseChannel;
                    iterations::Int, noisy_prep::Bool=true) -> Vector{ComplexF64}

Initialize state to `A|0⟩` and apply `iterations` applications of the
Brassard-Høyer-Mosca-Tapp operator `Q = (2|ψ⟩⟨ψ| - I) · S_χ`, with one MCWF
Pauli channel realization after each `Q`. Returns the final state vector.

# State-preparation noise
If `noisy_prep == true` (default), one `apply_noise!` call is injected
immediately after `A|0⟩` is prepared (here `aa.psi`, which for HBAA is the
Hamming-ball Dicke state). Models the cumulative Pauli-twirled error of the
prep circuit as ≈ 1 Q-iter equivalent. Dicke-state prep is deeper than
uniform prep (O(n^2) vs O(n) gates) — using a uniform `apply_noise!` here is
a paper-defendable lower bound; tighten by passing a separate higher-p
`channel` if needed.

At `channel.p_eq == 0.0` this is bit-exact equivalent to `aa_search(aa;
iterations)` — delegated as a single call, no MCWF overhead.

Physical meaning: per-iteration noise models the accumulating decoherence
during a depth-`k` AA circuit. `aa_search + apply_noise!` once at the end
underestimates decay by a factor of k, since Pauli-twirled survival
probability scales as (1 - 2 p_eq)^(2 k n).

# Requirements
- `aa.mode == :state_vector` (analytic mode has no state vector to inject noise into)
- `aa.backend == :cpu` (GPU support can be added via the CUDA extension later)
- `channel.n_qubits == aa.n_qubits`
"""
function noisy_aa_search(
    aa::AmplitudeAmplification,
    channel::PauliNoiseChannel;
    iterations::Int,
    noisy_prep::Bool = true,
)::Vector{ComplexF64}
    iterations >= 0 || throw(ArgumentError(
        "iterations must be ≥ 0, got $iterations"))

    # Fast path: ideal — single pass, no MCWF overhead.
    if channel.p_eq == 0.0
        return aa_search(aa; iterations=iterations)
    end

    aa.mode == :state_vector || throw(ArgumentError(
        "noisy_aa_search requires aa.mode == :state_vector for state-level " *
        "noise injection; got :$(aa.mode). For analytic mode, apply the " *
        "Pauli-twirled decay factor to aa_success_probability manually."))
    aa.backend == :cpu || throw(ArgumentError(
        "noisy_aa_search currently supports aa.backend == :cpu only; " *
        "got :$(aa.backend). GPU backend may be added via the CUDA extension."))
    channel.n_qubits == aa.n_qubits || throw(DimensionMismatch(
        "channel.n_qubits $(channel.n_qubits) != aa.n_qubits $(aa.n_qubits)"))

    state = copy(aa.psi)
    if noisy_prep
        apply_noise!(state, channel)         # prep noise: 1 Q-iter equivalent
    end
    @inbounds for _ in 1:iterations
        aa_iterate!(state, aa; iterations=1)
        apply_noise!(state, channel)
    end
    state
end

#==============================================================================#
# noisy_iqae! — per-Grover-iter noise for Iterative Quantum Amplitude Estimation
#==============================================================================#

"""
    _noisy_sample_good_count_cpu(iqae, channel, k, n_shots) -> Int

Build one noisy realization of Q^k |ψ₀⟩ via step-by-step
`grover_iterate! + apply_noise!`, then draw `n_shots` measurements and count
"good" outcomes (Ez[s+1] ≤ threshold).

A single trajectory is shared across the n_shots — the standard IQAE
convention. This is the bit-exact analog of `_sample_good_count_cpu` when
`channel.p_eq > 0`; at `p_eq == 0` the caller (`noisy_iqae!`) bypasses this
helper and delegates to `run_iqae!` directly for ideal-path fastness.
"""
function _noisy_sample_good_count_cpu(
    iqae::IterativeQuantumAmplitudeEstimation,
    channel::PauliNoiseChannel,
    k::Int,
    n_shots::Int,
)::Int
    # Degenerate (r=0 or r=N): no GroverEvolution handle. Noise has no effect
    # on the success probability (no/all marked states). Fall through to the
    # analytic formula to match the ideal path exactly.
    if iqae.ge === nothing
        p = clamp(sin((2k + 1) * iqae.theta_true)^2, 0.0, 1.0)
        n_good = 0
        for _ in 1:n_shots
            n_good += rand(iqae.rng) < p ? 1 : 0
        end
        return n_good
    end

    # Build noisy Q^k |ψ₀⟩ one iter at a time.
    state = grover_search(iqae.ge; iterations=0)   # |s⟩
    @inbounds for _ in 1:k
        grover_iterate!(state, iqae.ge; iterations=1)
        apply_noise!(state, channel)
    end

    samples = sample(state, n_shots; rng=iqae.rng)
    count(s -> iqae.Ez[s + 1] <= iqae.threshold, samples)
end

"""
    _noisy_step_iqae!(iqae, channel) -> NamedTuple

One IQAE iteration with per-Grover-iter Pauli noise. Mirrors `step_iqae!`
(Grinko Algorithm 1) byte-for-byte except for the sample line, which goes
through `_noisy_sample_good_count_cpu`. Pooling, CI, θ-update, and book-
keeping are identical — noise enters only via the measurement distribution.
"""
function _noisy_step_iqae!(
    iqae::IterativeQuantumAmplitudeEstimation,
    channel::PauliNoiseChannel,
)
    sched = iqae.schedule

    k, upper = find_next_k(iqae.k_prev, iqae.theta_lo, iqae.theta_hi, iqae.upper_half)
    K = 4k + 2

    L_max = pi / (4 * sched.epsilon_target) * (1 - 2 * sin(pi / 14))^2 / 32
    n_shots = _no_overshoot_shots(sched, K, L_max)

    n_good = _noisy_sample_good_count_cpu(iqae, channel, k, n_shots)

    pooled_good = n_good
    pooled_shots = n_shots
    if !isempty(iqae.history)
        j = length(iqae.history)
        while j >= 1 && iqae.history[j].k == k
            pooled_good += iqae.history[j].n_good
            pooled_shots += iqae.history[j].n_shots
            j -= 1
        end
    end

    (p_lo, p_hi) = _confidence_interval(sched.ci_method, pooled_good, pooled_shots,
                                        sched.alpha, sched.T_max)
    (theta_lo_new, theta_hi_new) =
        update_theta_from_p(iqae.theta_lo, iqae.theta_hi, K, p_lo, p_hi, upper)

    iqae.theta_lo = theta_lo_new
    iqae.theta_hi = theta_hi_new
    iqae.k_prev = k
    iqae.upper_half = upper
    iqae.cumulative_queries += k * n_shots
    iqae.cumulative_shots += n_shots
    iqae.round += 1

    a_lo = sin(theta_lo_new)^2
    a_hi = sin(theta_hi_new)^2

    entry = (round=iqae.round, k=k, scaling=K, upper_half=upper,
             n_good=n_good, n_shots=n_shots,
             pooled_good=pooled_good, pooled_shots=pooled_shots,
             a_lo=a_lo, a_hi=a_hi,
             theta_lo=theta_lo_new, theta_hi=theta_hi_new)::IQAEHistoryEntry
    push!(iqae.history, entry)

    converged = (a_hi - a_lo) / 2 < sched.epsilon_target
    (; round=iqae.round, k, scaling=K, upper_half=upper, n_good, n_shots,
       pooled_good, pooled_shots, a_lo, a_hi,
       theta_lo=theta_lo_new, theta_hi=theta_hi_new, converged)
end

"""
    noisy_iqae!(iqae::IterativeQuantumAmplitudeEstimation,
                channel::PauliNoiseChannel;
                max_queries::Int = typemax(Int)) -> AmplitudeEstimate

Drop-in replacement for `run_iqae!(iqae; max_queries)` with per-Grover-iter
Pauli noise injection. Every `Q` application inside the Grover iterator
`Q^k` is followed by one `apply_noise!(state, channel)` MCWF realization.

At `channel.p_eq == 0.0` this delegates to `run_iqae!` — bit-exact and with
no MCWF overhead (single C ccall per sampling round, matching the ideal
fast path).

# Requirements
- `iqae.mode == :state_vector` (analytic mode has no state vector to noise)
- `iqae.backend == :cpu` (GPU noisy IQAE can be added via the CUDA extension)
- `channel.n_qubits == iqae.n_qubits`

# Physics
Pauli-twirled Grover success scales as
    P(match; k) ≈ (1-2 p_eq)^(2 k n) · sin²((2k+1)θ) + (1 - …) · (r/N).
Per-iter injection captures the k-fold accumulated decoherence; applying
`apply_noise!` once at the end only decays by a factor of (1-2 p_eq)^(2 n),
underestimating the decay budget by the factor k. For k ≥ 2 this underestimate
is not acceptable in the paper3 NISQ analysis.
"""
function noisy_iqae!(
    iqae::IterativeQuantumAmplitudeEstimation,
    channel::PauliNoiseChannel;
    max_queries::Int = typemax(Int),
)::AmplitudeEstimate
    # Fast path: ideal — delegate to run_iqae! (bit-exact ideal behavior, no MCWF cost).
    if channel.p_eq == 0.0
        return run_iqae!(iqae; max_queries=max_queries)
    end

    iqae.mode == :state_vector || throw(ArgumentError(
        "noisy_iqae! requires iqae.mode == :state_vector for state-level " *
        "noise injection; got :$(iqae.mode). For analytic mode, apply the " *
        "Pauli-twirled decay factor to p_ideal manually."))
    iqae.backend == :cpu || throw(ArgumentError(
        "noisy_iqae! currently supports iqae.backend == :cpu only; " *
        "got :$(iqae.backend). GPU backend may be added via the CUDA extension."))
    channel.n_qubits == iqae.n_qubits || throw(DimensionMismatch(
        "channel.n_qubits $(channel.n_qubits) != iqae.n_qubits $(iqae.n_qubits)"))

    reason = :max_queries
    while iqae.round < iqae.schedule.T_max && iqae.cumulative_queries < max_queries
        event = _noisy_step_iqae!(iqae, channel)
        if event.converged
            reason = :precision_reached
            break
        end
    end
    if iqae.round >= iqae.schedule.T_max && reason != :precision_reached
        reason = :T_max
    end
    _finalize_result(iqae, reason)
end

#==============================================================================#
# p_match_with_noise — analytic Pauli-twirled Grover decoherence formula
#==============================================================================#

"""
    p_match_with_noise(g::GroverAnalytic, k::Int, channel::PauliNoiseChannel) -> Float64

Closed-form approximation to the probability of measuring a marked state after
`k` Grover iterations in the presence of a Pauli channel.

Formula (Pablo-Norman, Ruiz-Altaba, PRA 61, 012301 (1999) generalized via
Pauli 2-design):
```
    p_eq = p_x + p_y + p_z
    D(k, n) = (1 - 2·p_eq)^(2·k·n)   — coherent-amplitude decay factor
    P(match; k) = D(k, n) · sin²((2k+1)θ)  +  (1 - D(k, n)) · (r/N)
```

# Limits
- `p_eq → 0`: recovers ideal Grover `sin²((2k+1)θ)`.
- `p_eq → 1/2`: decay factor → 0 instantly, P → r/N uniform.
- `k → ∞` at fixed `p_eq > 0`: exponential decay to uniform.

# Scope / caveats
- The 2-design average washes out the Pauli anisotropy — this formula depends
  only on `p_eq`. If anisotropy effects matter (e.g. the oracle sits in a
  specific basis and pure-Z dephasing commutes with it), use
  `noisy_grover_search` (explicit state-vector MCWF).
- Approximation is most accurate at small `p_eq` and moderate `k`. For
  `k·p_eq > 1` the formula still gives a useful upper bound but can under-
  estimate late-time P(match) mixing with the ideal oscillation.
"""
function p_match_with_noise(
    g::GroverAnalytic,
    k::Int,
    channel::PauliNoiseChannel,
)::Float64
    k >= 0 || throw(ArgumentError("k must be ≥ 0, got $k"))
    p_eq = channel.p_eq
    decay = (1 - 2 * p_eq)^(2 * k * channel.n_qubits)
    p_ideal = sin((2k + 1) * g.theta)^2
    p_uniform = g.r / g.N
    decay * p_ideal + (1 - decay) * p_uniform
end
