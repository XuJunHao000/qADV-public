"""
Basin Hopping with GAS (Grover Adaptive Search) jump.

Quantum basin hopping protocol (Bulger 2005, arXiv:quant-ph/0507193;
Baritompa-Bulger-Wood SIAM J. Optim. 15, 1170, 2005):

    repeat until budget exhausted:
        # 1. Local phase: Hamming-1 best-neighbor steepest descent
        loop:
            enumerate n_qubits Hamming-1 neighbors of current z
            classical oracle query each (n_qubits classical Ez lookups)
            best_neighbor = argmin energy
            if E(best_neighbor) >= E(z): break  # local optimum reached
            z = best_neighbor
        # 2. Quantum jump: GAS-BBHT with threshold = E(z_local)
        run GAS step:
            sample marked z' from {z'' : E(z'') < threshold} via Grover
            (BBHT schedule controls iteration count)
        if found: z = z'  (continue with new local phase)
        else: GAS schedule grows m, retry next round
        # threshold strictly monotone-decreasing (Dürr-Høyer minimization invariant)

Wraps qADV's `GroverAdaptiveSearchWithLocalSearch` (already implements the
BH outer loop) with a Hamming-1 best-neighbor (steepest descent) callback.

Quantum oracle accounting (per qADV step_gas_bh!): k_used Grover iterations
+ 1 marked-check per round, charged to `cum_oracle_grover_query`.

Classical oracle accounting: callback returns n_classical = n_qubits per
hill-climb step (best-neighbor enumerates the full Hamming-1 ring), summed
into `cumulative_classical_queries`. CSV `cum_oracle_classical` column is
populated by another session (per user 2026-04-28); this sampler tracks the
counter and exposes it via the `GASBBHTBHSampler.classical_queries`
field for downstream wiring.
"""

using Random: MersenneTwister, AbstractRNG


# =============================================================================
# Hamming-1 best-neighbor (steepest descent) hill-climb
# =============================================================================

"""
    hamming1_steepest_descent(z::Int, n_qubits::Int, Ez::Vector{Float64})
        -> (z_local::Int, n_classical::Int)

Best-neighbor steepest descent in the Hamming-1 neighborhood. At each step,
enumerate the n_qubits single-bit-flip neighbors of `z`, classical-query their
energies, select the lowest. Iterate until no neighbor strictly improves
(local optimum reached).

Returns (z_local, n_classical) where n_classical is the total number of
classical Ez evaluations performed (= n_qubits × #hill-climb steps).

Hill-climb invariant: `Ez[z_local + 1] <= Ez[z + 1]`. Ties (no strict
improvement) terminate; this is the standard local-optimum definition.
"""
function hamming1_steepest_descent(z::Int, n_qubits::Int, Ez::Vector{Float64})
    z_cur = z
    e_cur = Ez[z_cur + 1]
    n_classical = 0
    while true
        best_idx = -1
        best_e = e_cur
        for bit_to_flip in 0:(n_qubits - 1)
            neighbor = z_cur ⊻ (1 << bit_to_flip)
            e_n = Ez[neighbor + 1]
            n_classical += 1
            if e_n < best_e
                best_e = e_n
                best_idx = bit_to_flip
            end
        end
        # Local optimum: no neighbor strictly improves
        best_idx == -1 && break
        z_cur = z_cur ⊻ (1 << best_idx)
        e_cur = best_e
    end
    return z_cur, n_classical
end


# =============================================================================
# GASBBHTBHSampler
# =============================================================================

"""
    GASBBHTBHSampler

Quantum basin hopping (Bulger 2005) using GAS-BBHT for the quantum jump and
Hamming-1 best-neighbor steepest descent for the classical local search.

# Fields
- `n_qubits::Int`
- `Ez::Vector{Float64}`: energy landscape, E(z) = Ez[z+1]
- `gas_bh::GroverAdaptiveSearchWithLocalSearch`: qADV BH wrapper around
  `GroverAdaptiveSearch` (BBHT λ=6/5, m_max=⌈√N⌉)
- `seed::Int`

The local-search callback closes over `Ez` and `n_qubits` to call
`hamming1_steepest_descent`.

# Construction
```julia
sampler = GASBBHTBHSampler(n_qubits, Ez; seed = 42)
run_basin_hopping_gas!(sampler; budget = T_max)
```
"""
mutable struct GASBBHTBHSampler
    n_qubits::Int
    Ez::Vector{Float64}
    gas_bh::GroverAdaptiveSearchWithLocalSearch
    seed::Int
    channel::Union{Nothing, PauliNoiseChannel}
end

"""
    GASBBHTBHSampler(n_qubits, Ez; E_init=nothing, threshold_floor=0.0, lambda=6/5, seed=42)

Construct a fresh BH-GAS sampler. `E_init = nothing` follows Dürr-Høyer
Stage 1: random z's energy is the initial threshold. `lambda` is the BBHT
geometric growth factor (BBHT 1998 paper default 6/5, range (1, 4/3)).

`threshold_floor` defaults to `0.0` (attack-enumeration: τ clamps at the
misclassification boundary; once cold-start reaches floor the marked set
freezes at `{z : E(z) < 0}` for enumeration of attack-success solutions).
Pass `threshold_floor = nothing` for vanilla Bulger 2005 quantum basin
hopping (τ shrinks to min(Ez), pure global minimum search).

The local-search callback is fixed to Hamming-1 best-neighbor (steepest
descent), per DESIGN §2.2 Q4 lock-in (2026-04-28).
"""
function GASBBHTBHSampler(
    n_qubits::Integer,
    Ez::Vector{Float64};
    E_init::Union{Float64, Nothing} = nothing,
    threshold_floor::Union{Float64, Nothing} = 0.0,
    lambda::Float64 = 6 / 5,
    seed::Integer = 42,
    channel::Union{Nothing, PauliNoiseChannel} = nothing,
)
    N = 1 << Int(n_qubits)
    length(Ez) == N || throw(DimensionMismatch(
        "Ez length $(length(Ez)) != 2^$n_qubits = $N"))
    if channel !== nothing
        channel.n_qubits == Int(n_qubits) || throw(DimensionMismatch(
            "channel.n_qubits $(channel.n_qubits) != n_qubits $n_qubits"))
    end

    rng = MersenneTwister(Int(seed))
    schedule = BBHTSchedule(lambda = lambda, m_max = ceil(Int, sqrt(N)))
    gas = GroverAdaptiveSearch(
        Int(n_qubits), Ez;
        E_init = E_init, threshold_floor = threshold_floor,
        schedule = schedule, rng = rng,
    )
    n_qubits_int = Int(n_qubits)
    local_search! = function (z::Int)
        return hamming1_steepest_descent(z, n_qubits_int, Ez)
    end
    gas_bh = GroverAdaptiveSearchWithLocalSearch(gas, local_search!)
    return GASBBHTBHSampler(n_qubits_int, Ez, gas_bh, Int(seed), channel)
end


"""
    run_basin_hopping_gas!(sampler; budget) -> sampler

Run the BH-GAS loop until cumulative quantum (Grover) oracle queries reach
`budget`. Classical oracle queries (from hill-climb) are tracked separately
in `sampler.gas_bh.cumulative_classical_queries`.

When `sampler.channel === nothing` (default) the quantum leg uses the
analytic closed-form Grover sampler. When a `PauliNoiseChannel` is set, the
quantum leg switches to state-vector MCWF via `noisy_run_gas_bh!` (per-Q-iter
+ 1 prep noise injection). Classical hill-climb is unchanged in both cases.
"""
function run_basin_hopping_gas!(
    sampler::GASBBHTBHSampler;
    budget::Int,
)::GASBBHTBHSampler
    if sampler.channel === nothing
        run_gas_bh!(sampler.gas_bh; budget = budget)
    else
        noisy_run_gas_bh!(sampler.gas_bh, sampler.channel; budget = budget)
    end
    return sampler
end
