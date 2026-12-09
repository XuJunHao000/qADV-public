"""
GAS-BBHT sampler — Dürr-Høyer (1996) adaptive Grover minimization with
Boyer-Brassard-Høyer-Tapp (1998) randomized iteration scheduling.

Each `run_chain!` step = one GAS round:
  1. Draw `k` uniformly from `{0, …, m − 1}` via the BBHT schedule.
  2. Run Grover with marker `O_f(x) = [E_z(x) < τ]`, measure → `z_out`.
  3. If `E_z(z_out) < τ`: lower threshold, reset `m ← 1`.
     Else: grow `m ← min(λ · m, ⌈√(2^n)⌉)`.

Termination is budget-only — the underlying `GroverAdaptiveSearch` always
runs `n_steps` rounds (no early stopping).

`samples[i] = z_out` of round i (the Grover-measured state, whether or
not it improves the threshold). `first_hit` detects the first round whose
`z_out` lies in `solution_set`.

# Attack-enumeration mode (default for qADV)
By default this sampler sets `threshold_floor = 0.0` on the underlying
`GroverAdaptiveSearch`, so `current_threshold` clamps at the attack threshold
(E ≥ 0 = misclassification boundary). Once cold-start drives τ down to 0,
the marked set freezes at `{z : E(z) < 0}` (the attack-success set) and
subsequent rounds enumerate that fixed set rather than chase argmin. This
aligns the sampler with paper Metric 1 (count of distinct attack-success
solutions) instead of Dürr-Høyer's minimum-finding objective. Pass
`threshold_floor = nothing` to recover vanilla Dürr-Høyer behavior.

Oracle cost per round = k_used + 1 (k_used phase oracles + 1 post-
measurement marked-check Ez[z+1] vs τ; per DESIGN §6.5 "1 oracle = 1
E(z) query"). Use `oracle_costs_per_step(sampler)` post-run for the
per-step cost vector.
"""

using Random


# =============================================================================
# GASBBHTSampler
# =============================================================================

"""
    GASBBHTSampler

# Fields
- `n_qubits::Int`
- `Ez::Vector{Float64}`: energy landscape (reference, not copied)
- `gas::GroverAdaptiveSearch`: the wrapped GAS instance (mutated by run_chain!)
- `channel::Union{Nothing, PauliNoiseChannel}`: nothing = noiseless analytic
  (closed-form Grover); PauliNoiseChannel = state-vector MCWF per-Q-iter
  noise (NISQ benchmark). Oracle accounting unchanged in both branches.
"""
mutable struct GASBBHTSampler
    n_qubits::Int
    Ez::Vector{Float64}
    gas::GroverAdaptiveSearch
    channel::Union{Nothing, PauliNoiseChannel}
end

"""
    GASBBHTSampler(n_qubits, Ez; E_init=nothing, threshold_floor=0.0, lambda=6/5, seed=42)

Construct a GAS sampler. `E_init = nothing` uses the Dürr-Høyer Stage 1 protocol
(random z's energy is the initial threshold). Sampling backend is fixed to
the analytic GroverAnalytic closed-form (O(1) per sample, scales to n ≥ 30).

`threshold_floor` defaults to `0.0` (attack-enumeration: τ clamps at the
misclassification boundary E < 0; marked set freezes at the attack-success
set once cold-start reaches floor). Pass `threshold_floor = nothing` to
recover vanilla Dürr-Høyer minimum-finding (τ shrinks to min(Ez)).

Termination is budget-only — the underlying `GroverAdaptiveSearch` no longer
has an `n_fail_stop` early-stop heuristic, so `run_chain!` always consumes
its full `n_steps` budget (paper-faithful fixed-budget protocol).
"""
function GASBBHTSampler(
    n_qubits::Integer,
    Ez::Vector{Float64};
    E_init::Union{Float64, Nothing} = nothing,
    threshold_floor::Union{Float64, Nothing} = 0.0,
    lambda::Float64 = 6 / 5,
    seed::Integer = 42,
    channel::Union{Nothing, PauliNoiseChannel} = nothing,
)
    N = 1 << n_qubits
    length(Ez) == N || throw(DimensionMismatch(
        "Ez length $(length(Ez)) != 2^$n_qubits = $N"))
    if channel !== nothing
        channel.n_qubits == Int(n_qubits) || throw(DimensionMismatch(
            "channel.n_qubits $(channel.n_qubits) != n_qubits $n_qubits"))
    end

    schedule = BBHTSchedule(lambda = lambda, m_max = ceil(Int, sqrt(N)))
    gas = GroverAdaptiveSearch(
        Int(n_qubits), Ez;
        E_init = E_init,
        threshold_floor = threshold_floor,
        schedule = schedule,
        rng = MersenneTwister(seed)
    )
    GASBBHTSampler(Int(n_qubits), Ez, gas, channel)
end

"""
    run_chain!(sampler::GASBBHTSampler, initial_state, n_steps; solution_set=nothing)

Run `n_steps` GAS rounds. `initial_state` is recorded for interface compatibility
but otherwise ignored — GAS re-initializes via its own `E_init` / random state
in the constructor.

If `gas.current_threshold` drops at or below `minimum(Ez)`, no more progress is
possible; the remaining samples are padded with `gas.best_z`.

`accept_rate` = fraction of steps where BBHT declared an "improvement" (E < threshold).
"""
function run_chain!(
    sampler::GASBBHTSampler,
    initial_state::Integer,
    n_steps::Integer;
    solution_set::Union{Set{Int}, Nothing} = nothing
)::SamplerResult
    samples = Int[]
    proposals = ProposalInfo[]
    first_hit = nothing
    n_improved = 0

    for step in 1:Int(n_steps)
        prev_best = sampler.gas.best_z
        prev_E = sampler.gas.best_energy
        result = sampler.channel === nothing ?
            step_gas!(sampler.gas) :
            noisy_step_gas!(sampler.gas, sampler.channel)

        if result.exhausted
            # No marked states left (marked set is empty under current τ).
            # In attack-floor mode (default τ_floor=0) this only happens when
            # the landscape has no E < 0 state — a §7.2-rejected image.
            # In vanilla minimum-finding mode (τ_floor=nothing), this happens
            # once GAS has converged to argmin Ez. Pad with best state.
            best_z = sampler.gas.best_z
            best_E = sampler.gas.best_energy
            while length(samples) < n_steps
                push!(samples, best_z)
                push!(proposals, ProposalInfo(best_z, best_z, best_E, best_E))
            end
            break
        end

        z = result.z_out
        z_E = sampler.Ez[z + 1]
        push!(samples, z)
        push!(proposals, ProposalInfo(prev_best, z, prev_E, z_E))

        if result.improved
            n_improved += 1
        end
        if solution_set !== nothing && first_hit === nothing && z in solution_set
            first_hit = step
        end
    end

    accept_rate = n_improved / Int(n_steps)
    return SamplerResult(samples, accept_rate, proposals, first_hit)
end

"""
    oracle_costs_per_step(sampler::GASBBHTSampler) -> Vector{Int}

Per-step Grover oracle cost from the BBHT schedule (k_used + 1 per round —
k_used phase oracles in the j Grover iterations, plus 1 oracle for the
post-measurement marked-check Ez[z+1] vs τ; per DESIGN §6.5 "1 oracle =
1 E(z) query"). `cumsum(oracle_costs_per_step(s))` gives the cumulative
oracle budget at each step, suitable as x-axis for oracle-normalized AF
plots and matches `run_chain_GASBBHT!`'s chain CSV cum_oracle_total.

Returns an empty vector before `run_chain!` has been called.
"""
function oracle_costs_per_step(sampler::GASBBHTSampler)::Vector{Int}
    [entry.k_used + 1 for entry in sampler.gas.trajectory]
end
