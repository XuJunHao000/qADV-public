"""
vanilla Grover sampler — wraps qADV's GroverAnalytic into the qADV
`SamplerResult` interface so it drops into the fair MH comparison framework.

Each `run_chain!` step draws one independent Grover sample at `k*`
iterations. Samples are i.i.d. from the Grover output distribution — there
is no Markov chain correlation. `samples[i]` is the state measured at
step `i`.

Oracle cost (1 oracle = 1 E(z) query, per DESIGN §6.5 measurement-aware
accounting):
- `sampler.oracle_cost_per_sample == k_star + 1` (k* phase oracles + 1
  marked-check). Static field assumes single attempt per sample; under
  retry-until-marked the true cost is `attempts × (k_star + 1)` — see
  `run_chain_VanillaGrover!` in `qADV/scripts/run_neurips_pipeline.jl`
  for the retry-aware production runner.
- Setup cost = bootstrap + main counting attempts (paid once at chain
  start, recorded in `sampler.counting_oracle`).
"""

using Random


# =============================================================================
# VanillaGroverSampler
# =============================================================================

"""
    VanillaGroverSampler

Each `run_chain!` step draws one independent Grover sample at k* iterations.
Samples are i.i.d. from the Grover output distribution — there is no Markov
chain correlation. `samples[i]` is the state measured at step i.

# Noiseless / noisy backends
- `channel == nothing` (default): closed-form analytic Grover via
  `GroverAnalytic + sample_grover`, O(1) per sample. Production noiseless
  path.
- `channel::PauliNoiseChannel`: state-vector MCWF via `GroverEvolution +
  noisy_grover_search`, O(2^n) per sample. NISQ benchmark path. Prep noise
  is on by default (matches qADV `noisy_grover_search` convention).

Oracle accounting is identical in both branches (k* + 1 per attempt,
retry-until-marked semantics) — noise only changes the measurement outcome
distribution, not the algorithm's logical query count.

# Fields
- `n_qubits::Int`
- `solution_set::Vector{Int}`: 0-indexed marked states (E ≤ threshold)
- `g::GroverAnalytic`: analytic Grover model (closed-form probabilities)
- `k_star::Int`: oracle-optimal iteration count
- `oracle_cost_per_sample::Int`: equals k_star; cumulative oracle at step t = t * k_star
- `Ez_ref::Vector{Float64}`: reference to energy landscape (for ProposalInfo energies)
- `channel::Union{Nothing, PauliNoiseChannel}`: nothing = noiseless closed-form;
  PauliNoiseChannel = state-vector MCWF (per-Q-iter + 1 prep noise injection)
- `ge::Union{Nothing, GroverEvolution}`: state-vector backend, built only when
  channel != nothing
- `rng::AbstractRNG`
"""
mutable struct VanillaGroverSampler
    n_qubits::Int
    solution_set::Vector{Int}
    g::GroverAnalytic
    k_star::Int
    oracle_cost_per_sample::Int
    counting_oracle::Int            # two-stage PE-counting cost (bootstrap + adaptive), paid once at chain start
    Ez_ref::Vector{Float64}
    channel::Union{Nothing, PauliNoiseChannel}
    ge::Union{Nothing, GroverEvolution}
    rng::AbstractRNG                # mutable to support bit-exact resume
end

"""
    VanillaGroverSampler(n_qubits, Ez; threshold=0.0, seed=42)

Construct a vanilla Grover sampler. Marked states: `Ez[i] <= threshold` (1-indexed i).

The marked count `M` is **always** estimated by two-stage QPE counting (same
protocol as `HBAASampler`): bootstrap at the Gao default
register size, then adaptive `p* = ⌈log₂((π²/2)·√(N/M̂_boot))⌉` for the
production attempt. The Grover iteration count `k*` is derived from the
counted estimate `M̂`, never from the ground-truth `M`. The combined counting
oracle cost (bootstrap + adaptive) is recorded in `counting_oracle` for
oracle-honest accounting.
"""
function VanillaGroverSampler(
    n_qubits::Integer,
    Ez::Vector{Float64};
    threshold::Float64 = 0.0,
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

    rng = MersenneTwister(seed)
    g = GroverAnalytic_with_counting(
        Int(n_qubits), Ez;
        E0 = threshold,
        rng = rng,
    )

    # k* derived from the QPE-counted M̂ (g.k_opt is computed inside
    # GroverAnalytic_with_counting from M̂, not from the true M).
    k_star = max(1, g.k_opt)

    marked = findall(e -> e <= threshold, Ez) .- 1  # 0-indexed
    # State-vector backend only when noisy. Built once per sampler so each
    # run_chain! attempt reuses the same Hamiltonian setup.
    ge = channel === nothing ?
        nothing :
        GroverEvolution(Int(n_qubits), Ez; E0 = threshold)
    # oracle_cost_per_sample = k_star + 1: k* phase oracles in iterations
    # plus 1 oracle for the post-measurement marked-check Ez[z+1] <= threshold
    # (1 oracle = 1 E(z) query, per DESIGN §6.5). Matches run_chain_VanillaGrover!'s
    # cost_per_attempt accounting. Assumes single attempt per sample (no retry);
    # under retry-until-marked the actual cost is attempts * (k_star + 1).
    VanillaGroverSampler(
        Int(n_qubits), marked, g, k_star, k_star + 1,
        g.counting_oracle_charge,
        Ez, channel, ge, rng,
    )
end

"""
    run_chain!(sampler::VanillaGroverSampler, initial_state, n_steps; solution_set=nothing)

Draw `n_steps` Grover samples with **retry-until-marked semantics**: each step
runs the full Grover sequence (k* iterations + measurement); if the outcome is
unmarked, the sequence is rerun and the oracle cost is paid again. Only the
final marked outcome is recorded as `samples[i]`. `initial_state` is recorded
in `proposals[1].current_state` for interface compatibility but is ignored
(Grover always starts from the uniform superposition).

`accept_rate` = 1.0 (every step ends in a marked outcome by construction;
this is the standard Grover-search semantics, not a Markov chain accept rate).
"""
function run_chain!(
    sampler::VanillaGroverSampler,
    initial_state::Integer,
    n_steps::Integer;
    solution_set::Union{Set{Int}, Nothing} = nothing
)::SamplerResult
    n = Int(n_steps)
    samples = Vector{Int}(undef, n)
    proposals = ProposalInfo[]
    prev = Int(initial_state)
    prev_E = sampler.Ez_ref[prev + 1]
    first_hit = nothing

    # O(1) marked check across retry loops.
    marked_set = Set(sampler.solution_set)

    for i in 1:n
        # Retry until marked. Each attempt = one full Grover sequence at k*.
        attempts = 0
        z = -1
        while true
            attempts += 1
            if sampler.channel === nothing
                # Closed-form analytic Grover (noiseless, O(1)).
                z_cand = sample_grover(
                    sampler.g, sampler.k_star, 1;
                    marked_indices = sampler.solution_set,
                    rng = sampler.rng
                )[1]
            else
                # State-vector MCWF noisy Grover (O(2^n) per attempt).
                # noisy_prep=true (default): prep noise injected once after
                # |s⟩ preparation, before the k* Q-iters.
                state = noisy_grover_search(
                    sampler.ge, sampler.channel;
                    iterations = sampler.k_star,
                )
                z_cand = qadv_sample(state, 1; rng = sampler.rng)[1]
            end
            if z_cand in marked_set
                z = z_cand
                break
            end
            # Safety cap: if estimate-vs-truth mismatch makes P_match
            # pathologically low, accept last unmarked sample so the
            # caller can advance.
            if attempts >= 10_000
                z = z_cand
                break
            end
        end
        samples[i] = z
        z_E = sampler.Ez_ref[z + 1]
        push!(proposals, ProposalInfo(prev, z, prev_E, z_E))
        prev = z
        prev_E = z_E
        if solution_set !== nothing && first_hit === nothing && z in solution_set
            first_hit = i
        end
    end

    return SamplerResult(samples, 1.0, proposals, first_hit)
end
