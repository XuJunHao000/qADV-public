# GroverAdaptiveSearch.jl
# Dürr-Høyer (1996) + BBHT (1998) adaptive Grover minimization.
#
# GAS iteratively lowers an energy threshold by Grover-searching for states below it.
# The BBHT schedule geometrically grows the Grover iteration count on failure, resets on success.
#
# Sampling backend is fixed to GroverAnalytic (O(1) per sample, closed-form
# sin²((2k+1)θ) distribution). The :state_vector path was removed in the
# 2026-04-28 destructive refactor — production needs scale to n=19+ where
# state-vector simulation is infeasible, and analytic mode is bit-exact for
# the noiseless idealized Grover output distribution.
#
# Termination is budget-only: chains run until cumulative_queries >= budget.
# The BBHT n_fail_stop early-termination heuristic was removed in the same
# refactor — paper-faithful fixed-budget protocol requires GAS to consume
# exactly T_max oracle calls for fair comparison with HBAA / Fixed Grover /
# Sparse-RS / Classical-HB chains.
#
# Hybrid variant (GroverAdaptiveSearchWithLocalSearch) runs a user-provided classical
# hill-climb callback after each Grover hit, upgrading GAS to quantum basin hopping.
#
# References:
#   Dürr, Høyer, arXiv:quant-ph/9607014 (1996)
#   Boyer, Brassard, Høyer, Tapp, Fortschritte der Physik 46, 493 (1998)
#   Gilliam, Woerner, Gonciulea, Quantum 5, 428 (2021)
#   Baritompa, Bulger, Wood, SIAM J. Optim. 15, 1170 (2005)
#
# API:
#   sched = BBHTSchedule(lambda=6/5, m_max=ceil(Int, sqrt(N)))
#   gas = GroverAdaptiveSearch(n, Ez; E_init=..., schedule=sched)
#   result = run_gas!(gas; budget=ceil(Int, 22.5*sqrt(N)))
#   step_gas!(gas)
#
#   gas_bh = GroverAdaptiveSearchWithLocalSearch(gas, local_search!)
#   result = run_gas_bh!(gas_bh; budget=...)

using Random: AbstractRNG, default_rng, rand

#==============================================================================#
# BBHTSchedule
#==============================================================================#

"""
    BBHTSchedule

Boyer-Brassard-Høyer-Tapp (1998) geometric iteration schedule for Grover search.

`m` is the upper bound: each round picks j uniformly from {0, ..., m-1}.
On failure: `m ← min(m_max, ⌈λ·m⌉)` (geometric growth).
On success: `m ← 1` (reset).

# Fields
- `lambda::Float64`: Growth factor (BBHT 1998 paper default 6/5 = 1.2; any λ ∈ (1, 4/3) per paper)
- `m_max::Int`: Ceiling to prevent overshoot (typical ⌈√N⌉)
- `m_current::Int`: Current upper bound for random iteration count
"""
mutable struct BBHTSchedule
    lambda::Float64
    m_max::Int
    m_current::Int
end

function BBHTSchedule(; lambda::Float64 = 6/5, m_max::Int)
    lambda > 1.0 || throw(ArgumentError("lambda must be > 1 for BBHT growth, got $lambda"))
    m_max >= 1 || throw(ArgumentError("m_max must be >= 1, got $m_max"))
    BBHTSchedule(lambda, m_max, 1)
end

"""
    next_m!(s::BBHTSchedule) -> Int

Advance schedule after a failed Grover round. Returns the new m.
"""
function next_m!(s::BBHTSchedule)::Int
    s.m_current = min(s.m_max, ceil(Int, s.lambda * s.m_current))
    s.m_current
end

"""
    reset!(s::BBHTSchedule) -> BBHTSchedule

Reset schedule after a successful Grover round (improvement found).
"""
function reset!(s::BBHTSchedule)
    s.m_current = 1
    s
end

#==============================================================================#
# GAS Step Result
#==============================================================================#

const GASStepResult = NamedTuple{
    (:round, :threshold, :k_used, :z_out, :improved, :cumulative_queries),
    Tuple{Int, Float64, Int, Int, Bool, Int}
}

#==============================================================================#
# GroverAdaptiveSearch
#==============================================================================#

"""
    GroverAdaptiveSearch

Dürr-Høyer (1996) adaptive Grover minimization with BBHT (1998) iteration scheduling.

Each step:
1. Build Grover oracle for states with E < current_threshold
2. Run k Grover iterations (k from BBHT schedule)
3. Measure → candidate z'
4. If E(z') < threshold: update threshold, reset schedule
5. Else: grow k via BBHT
6. Terminate when budget exhausted (no early-stop heuristic)

# Fields
- `n_qubits`, `N`, `Ez`: Problem specification
- `schedule::BBHTSchedule`: BBHT iteration scheduler
- `rng::AbstractRNG`: Random number generator
- `current_threshold`, `best_z`, `best_energy`: Current search state
- `threshold_floor::Union{Float64, Nothing}`: optional lower bound on `current_threshold`.
  `nothing` (default) = pure Dürr-Høyer minimum-finding, `τ` shrinks to `min(Ez)`.
  Setting a floor `τ_floor` clamps `current_threshold ≥ τ_floor` after every
  improvement; once `τ` reaches `τ_floor`, the marked set is locked at
  `{z : E(z) < τ_floor}` and subsequent rounds enumerate that fixed set instead
  of chasing argmin. This is the attack-enumeration mode used by qADV
  (downstream sets `τ_floor = 0` so marked set = attack-success set `{E < 0}`).
- `trajectory`: History of all steps
- `cumulative_queries`: Total Grover oracle queries used
"""
mutable struct GroverAdaptiveSearch
    # immutable problem data
    n_qubits::Int
    N::Int
    Ez::Vector{Float64}
    schedule::BBHTSchedule
    rng::AbstractRNG
    threshold_floor::Union{Float64, Nothing}  # immutable after construction

    # mutable search state
    current_threshold::Float64
    best_z::Int              # 0-indexed
    best_energy::Float64
    trajectory::Vector{GASStepResult}
    cumulative_queries::Int

    # Marked-first permutation cache for the analytic Grover sampler. `_grover_sample_one`
    # rebuilds the permutation only when `cached_threshold != current_threshold`; otherwise
    # the same `cached_marked_first` is reused across rounds. This is the difference between
    # 477 ms / 115 MB allocation per call (lazy: rebuild Set + unmarked Vector every round)
    # and 1.3 μs / 96 bytes (cached: O(1) index draw into pre-built permutation), measured
    # on n=23 with M=1.94M. Stop-the-world GC under 384-thread parallelism amplified the
    # lazy path to ~33 s/step in production. See REPORT_GAS_BBHT_stuck_chain_audit_2026-04-29.md.
    cached_marked_first::Vector{Int}
    cached_threshold::Float64                  # NaN sentinel = no cache yet
    cached_r::Int                              # marked count under cached_threshold
end

"""
    GroverAdaptiveSearch(n_qubits, Ez; E_init=nothing, threshold_floor=nothing,
                         schedule=..., rng=default_rng())

Construct a GAS instance.

# Arguments
- `n_qubits::Int`: Number of qubits
- `Ez::Vector{Float64}`: Energy vector of length 2^n
- `E_init`: Initial threshold. `nothing` = start from a random state's energy (Dürr-Høyer protocol).
- `threshold_floor::Union{Float64, Nothing}`: Optional lower bound on `current_threshold`.
  `nothing` (default) = pure minimum-finding; numeric value clamps `τ ≥ τ_floor`
  after each improvement (attack-enumeration mode, see struct docstring).
- `schedule::BBHTSchedule`: BBHT scheduler (default λ=6/5 per BBHT 1998 paper, m_max=⌈√N⌉)
- `rng::AbstractRNG`: Random number generator

Sampling is fixed to analytic closed-form (no `mode` choice). Termination is
budget-only via `run_gas!`'s `budget` argument (no `n_fail_stop` early-stop).

# Example
```julia
n = 14; N = 2^n
Ez = randn(N)
gas = GroverAdaptiveSearch(n, Ez; E_init=median(Ez))
result = run_gas!(gas; budget=ceil(Int, 22.5*sqrt(N)))
```
"""
function GroverAdaptiveSearch(
    n_qubits::Int,
    Ez::Vector{Float64};
    E_init::Union{Real, Nothing} = nothing,
    threshold_floor::Union{Real, Nothing} = nothing,
    schedule::BBHTSchedule = BBHTSchedule(lambda=6/5, m_max=ceil(Int, sqrt(1 << n_qubits))),
    rng::AbstractRNG = default_rng()
)
    N = 1 << n_qubits
    length(Ez) == N || throw(DimensionMismatch("Ez length $(length(Ez)) != 2^$n_qubits = $N"))

    # Initial state: random z sampled independently of Ez structure.
    # E_init=nothing follows Dürr-Høyer Stage 1 exactly (random z's energy IS the threshold).
    # When E_init is supplied, z is still random — best_z must never encode the global argmin
    # before any Grover query has run (that would falsify query-complexity claims).
    z0 = rand(rng, 0:N-1)
    threshold = E_init === nothing ? Ez[z0 + 1] : Float64(E_init)
    best_z = z0
    best_energy = Ez[z0 + 1]

    floor_val = threshold_floor === nothing ? nothing : Float64(threshold_floor)
    # If init threshold already at/below floor, clamp it up so the invariant
    # `current_threshold ≥ threshold_floor` holds from step 0.
    if floor_val !== nothing && threshold < floor_val
        threshold = floor_val
    end

    GroverAdaptiveSearch(
        n_qubits, N, Ez, schedule, rng, floor_val,
        threshold, best_z, best_energy,
        GASStepResult[], 0,
        Int[], NaN, 0,
    )
end

#==============================================================================#
# step_gas!
#==============================================================================#

"""
    step_gas!(gas::GroverAdaptiveSearch) -> NamedTuple

Execute one GAS step. Returns `(improved, z_out, exhausted)`.

`exhausted = true` iff the current threshold has dropped at or below `min(Ez)`
(no marked state remains). Caller decides what to do — `run_gas!` keeps
spinning until `budget` is consumed; pipeline runners pad with `best_z`.

BBHT protocol: pick j uniformly from {0, ..., m-1}, run j Grover iterations.
"""
function step_gas!(gas::GroverAdaptiveSearch)
    m = gas.schedule.m_current
    # BBHT: choose j uniformly from {0, ..., m-1}
    j = rand(gas.rng, 0:m-1)

    # Refresh marked-first cache iff threshold moved since last call. The cache
    # holds (a) the count `r` of marked states `{z : E(z) < current_threshold}`
    # and (b) a permutation `out` with `out[1:r]` = marked states (ascending Ez
    # index), `out[r+1:N]` = unmarked. Avoids the legacy `findall(...) .- 1`
    # which allocated a Vector{Int} of length r every step (~30 MB at n=23 on
    # img3). Per-step alloc churn under 384-thread Julia GC was the dominant
    # cost in production; see REPORT_GAS_BBHT_stuck_chain_audit_2026-04-29.md.
    if gas.cached_threshold != gas.current_threshold
        _refresh_marked_first_cache!(gas)
    end
    r = gas.cached_r

    # No marked states: threshold is at or below min(Ez). Either we converged to
    # the global minimum (success case, threshold == min(Ez) after a prior hit) or
    # the user-supplied E_init lies below any state's energy (constructor input).
    # Both cases are terminal — no further Grover round can make progress. Report
    # `exhausted = true` so the caller can pad trajectory / break the budget loop.
    if r == 0
        round_idx = length(gas.trajectory) + 1
        entry = (round=round_idx, threshold=gas.current_threshold,
                 k_used=0, z_out=gas.best_z, improved=false,
                 cumulative_queries=gas.cumulative_queries)::GASStepResult
        push!(gas.trajectory, entry)
        return (improved=false, z_out=gas.best_z, exhausted=true)
    end

    # Sample one candidate via Grover with j iterations.
    z_candidate = _grover_sample_one(gas, j)

    # Oracle accounting (1 oracle = 1 E(z) query, per DESIGN §6.5):
    #   j phase oracle calls in the Grover iterations
    #   + 1 oracle for the post-measurement marked-check Ez[z+1] vs τ
    # j=0 → 1 oracle (only the marked-check), j>0 → j+1 oracle.
    # This matches BBHT 1998's implicit measurement charge: paper writes
    # `T += j` as shorthand but the O(√(N/M)) bound only holds when the
    # measurement check is also accounted, otherwise m=1 stage with j=0
    # never grows T and the algorithm never makes progress.
    gas.cumulative_queries += j + 1

    # Check improvement
    candidate_energy = gas.Ez[z_candidate + 1]
    improved = candidate_energy < gas.current_threshold

    if improved
        # Apply optional threshold floor (attack-enumeration mode).
        # Without floor: τ → candidate_energy (Dürr-Høyer minimum-finding).
        # With floor:    τ → max(candidate_energy, floor). Once τ hits floor,
        # marked set freezes; subsequent improvements still update best_z/best_energy
        # (we found another marked state) but τ stays clamped, so the marked set
        # `{z : E(z) < τ}` stays fixed for enumeration.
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
             cumulative_queries=gas.cumulative_queries)::GASStepResult
    push!(gas.trajectory, entry)

    (improved=improved, z_out=z_candidate, exhausted=false)
end

"""
Internal: sample one state from Grover with k iterations using GroverAnalytic
closed-form distribution (sin²((2k+1)θ) marked probability + uniform within
marked / unmarked sets).

Uses the cached marked-first permutation `gas.cached_marked_first`. Rebuilds
only when `current_threshold` has changed since the last call. Output is
bit-exact equivalent to the legacy lazy path for any given RNG state, because
both consume 2 rand calls per sample in the same order and the permutation
preserves the original marked / unmarked index ordering (ascending Ez index).

Single n=23 measurement: lazy path 477 ms + 115 MB / call → cached 1.3 μs +
96 bytes / call. The cache avoids rebuilding `Set(marked_indices)` and the
N − r entry `unmarked_indices` Vector every round; under 384-thread Julia
GC the lazy path's per-call allocation churn forced stop-the-world pauses
that amplified single-thread 0.55 s/step to production 33 s/step.
"""
function _grover_sample_one(gas::GroverAdaptiveSearch, k::Int)::Int
    # Caller (step_gas! / step_gas_bh!) is responsible for refreshing the cache
    # before this call. Both check `cached_threshold != current_threshold` and
    # invoke `_refresh_marked_first_cache!` to guarantee r ≥ 1 here. We trust
    # that contract — no defensive recheck inside the hot loop.
    r = gas.cached_r
    theta = asin(sqrt(r / gas.N))
    k_opt = round(Int, max(0, π / (4 * theta) - 0.5))
    # Hand the cached permutation into GroverAnalytic; sample_grover then takes
    # the fast `!isempty(g.sorted_idx)` branch — no Set / unmarked allocation.
    g = GroverAnalytic(gas.n_qubits, gas.N, r, theta, k_opt, r, gas.cached_marked_first, 0)
    sample_grover(g, k, 1; rng=gas.rng)[1]
end

# Build a permutation `out` of {0, …, N − 1} where `out[1:r]` lists the marked
# states (Ez < threshold) and `out[r+1:N]` the unmarked, both in ascending Ez
# index order. Uses `<` to match step_gas!'s `findall(e -> e < threshold, Ez)`
# semantics — note this differs from the `<=` convention in
# `GroverAnalytic._build_marked_first_perm`. Mutates `gas` in place.
function _refresh_marked_first_cache!(gas::GroverAdaptiveSearch)
    Ez = gas.Ez
    N = gas.N
    thr = gas.current_threshold
    r = 0
    @inbounds for i in 1:N
        Ez[i] < thr && (r += 1)
    end
    # Reuse the existing buffer if it was sized for the same N (almost always true
    # except the very first call when the buffer is the empty Int[] sentinel).
    out = length(gas.cached_marked_first) == N ? gas.cached_marked_first : Vector{Int}(undef, N)
    head = 1
    tail = r + 1
    @inbounds for i in 0:(N - 1)
        if Ez[i + 1] < thr
            out[head] = i
            head += 1
        else
            out[tail] = i
            tail += 1
        end
    end
    gas.cached_marked_first = out
    gas.cached_threshold = thr
    gas.cached_r = r
    return nothing
end

#==============================================================================#
# run_gas!
#==============================================================================#

"""
    run_gas!(gas::GroverAdaptiveSearch; budget::Int) -> NamedTuple

Run GAS until query budget exhausted. If the threshold reaches `min(Ez)`
mid-loop (no marked states left), the loop exits early via `step_gas!`'s
`exhausted` flag — remaining budget is simply not spent at this layer; the
NeurIPS chain runner pads with `best_z` charging 1 oracle/step, see
`run_chain_GASBBHT!` in `qADV/scripts/run_neurips_pipeline.jl`.

# Returns
Named tuple with fields:
- `best_z::Int`: Best state found (0-indexed)
- `best_energy::Float64`: Energy of best state
- `cumulative_queries::Int`: Total Grover oracle queries used
- `n_rounds::Int`: Number of GAS steps executed
- `found_global_min::Bool`: Whether best_energy == minimum(Ez)
"""
function run_gas!(gas::GroverAdaptiveSearch; budget::Int)
    while gas.cumulative_queries < budget
        result = step_gas!(gas)
        result.exhausted && break
    end

    (best_z = gas.best_z,
     best_energy = gas.best_energy,
     cumulative_queries = gas.cumulative_queries,
     n_rounds = length(gas.trajectory),
     found_global_min = gas.best_energy == minimum(gas.Ez))
end

#==============================================================================#
# GroverAdaptiveSearchWithLocalSearch
#==============================================================================#

const GASBHStepResult = NamedTuple{
    (:round, :threshold, :k_used, :z_grover, :z_local, :improved,
     :cumulative_queries, :cumulative_classical_queries),
    Tuple{Int, Float64, Int, Int, Int, Bool, Int, Int}
}

"""
    GroverAdaptiveSearchWithLocalSearch

Quantum basin hopping (Bulger 2005): GAS + classical local search after each Grover hit.

After Grover finds z' with E(z') < threshold, call `local_search!(z')` to hill-climb
to a local optimum z'', then use E(z'') as the new threshold.

# Fields
- `gas::GroverAdaptiveSearch`: Underlying GAS instance
- `local_search!::Function`: `(z::Int) -> (z_local::Int, n_classical_queries::Int)`
- `cumulative_classical_queries::Int`: Total classical oracle queries from local search
- `trajectory_bh::Vector`: Hybrid trajectory with both quantum and classical info
"""
mutable struct GroverAdaptiveSearchWithLocalSearch
    gas::GroverAdaptiveSearch
    local_search!::Function
    cumulative_classical_queries::Int
    trajectory_bh::Vector{GASBHStepResult}
end

"""
    GroverAdaptiveSearchWithLocalSearch(gas, local_search!)

Wrap a GAS instance with a classical local search callback.

# Arguments
- `gas::GroverAdaptiveSearch`: The GAS instance (will be mutated)
- `local_search!::Function`: Callback `(z::Int) -> (z_local::Int, n_classical_queries::Int)`.
  Takes a 0-indexed state, returns (local optimum, number of classical energy evaluations used).
"""
function GroverAdaptiveSearchWithLocalSearch(
    gas::GroverAdaptiveSearch,
    local_search!::Function
)
    GroverAdaptiveSearchWithLocalSearch(gas, local_search!, 0, GASBHStepResult[])
end

"""
    step_gas_bh!(gas_bh::GroverAdaptiveSearchWithLocalSearch) -> NamedTuple

Execute one GAS+LS step. On Grover hit, runs local_search! before updating threshold.
"""
function step_gas_bh!(gas_bh::GroverAdaptiveSearchWithLocalSearch)
    gas = gas_bh.gas
    m = gas.schedule.m_current
    j = rand(gas.rng, 0:m-1)

    # Marked-first cache (see step_gas! for rationale).
    if gas.cached_threshold != gas.current_threshold
        _refresh_marked_first_cache!(gas)
    end
    r = gas.cached_r

    # No marked states: terminal. Same reasoning as step_gas! — report exhausted directly.
    if r == 0
        round_idx = length(gas_bh.trajectory_bh) + 1
        entry = (round=round_idx, threshold=gas.current_threshold,
                 k_used=0, z_grover=gas.best_z, z_local=gas.best_z,
                 improved=false, cumulative_queries=gas.cumulative_queries,
                 cumulative_classical_queries=gas_bh.cumulative_classical_queries)::GASBHStepResult
        push!(gas_bh.trajectory_bh, entry)
        return (improved=false, z_grover=gas.best_z, z_local=gas.best_z, exhausted=true)
    end

    z_grover = _grover_sample_one(gas, j)
    # Same measurement-aware accounting as step_gas!: j Grover iterations +
    # 1 marked-check (per DESIGN §6.5).
    gas.cumulative_queries += j + 1

    grover_energy = gas.Ez[z_grover + 1]

    if grover_energy < gas.current_threshold
        # Grover hit → run local search. Hill climb is defined to never raise energy;
        # a callback returning a higher-energy state violates its contract and must
        # surface as an error (not be silently rescued by preferring z_grover).
        z_local, n_classical = gas_bh.local_search!(z_grover)
        gas_bh.cumulative_classical_queries += n_classical
        local_energy = gas.Ez[z_local + 1]
        local_energy <= grover_energy || error(
            "local_search! violated hill-climb invariant: " *
            "input z_grover=$z_grover (E=$grover_energy) → output z_local=$z_local " *
            "(E=$local_energy). Callback must return a state with energy ≤ input energy.")

        # Apply optional threshold floor (attack-enumeration mode), same as step_gas!.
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
    run_gas_bh!(gas_bh::GroverAdaptiveSearchWithLocalSearch; budget::Int) -> NamedTuple

Run GAS+LS until convergence or query budget exhausted.

Budget counts Grover oracle queries only (not classical queries).
"""
function run_gas_bh!(gas_bh::GroverAdaptiveSearchWithLocalSearch; budget::Int)
    gas = gas_bh.gas
    while gas.cumulative_queries < budget
        result = step_gas_bh!(gas_bh)
        result.exhausted && break
    end

    (best_z = gas.best_z,
     best_energy = gas.best_energy,
     cumulative_queries = gas.cumulative_queries,
     cumulative_classical_queries = gas_bh.cumulative_classical_queries,
     n_rounds = length(gas_bh.trajectory_bh),
     found_global_min = gas.best_energy == minimum(gas.Ez))
end
