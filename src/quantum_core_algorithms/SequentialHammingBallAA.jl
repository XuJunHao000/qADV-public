# SequentialHammingBallAA.jl
# P2 protocol: Sequential Hamming-ball Amplitude Amplification with always-update
# walker + per-cell PE-counting cache + oracle-honest accounting (FR §3.4 / §4).
#
# One chain alternates two stages per step:
#   Step 1 (counting) — Gao 2022 PE counting on current Hamming ball, returning
#                        M̂_d. Skipped if cache is fresh and walker hasn't
#                        recentered. Charges 2^p − 1 oracle calls per attempt.
#   Step 2 (Grover)   — apply Q^{k̂*} on current Dicke ball state and sample.
#                        k̂* is derived from M̂ (algorithm's belief). Sampling
#                        uses TRUE θ (cheating-simulator physics).
#   Step 3 (walker)   — center ← X_t (always-update, marked or not). Triggers
#                        ball rebuild + cache invalidation for next step.
#
# Oracle-honest accounting: every chain step appends to `oracle_used`.
#
# References:
#   Gao 2022 PRR §II.D                        — counting subroutine
#   Brassard, Høyer, Mosca, Tapp (2002)        — single-shot AA
#   Magniez, Nayak, Roland, Santha (2007/2011) — quantum walk on Markov chain

using Random: AbstractRNG, default_rng, rand

#==============================================================================#
# Hamming-ball enumeration (cached helper)
#==============================================================================#

"""
    enumerate_hamming_ball(center, radius, n_qubits) -> Vector{Int}

Enumerate the Hamming ball `{z ∈ {0,1}^n : d_H(z, center) ≤ radius}` as a
sorted `Vector{Int}` of 0-indexed states. Cost `O(|B_d|)` via combinatoric
flip-set enumeration; well under `O(N)` for `d ≪ n`.

For very small d (≤ 7) and large n this is the only feasible enumeration —
brute-force scanning all `2^n` states is `O(N)` per recenter.
"""
function enumerate_hamming_ball(center::Int, radius::Int, n_qubits::Int)::Vector{Int}
    out = Vector{Int}(undef, 0)
    sizehint!(out, sum(binomial(n_qubits, k) for k in 0:radius))
    enumerate_hamming_ball!(out, center, radius, n_qubits)
end

"""
    enumerate_hamming_ball!(out::Vector{Int}, center, radius, n_qubits) -> out

In-place version: writes the ball into `out` (resized as needed) and returns it.
Saves the per-call `Vector{Int}` allocation when the same buffer is reused
across many recenters (e.g. P2 walker each step).

`out` is `empty!`'d before writing. Sorted ascending. Returns `out`.
"""
function enumerate_hamming_ball!(out::Vector{Int}, center::Int, radius::Int,
                                   n_qubits::Int)::Vector{Int}
    radius >= 0 || throw(ArgumentError("radius must be ≥ 0, got $radius"))
    radius <= n_qubits || throw(ArgumentError(
        "radius=$radius must be ≤ n_qubits=$n_qubits"))
    N = 1 << n_qubits
    0 <= center < N || throw(ArgumentError("center=$center out of [0, $N)"))

    expected = sum(binomial(n_qubits, k) for k in 0:radius)
    empty!(out)
    sizehint!(out, expected)
    push!(out, center)               # distance 0

    # Enumerate k-bit flip masks for k = 1, …, radius via a direct combinations
    # iterator (avoids pulling in Combinatorics as a hard dep). For each k we
    # walk strictly-increasing bit positions [b_1 < b_2 < … < b_k] in
    # {0, …, n_qubits-1} via a co-lex enumeration.
    bits = Vector{Int}(undef, radius)
    for k in 1:radius
        for i in 1:k
            bits[i] = i - 1                        # initial: 0, 1, …, k-1
        end
        while true
            mask = 0
            @inbounds for i in 1:k
                mask |= (1 << bits[i])
            end
            push!(out, center ⊻ mask)
            # Advance: find rightmost bits[i] that can grow
            i = k
            while i >= 1 && bits[i] == n_qubits - (k - i) - 1
                i -= 1
            end
            i == 0 && break
            bits[i] += 1
            for j in (i + 1):k
                bits[j] = bits[j - 1] + 1
            end
        end
    end
    sort!(out)
    out
end

#==============================================================================#
# SequentialHammingBallAA struct
#==============================================================================#

"""
    SequentialHammingBallAA

State container for one P2 HBAA chain. Mutable: walker / cache / trajectory all
update in place per `sequential_hb_step!` call.

# Immutable config
- `n_qubits::Int`, `N::Int`
- `Ez::Vector{Float64}`: full landscape (length N)
- `threshold::Float64`: oracle threshold (Ez[i+1] ≤ threshold ⇔ marked)
- `radius::Int`: Hamming-ball radius d
- `z0_init::Int`: chain initial center (uniform random per spec; caller's choice)
- `ball_size::Int`: |B_d|, constant

# Mutable walker state
- `center::Int`: current walker position (= last X_t when walker enabled)
- `ball_indices::Vector{Int}`: current ball, 0-indexed, sorted
- `ball_marked::Vector{Int}`: ball ∩ S (subset of ball_indices)
- `M_d_true::Int`: `length(ball_marked)` — true count (cheating, drives sampling)
- `M_d_hat::Union{Int, Nothing}`: PE estimate of M_d_true; `nothing` when stale
- `P_match::Float64`: `sin²((2 hat_k_star + 1) θ_TRUE)` — physical hit probability

# PE counting amplification
Single attempt per stage (Gao 2022 default, success ≥ 81%). No median
amplification.
- `hat_k_star::Int`: algorithm's chosen Grover iteration count from M̂

# Trajectory
- `samples::Vector{Int}`: X_t time series (per step)
- `centers::Vector{Int}`: center_t time series (per step, value before update)
- `oracle_used::Vector{Int}`: cumulative oracle calls (per chain event:
  counting + Grover, in order)
- `counting_events::Vector{Int}`: step index at which each counting fired
- `counting_oracle_charge::Vector{Int}`: oracle calls per counting attempt
- `M_d_hat_history::Vector{Int}`: M̂ at each counting event
- `first_hit_oracle::Union{Int, Nothing}`: cumulative oracle when first marked
  X_t was sampled; `nothing` if no hit yet

# Cheating-simulator note
The struct knows `M_d_true` because the simulator enumerates the ball and
filters by Ez. The algorithm only knows `M_d_hat` (charged via PE counting).
Sampling at Step 2 uses TRUE θ (physics-honest); the algorithm's belief enters
only via `hat_k_star` (suboptimality cost when M̂ ≠ M_true).
"""
mutable struct SequentialHammingBallAA
    # immutable
    n_qubits::Int
    N::Int
    Ez::Vector{Float64}
    threshold::Float64
    radius::Int
    z0_init::Int
    ball_size::Int

    # walker state
    center::Int
    ball_indices::Vector{Int}
    ball_marked::Vector{Int}
    ball_unmarked::Vector{Int}
    M_d_true::Int
    M_d_hat::Union{Int, Nothing}
    P_match::Float64
    hat_k_star::Int

    # trajectory
    samples::Vector{Int}
    centers::Vector{Int}
    oracle_used::Vector{Int}              # cumulative total = grover + classical + counting
    oracle_grover::Vector{Int}            # cumulative quantum Grover/AA iteration phase oracle
    oracle_classical::Vector{Int}         # cumulative classical E(z) lookup (marked-check + ball-uniform eval)
    counting_events::Vector{Int}
    counting_oracle_charge::Vector{Int}
    M_d_hat_history::Vector{Int}
    first_hit_oracle::Union{Int, Nothing}

    rng::AbstractRNG
end

"""
    SequentialHammingBallAA(n_qubits, Ez, threshold, radius; kwargs...)

Construct a fresh P2 chain at initial center `z0_init`. Ball is enumerated
once at construction; re-enumerated per `sequential_hb_step!` whenever the
walker recentered.

# Required
- `n_qubits::Int`, `Ez::Vector{Float64}`, `threshold::Real`, `radius::Int`

# Keywords
- `z0_init::Int`: initial center; default uniform random in `[0, N)` from `rng`.
- `rng::AbstractRNG`
"""
function SequentialHammingBallAA(
    n_qubits::Int,
    Ez::Vector{Float64},
    threshold::Real,
    radius::Int;
    z0_init::Union{Int, Nothing} = nothing,
    rng::AbstractRNG = default_rng(),
)
    N = 1 << n_qubits
    length(Ez) == N || throw(DimensionMismatch(
        "Ez length $(length(Ez)) != 2^$n_qubits = $N"))
    0 <= radius <= n_qubits || throw(ArgumentError(
        "radius must be in [0, $n_qubits], got $radius"))

    thr = Float64(threshold)
    z0 = isnothing(z0_init) ? rand(rng, 0:(N - 1)) : z0_init
    0 <= z0 < N || throw(ArgumentError("z0_init=$z0 out of [0, $N)"))

    ball_size = sum(binomial(n_qubits, k) for k in 0:radius)
    ball_indices = enumerate_hamming_ball(z0, radius, n_qubits)
    ball_marked, ball_unmarked = _split_ball(ball_indices, Ez, thr)
    M_d_true = length(ball_marked)

    sha = SequentialHammingBallAA(
        n_qubits, N, copy(Ez), thr, radius, z0,
        ball_size,
        z0,                        # center starts at z0_init
        ball_indices, ball_marked, ball_unmarked,
        M_d_true, nothing,
        0.0, 0,
        Int[], Int[],
        Int[0],                    # oracle_used starts at 0 (sentinel)
        Int[0],                    # oracle_grover starts at 0 (sentinel)
        Int[0],                    # oracle_classical starts at 0 (sentinel)
        Int[], Int[], Int[],
        nothing,
        rng,
    )
    sha
end

# Walks `ball_indices` once to bucket into marked/unmarked. O(|B_d|).
function _split_ball(ball_indices::Vector{Int}, Ez::Vector{Float64}, thr::Float64)
    marked   = Int[]
    unmarked = Int[]
    sizehint!(marked,   max(1, length(ball_indices) ÷ 8))
    sizehint!(unmarked, length(ball_indices))
    @inbounds for z in ball_indices
        if Ez[z + 1] <= thr
            push!(marked, z)
        else
            push!(unmarked, z)
        end
    end
    marked, unmarked
end

#==============================================================================#
# Internal: rebuild ball state after walker recentering
#==============================================================================#

"""
    recompute_ball_state!(sha::SequentialHammingBallAA)

Re-enumerate the ball + re-split marked/unmarked at the current `center`.
Wall ~`O(|B_d|)` (cheating bookkeeping); paper budget unchanged
(no oracle calls).

Also invalidates the PE-counting cache (sets `M_d_hat = nothing`) so the next
`sequential_hb_step!` will trigger a fresh count.
"""
function recompute_ball_state!(sha::SequentialHammingBallAA)
    enumerate_hamming_ball!(sha.ball_indices, sha.center, sha.radius, sha.n_qubits)
    # Resize marked/unmarked buffers in place (reuse Vector{Int} between steps).
    empty!(sha.ball_marked); empty!(sha.ball_unmarked)
    sizehint!(sha.ball_marked,   max(1, length(sha.ball_indices) ÷ 8))
    sizehint!(sha.ball_unmarked, length(sha.ball_indices))
    @inbounds for z in sha.ball_indices
        if sha.Ez[z + 1] <= sha.threshold
            push!(sha.ball_marked, z)
        else
            push!(sha.ball_unmarked, z)
        end
    end
    sha.M_d_true = length(sha.ball_marked)
    sha.M_d_hat = nothing
    return sha
end

#==============================================================================#
# Mixture sampler (one shot)
#==============================================================================#

"""
    analytic_sample_one(ball_indices, ball_marked, ball_unmarked, P_match, rng) -> Int

Sample one outcome from the Grover-amplified ball mixture: with probability
`P_match` pick uniformly from `ball_marked`, otherwise uniformly from
`ball_unmarked`.

`P_match` is the *physical* hit probability `sin²((2 k̂* + 1) θ_TRUE)`,
distinct from the algorithm's expected probability when M̂ ≠ M_true.
"""
function analytic_sample_one(
    ball_indices::Vector{Int},
    ball_marked::Vector{Int},
    ball_unmarked::Vector{Int},
    P_match::Float64,
    rng::AbstractRNG,
)::Int
    n_marked = length(ball_marked)
    n_unmarked = length(ball_unmarked)
    if n_marked == 0
        # Degenerate: ball has no solutions → uniform random over ball
        return ball_indices[rand(rng, 1:length(ball_indices))]
    elseif n_unmarked == 0
        # All marked → uniform random over marked (P_match irrelevant)
        return ball_marked[rand(rng, 1:n_marked)]
    elseif rand(rng) < P_match
        return ball_marked[rand(rng, 1:n_marked)]
    else
        return ball_unmarked[rand(rng, 1:n_unmarked)]
    end
end

#==============================================================================#
# One step of the chain (counting → Grover shot → walker update)
#==============================================================================#

"""
    sequential_hb_step!(sha) -> NamedTuple{(:x, :energy, :is_hit, :recentered)}

Run one chain step. Mutates the trajectory + walker state.

Step structure:
1. **Counting** (when cache stale): one or two QPE attempts to estimate
   `M_d_hat`; oracle charged as `2^p − 1` per attempt.
2. **Grover shot with retry-until-marked**: when `M_d_hat > 0`, run a full
   Grover sequence (`hat_k_star` iterations + measurement); if outcome is
   unmarked, the entire sequence is rerun. Each failed attempt still
   contributes `max(1, hat_k_star)` oracle calls. The chain only records
   the final marked outcome. When `M_d_hat == 0` the shot degenerates to
   a single ball-uniform sample with 1 oracle (verify only).
3. **Walker always-update**: if `x ≠ center`, recenter and rebuild the
   ball.

Returns:
- `x::Int`: measurement outcome (0-indexed bit string)
- `is_hit::Bool`: `Ez[x+1] ≤ threshold` — note: under retry-until-marked
  semantics, this is essentially always `true` whenever `M_d_hat > 0` and
  `ball_marked` is non-empty.
- `recentered::Bool`: whether the walker moved this step
"""
function sequential_hb_step!(sha::SequentialHammingBallAA;
                              T_max_budget::Int = typemax(Int),
                              channel::Union{Nothing, PauliNoiseChannel} = nothing,
                              )::NamedTuple
    # === Step 1: PE counting if cache stale (walker recentering invalidates) ===
    if sha.M_d_hat === nothing
        # Cheating: simulator computes a_true from M_d_true / |B_d|
        a_true = sha.M_d_true / sha.ball_size

        # Bootstrap counting at Gao default p_init for this fresh ball.
        # Counting oracle is charged to a separate accounting bucket, not
        # grover/classical: keep oracle_grover/oracle_classical flat at this
        # event so per-event diff in chain runner cleanly attributes the
        # delta to counting (via counting_oracle_charge vector).
        p_init = gao_default_p(sha.ball_size)
        qc_init = QuantumCountingPE(p_init, sha.ball_size)
        boot = quantum_counting_attempt(qc_init, a_true, sha.rng)
        push!(sha.counting_oracle_charge, boot.oracle_cost)
        push!(sha.counting_events, length(sha.samples) + 1)
        push!(sha.M_d_hat_history, boot.M_hat)
        push!(sha.oracle_used, last(sha.oracle_used) + boot.oracle_cost)
        push!(sha.oracle_grover, last(sha.oracle_grover))      # flat (counting only)
        push!(sha.oracle_classical, last(sha.oracle_classical))

        # Adaptive p* from bootstrap
        p_eff = adaptive_counting_p(sha.ball_size, boot.M_hat)
        qc_main = QuantumCountingPE(p_eff, sha.ball_size)
        main = quantum_counting_attempt(qc_main, a_true, sha.rng)
        push!(sha.counting_oracle_charge, main.oracle_cost)
        push!(sha.counting_events, length(sha.samples) + 1)
        push!(sha.M_d_hat_history, main.M_hat)
        push!(sha.oracle_used, last(sha.oracle_used) + main.oracle_cost)
        push!(sha.oracle_grover, last(sha.oracle_grover))      # flat (counting only)
        push!(sha.oracle_classical, last(sha.oracle_classical))

        sha.M_d_hat = main.M_hat

        # Update hat_k_star + P_match (use TRUE θ for physical sampling)
        if sha.M_d_hat == 0
            sha.hat_k_star = 0
            sha.P_match = 0.0
        else
            a_hat = sha.M_d_hat / sha.ball_size
            theta_hat = asin(sqrt(clamp(a_hat, 0.0, 1.0)))
            sha.hat_k_star = max(0, round(Int, π / (4 * theta_hat) - 0.5))
            theta_true = asin(sqrt(clamp(a_true, 0.0, 1.0)))
            sha.P_match = sin((2 * sha.hat_k_star + 1) * theta_true)^2
        end
    end

    # === Step 2: Grover shot with retry-until-marked ===
    # Standard Grover semantics: when the algorithm believes there are marked
    # states in the ball (M_d_hat > 0), each shot is checked; if measurement
    # lands on an unmarked state, the entire Grover sequence is rerun and the
    # oracle cost is paid again (geometric until success). Only the final
    # marked outcome is recorded as `x`.
    #
    # Oracle accounting (1 oracle = 1 E(z) query, per DESIGN §6.5):
    #   - max(1, hat_k_star) phase oracle calls in the Grover iterations
    #   - +1 oracle for the post-measurement marked-check `Ez[x+1] ≤ threshold`
    #     (this classical lookup is itself an E query and must be charged
    #     against the budget, otherwise Grover-family methods virtually
    #     undercount measurement cost vs Sparse-RS / Classical-HB which
    #     charge 1 oracle per propose+eval step)
    # Total per attempt = max(1, hat_k_star) + 1.
    # All three branches below cache the energy float `energy_x` on the
    # single Ez access that corresponds to the marked-check oracle charge,
    # then derive `is_hit` from it.  Step 3 reuses these cached values
    # instead of re-accessing Ez, so the simulator's actual Ez accesses
    # match the per-step oracle cost charged here (no hidden extra reads).
    if sha.M_d_hat == 0
        # Algorithm believes no marked → degenerate to ball-uniform sample.
        # 1 oracle = 1 classical E lookup (verify x ∈ S), 0 quantum.
        x = sha.ball_indices[rand(sha.rng, 1:length(sha.ball_indices))]
        push!(sha.oracle_grover, last(sha.oracle_grover))
        push!(sha.oracle_classical, last(sha.oracle_classical) + 1)
        push!(sha.oracle_used, last(sha.oracle_used) + 1)
        energy_x = sha.Ez[x + 1]
        is_hit = energy_x <= sha.threshold
    elseif isempty(sha.ball_marked)
        # M_d_hat > 0 but truth says ball has no marked: estimate errored.
        # Cannot retry-until-marked (would loop forever). One ball-uniform
        # shot charged at the algorithm's intended cost: max(1, k*) quantum
        # Grover iterations + 1 classical marked-check.
        x = sha.ball_indices[rand(sha.rng, 1:length(sha.ball_indices))]
        k_iter = max(1, sha.hat_k_star)
        push!(sha.oracle_grover, last(sha.oracle_grover) + k_iter)
        push!(sha.oracle_classical, last(sha.oracle_classical) + 1)
        push!(sha.oracle_used, last(sha.oracle_used) + k_iter + 1)
        energy_x = sha.Ez[x + 1]
        is_hit = energy_x <= sha.threshold
    else
        # Retry until marked. Each attempt = max(1, hat_k_star) quantum
        # Grover iterations + 1 classical marked-check (1 oracle = 1 E(z)
        # query, per DESIGN §6.5).
        k_iter = max(1, sha.hat_k_star)
        attempts = 0
        x = -1
        energy_x = NaN
        is_hit = false
        # Pre-step oracle_used baseline. Inside the retry loop the oracle vectors
        # are NOT yet pushed (push happens after break), so this stays constant.
        budget_remaining = T_max_budget - last(sha.oracle_used)
        # State-vector AA backend lazily built once per ball when channel is
        # active. Must rebuild whenever walker recenters (ball changes); this
        # function is called per-step so a fresh local cache is correct.
        aa_noisy = nothing
        while true
            attempts += 1
            if channel === nothing
                x_cand = analytic_sample_one(sha.ball_indices, sha.ball_marked,
                                              sha.ball_unmarked, sha.P_match, sha.rng)
            else
                # State-vector MCWF noisy AA. Build the AA backend once for
                # this step (same ball / same prepare_args across retries).
                # Each retry rebuilds the state from scratch (prep + Q^k + noise),
                # matching the physical "the previous measurement collapsed
                # the state, so the next attempt starts from |0⟩ and re-preps".
                if aa_noisy === nothing
                    aa_noisy = AmplitudeAmplification(
                        sha.n_qubits, sha.Ez, sha.threshold;
                        prepare! = prepare_hamming_ball!,
                        prepare_args = (sha.center, sha.radius, sha.n_qubits),
                        mode = :state_vector,
                        backend = :cpu,
                        rng = sha.rng,
                    )
                end
                state = noisy_aa_search(aa_noisy, channel; iterations = k_iter)
                x_cand = sample(state, 1; rng = sha.rng)[1]
            end
            e_cand = sha.Ez[x_cand + 1]                     # classical marked-check
            if e_cand <= sha.threshold
                x = x_cand
                energy_x = e_cand
                is_hit = true
                break
            end
            # Retry-loop budget cap (lock 2026-04-29 v3): if cumulative cost
            # of `attempts` attempts has met/exceeded the per-step budget,
            # break with the last unmarked candidate. Pre-fix HBAA chains hit
            # 10000 × k_iter oracles in single step (cum_oracle up to 1M for
            # ImageNet n=19); this caps per-step overshoot to ≤ k_iter + 1.
            if attempts * (k_iter + 1) >= budget_remaining
                x = x_cand
                energy_x = e_cand
                is_hit = false
                break
            end
            # Safety cap: if P_match is pathologically low (e.g. simulator
            # estimate disagrees with truth), abort after MAX_RETRIES and
            # accept the last unmarked sample so the chain can advance.
            if attempts >= 10_000
                x = x_cand
                energy_x = e_cand
                is_hit = false
                break
            end
        end
        push!(sha.oracle_grover, last(sha.oracle_grover) + attempts * k_iter)
        push!(sha.oracle_classical, last(sha.oracle_classical) + attempts)
        push!(sha.oracle_used, last(sha.oracle_used) + attempts * (k_iter + 1))
    end

    # === Step 3: record + first-hit + walker update ===
    push!(sha.samples, x)
    push!(sha.centers, sha.center)        # record center *before* update

    if is_hit && sha.first_hit_oracle === nothing
        sha.first_hit_oracle = last(sha.oracle_used)
    end

    recentered = false
    if x != sha.center
        sha.center = x
        recompute_ball_state!(sha)
        recentered = true
    end

    return (; x = x, energy = energy_x, is_hit = is_hit, recentered = recentered)
end

#==============================================================================#
# Top-level chain runner
#==============================================================================#

"""
    run_sequential_hbaa!(sha; budget) -> SequentialHammingBallAA

Run `sequential_hb_step!` until cumulative oracle ≥ `budget`. Stops *after*
the step that crosses the budget (does not pre-truncate based on per-step
oracle estimate, since counting cost is data-dependent).

# Returns
The same `sha` struct, with full trajectory accessible in
`sha.samples` / `sha.oracle_used` / `sha.first_hit_oracle` / etc.
"""
function run_sequential_hbaa!(sha::SequentialHammingBallAA; budget::Int,
                               channel::Union{Nothing, PauliNoiseChannel} = nothing,
                               )::SequentialHammingBallAA
    budget > 0 || throw(ArgumentError("budget must be positive, got $budget"))
    while last(sha.oracle_used) < budget
        sequential_hb_step!(sha; T_max_budget = budget, channel = channel)
    end
    sha
end
