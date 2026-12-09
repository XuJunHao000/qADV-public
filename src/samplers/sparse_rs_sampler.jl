"""
Sparse-RS sampler for adversarial attack baselines.

Port of Croce et al. "Sparse-RS: a versatile framework for query-efficient
sparse black-box adversarial attacks" (AAAI 2022; arXiv:2006.12834,
https://github.com/fra31/sparse-rs).

`SparseRSSampler` is the only Sparse-RS variant in qADV — paper-
faithful single-pixel L0 attack per Croce 2022 §4 verbatim. At each step it
picks a new pixel position uniformly from the H·W − 1 positions excluding
the current pixel, picks a new colour uniformly from the 2^c corners of
the RGB cube, and proposes the encoded state z' = (colour << n_position_bits)
| position. Greedy accept-if-improved (paper default; no Metropolis variant).

Per DESIGN §2.3 + §3.3.3, the production setting locks RGB 1-1-1 so the
8 colour corners exactly match Croce's Δ ∼ U({0,1}^c) sampling distribution.
The classical baseline thus shares the same quantised state space `{0,1}^n`
as the quantum methods (HBAA / Grover / GAS / Classical Hamming-ball), so
AF numerator and denominator both live on the `2^n` lattice.

Exposes `run_chain!(sampler, initial_state, n_steps; solution_set)` with the
standard `SamplerResult` shape used by the rest of qADV.
"""

using Random


# =============================================================================
# Sparse-RS schedule
# =============================================================================

"""
    sparse_rs_p_schedule(it, p_init, n_steps; rescale=true) -> Float64

Step-wise halving schedule for the Sparse-RS mutation fraction pₜ.

Matches the `p_selection` function in `rs_attacks.py` (L0 branch) of the
reference implementation. `it` is 1-indexed (matches Julia convention).

When `rescale=true`, iteration counts are normalised to the reference 10000-
query budget (`it_eff = it * 10000 / n_steps`). This is the paper's default
behaviour — it keeps the schedule shape consistent across different total
budgets `n_steps`. Turn it off to use raw `it` thresholds.

# Arguments
- `it`: current iteration (1-indexed)
- `p_init`: initial pₜ (paper default 0.8)
- `n_steps`: total budget, used only for rescaling
- `rescale`: whether to rescale to the 10000-iteration reference schedule
"""
function sparse_rs_p_schedule(
    it::Integer,
    p_init::Real,
    n_steps::Integer;
    rescale::Bool = true
)::Float64
    it_eff = rescale ? (Float64(it) * 10000.0 / Float64(n_steps)) : Float64(it)

    if it_eff <= 0.0
        return Float64(p_init)
    elseif it_eff <= 50.0
        return Float64(p_init) / 2
    elseif it_eff <= 200.0
        return Float64(p_init) / 4
    elseif it_eff <= 500.0
        return Float64(p_init) / 5
    elseif it_eff <= 1000.0
        return Float64(p_init) / 6
    elseif it_eff <= 2000.0
        return Float64(p_init) / 8
    elseif it_eff <= 4000.0
        return Float64(p_init) / 10
    elseif it_eff <= 6000.0
        return Float64(p_init) / 12
    elseif it_eff <= 8000.0
        return Float64(p_init) / 15
    else
        return Float64(p_init) / 20
    end
end


# =============================================================================
# SparseRSSampler (primary)
# =============================================================================

"""
    SparseRSSampler

Sparse-RS in the n-bit encoded state space — paper-faithful single-pixel L0
attack per Croce 2022 §4 verbatim:

> "M ⊂ U from Alg. 1 is initialized sampling uniformly k elements of U, while
>  Δ ∼ U({0,1}^{k×c}), that is random values in {0,1} (every perturbed pixel
>  gets one of the corners of the color cube [0,1]^c). Then, at the i-th
>  iteration, we randomly select A ⊂ M and B ⊂ U \\\\ M, with |A| = |B| = α(i)·k,
>  and create M' = (M \\\\ A) ∪ B. Δ' is formed by sampling random values from
>  {0,1}^c for the elements in B, i.e. those which were not perturbed at the
>  previous iteration."

Single-pixel k=1 specialisation: each step picks a new position p' uniformly
from the H·W positions excluding the current pixel (B ⊂ U \\\\ {p*}), and a
new colour c' uniformly from the 2^c corners of the RGB cube ({0,1}^c).
z' = encode(p', c') with `z = (color << n_position_bits) | position`
(matches `ez_landscape.py::decode_state` and DESIGN §3.3.3 RGB111 production
main).

Schedule: pₜ via `sparse_rs_p_schedule` (informational only at k=1; every
step always swaps exactly 1 pixel).

Acceptance: greedy accept-if-improved — keep the best-so-far state.
`samples[step]` is the current best, what the attack literature reports.
"""
mutable struct SparseRSSampler
    n_qubits::Int
    energy_func::Function
    p_init::Float64
    rescale_schedule::Bool
    n_pixels::Int                          # K (always positive). 1 = single, ≥2 = independent K-pixel, with pixel_layout=:correlated_2pixel ⇒ K=2 shared-colour
    pixel_layout::Symbol                   # :independent or :correlated_2pixel
    pos_bits_per_pixel::Int                # bits encoding ONE pixel's position
    color_bits_per_channel::Vector{Int}    # length C; sum = colour bits per pixel (or shared)
    rng::AbstractRNG
end

"""
Construct `SparseRSSampler`.

z layout depends on `pixel_layout`:

- `:independent` (K=1, 2, 3, …): K independent pixels, each pixel has
  `pos_bits_per_pixel` position bits + `sum(color_bits_per_channel)` colour
  bits, K slots concatenated. Constraint:
  `(pos_bits_per_pixel + sum(color_bits_per_channel)) * K == n_qubits`.
- `:correlated_2pixel` (K=2 shared colour, per DESIGN §3.6): two pixel
  positions concatenated + ONE shared colour. Constraint:
  `2 * pos_bits_per_pixel + sum(color_bits_per_channel) == n_qubits`,
  with `n_pixels == 2`.

Per-step propose follows paper Sparse-RS (Croce 2022 §4) adapted to the
single-pixel encoding (DESIGN §2.3):
  m_t = max(round(p_t × n_pixels), 1)
slots are drawn uniformly without replacement; each chosen slot's
(position, colour) is rewritten:
  - position: uniform on {0..2^pos_bits-1} \\ {current pos at this slot}
  - colour: uniform on {0..2^color_bits-1} (cube corners)
For `:correlated_2pixel`, m_t selects which position slots are rewritten;
the shared colour is independently re-drawn uniformly each step.
"""
function SparseRSSampler(
    n_qubits::Integer,
    energy_func::Function;
    p_init::Real = 0.3,
    rescale_schedule::Bool = true,
    n_pixels::Integer,
    pixel_layout::Symbol = :independent,
    n_position_bits::Integer,            # bits encoding ONE pixel's position (per slot)
    color_bits_per_channel::AbstractVector{<:Integer},
    seed::Integer = 42
)
    pixel_layout in (:independent, :correlated_2pixel) || throw(ArgumentError(
        "pixel_layout must be :independent or :correlated_2pixel, got $pixel_layout"))
    n_pixels >= 1 || throw(ArgumentError("n_pixels ($n_pixels) must be ≥ 1"))
    n_position_bits > 0 || throw(ArgumentError(
        "n_position_bits ($n_position_bits) must be > 0"))
    length(color_bits_per_channel) > 0 || throw(ArgumentError(
        "color_bits_per_channel must be non-empty"))
    all(>(0), color_bits_per_channel) || throw(ArgumentError(
        "all color_bits_per_channel entries must be > 0"))
    n_color = sum(color_bits_per_channel)
    bits_per_pixel = Int(n_position_bits) + Int(n_color)
    if pixel_layout === :independent
        bits_per_pixel * Int(n_pixels) == Int(n_qubits) || throw(ArgumentError(
            "[independent] (n_position_bits + sum(color)) * n_pixels = " *
            "($n_position_bits + $n_color) * $n_pixels = $(bits_per_pixel * n_pixels) " *
            "≠ n_qubits ($n_qubits)"))
    else  # :correlated_2pixel
        n_pixels == 2 || throw(ArgumentError(
            "pixel_layout=:correlated_2pixel requires n_pixels == 2 (got $n_pixels)"))
        2 * Int(n_position_bits) + Int(n_color) == Int(n_qubits) || throw(ArgumentError(
            "[correlated_2pixel] 2 * n_position_bits + sum(color) = " *
            "2 * $n_position_bits + $n_color = $(2*n_position_bits + n_color) " *
            "≠ n_qubits ($n_qubits)"))
    end
    (1 << Int(n_position_bits)) >= 2 || throw(ArgumentError(
        "need ≥ 2 positions per slot"))
    SparseRSSampler(
        Int(n_qubits),
        energy_func,
        Float64(p_init),
        rescale_schedule,
        Int(n_pixels),
        pixel_layout,
        Int(n_position_bits),
        collect(Int, color_bits_per_channel),
        MersenneTwister(seed)
    )
end


"""
    propose(sampler::SparseRSSampler, current_state, m_t) -> proposed_state

Paper-faithful Sparse-RS propose adapted to the (position, colour) encoding
(DESIGN §2.3 + §3.6). `m_t` is the number of pixel slots to swap, computed
by the chain runner from `sparse_rs_p_schedule`:

    m_t = max(round(p_t * n_pixels), 1)

Behaviour by `pixel_layout`:
- `:independent`: pick `m_t` distinct slots from `1:n_pixels`, rewrite each
  chosen slot's (position, colour). Other slots untouched.
- `:correlated_2pixel`: pick `m_t` ∈ {1, 2} distinct position slots, rewrite
  each chosen position. Shared colour is re-drawn independently every step.

Per-slot rewrite:
  - position p' uniform on `0..2^pos_bits-1` excluding the old position at this slot
  - colour c' uniform on `0..2^color_bits-1` (cube corners)
"""
function propose(
    sampler::SparseRSSampler,
    current_state::Integer,
    m_t::Integer
)::Int
    if sampler.pixel_layout === :independent
        return _propose_independent(sampler, current_state, Int(m_t))
    else  # :correlated_2pixel
        return _propose_correlated_2pixel(sampler, current_state, Int(m_t))
    end
end


"""
    _propose_independent(sampler, current_state, m_t) -> proposed_state

K independent pixels concatenated. Each slot occupies
`bits_per_pixel = pos_bits_per_pixel + sum(color_bits_per_channel)` bits.
Slot k's bits live in `[k*bits_per_pixel, (k+1)*bits_per_pixel)`, LSB-first.

Within one slot:
  bits [0, pos_bits)               = position
  bits [pos_bits, bits_per_pixel)  = colour

Rewrites `m_t` randomly chosen slots (uniform without replacement); other
slots retain their bits.
"""
function _propose_independent(
    sampler::SparseRSSampler,
    current_state::Integer,
    m_t::Int
)::Int
    n_pixels = sampler.n_pixels
    n_pos = sampler.pos_bits_per_pixel
    n_color = sum(sampler.color_bits_per_channel)
    bits_per_pixel = n_pos + n_color
    n_positions = 1 << n_pos
    n_colors = 1 << n_color
    pos_mask = (1 << n_pos) - 1
    pixel_mask = (1 << bits_per_pixel) - 1

    z = Int(current_state)
    m_eff = min(m_t, n_pixels)

    # Pick m_eff distinct slots (uniform without replacement, paper Sparse-RS).
    slots = randperm(sampler.rng, n_pixels)[1:m_eff]

    for slot in slots
        shift = (slot - 1) * bits_per_pixel
        old_slot = (z >> shift) & pixel_mask
        old_pos = old_slot & pos_mask

        # New position uniform on its range, excluding old_pos
        p_new = rand(sampler.rng, 0:(n_positions - 1))
        while p_new == old_pos
            p_new = rand(sampler.rng, 0:(n_positions - 1))
        end
        # New colour uniform on cube corners
        c_new = rand(sampler.rng, 0:(n_colors - 1))
        new_slot = p_new | (c_new << n_pos)

        # Splice new_slot into z at slot position.
        z = (z & ~(pixel_mask << shift)) | (new_slot << shift)
    end

    return z
end


"""
    _propose_correlated_2pixel(sampler, current_state, m_t) -> proposed_state

K=2 shared-colour layout (DESIGN §3.6):

    z = pos1 | (pos2 << pos_bits) | (shared_color << (2 * pos_bits))

`m_t` ∈ {1, 2} controls how many position slots are swapped. Shared colour
is re-drawn uniformly every step (paper §4 verbatim "Δ' is formed by sampling
random values from {0,1}^c" — when at least one pixel slot is swapped-in,
that swap-in pixel needs a fresh colour; with shared colour this is a single
global colour redraw).
"""
function _propose_correlated_2pixel(
    sampler::SparseRSSampler,
    current_state::Integer,
    m_t::Int
)::Int
    n_pos = sampler.pos_bits_per_pixel
    n_color = sum(sampler.color_bits_per_channel)
    n_positions = 1 << n_pos
    n_colors = 1 << n_color
    pos_mask = (1 << n_pos) - 1

    z = Int(current_state)
    pos1_old = z & pos_mask
    pos2_old = (z >> n_pos) & pos_mask

    m_eff = clamp(m_t, 1, 2)
    slots = randperm(sampler.rng, 2)[1:m_eff]

    pos1_new = pos1_old
    pos2_new = pos2_old
    for slot in slots
        old_p = (slot == 1) ? pos1_old : pos2_old
        p_new = rand(sampler.rng, 0:(n_positions - 1))
        while p_new == old_p
            p_new = rand(sampler.rng, 0:(n_positions - 1))
        end
        if slot == 1
            pos1_new = p_new
        else
            pos2_new = p_new
        end
    end

    # Shared colour redrawn uniformly every step.
    c_new = rand(sampler.rng, 0:(n_colors - 1))

    return pos1_new | (pos2_new << n_pos) | (c_new << (2 * n_pos))
end


"""
    run_chain!(sampler::SparseRSSampler, initial_state, n_steps; solution_set=nothing)
        -> SamplerResult

Run a Sparse-RS encoding-space chain.

# Arguments
- `sampler`: `SparseRSSampler` instance
- `initial_state`: starting state (Int)
- `n_steps`: number of proposal iterations
- `solution_set`: optional `Set{Int}` for first-hit detection

# Returns
`SamplerResult`. `samples[step]` is the current-best state (greedy semantics).

Every proposal is recorded in `proposals` so that Post-hit Discovery Rate and
other mechanistic metrics keep working. `accept_rate` = fraction of iterations
whose proposal strictly improved the best-so-far energy.
"""
function run_chain!(
    sampler::SparseRSSampler,
    initial_state::Integer,
    n_steps::Integer;
    solution_set::Union{Set{Int}, Nothing} = nothing,
    n_distinct_hits_target::Integer = typemax(Int)
)::SamplerResult
    samples = Int[]
    proposals = ProposalInfo[]

    best_state = Int(initial_state)
    best_energy = sampler.energy_func(best_state)

    accept_count = 0
    first_hit_index = nothing

    sizehint!(samples, n_steps)
    sizehint!(proposals, n_steps)

    # Distinct-hit early stop (lock 2026-05-01 v2): only when caller passes
    # n_distinct_hits_target explicitly. Default typemax(Int) → no early stop.
    # Removed default `min(target, |S|)` cap — broke noiseless production by
    # capping chain at M_total on small-M cells.
    distinct_hits = Set{Int}()
    target_distinct = Int(n_distinct_hits_target)

    for step in 1:n_steps
        # Schedule -> m_t (number of pixel slots to swap, paper formula
        # m_t = max(round(p_t * K), 1) where K = n_pixels — NOT n_qubits)
        p_t = sparse_rs_p_schedule(step, sampler.p_init, n_steps;
                                   rescale=sampler.rescale_schedule)
        m_t = max(round(Int, p_t * sampler.n_pixels), 1)

        # Propose from best-so-far (Sparse-RS paper greedy semantics)
        proposed_state = propose(sampler, best_state, m_t)
        proposed_energy = sampler.energy_func(proposed_state)

        push!(proposals, ProposalInfo(best_state, proposed_state,
                                      best_energy, proposed_energy))

        # Greedy: replace best-so-far iff strictly improved
        if proposed_energy < best_energy
            best_state = proposed_state
            best_energy = proposed_energy
            accept_count += 1
        end
        push!(samples, best_state)

        if solution_set !== nothing
            if first_hit_index === nothing && best_state in solution_set
                first_hit_index = step
            end
            if proposed_state in solution_set
                push!(distinct_hits, proposed_state)
                if length(distinct_hits) >= target_distinct
                    break
                end
            end
        end
    end

    n_actual = length(proposals)
    accept_rate = n_actual > 0 ? accept_count / n_actual : 0.0
    return SamplerResult(samples, accept_rate, proposals, first_hit_index)
end