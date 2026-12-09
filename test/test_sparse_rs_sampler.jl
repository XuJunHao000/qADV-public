"""
Tests for the Sparse-RS encoding-space sampler.

Covers:
  1. Schedule shape: pₜ follows the step-wise halving pattern from
     `rs_attacks.py` (L0 branch), both with and without rescaling.
  2. Greedy acceptance: current-best energy is monotonic non-increasing on a
     toy landscape (this is the defining invariant of Sparse-RS).
  3. Greedy non-regression on a δ-function barrier: even when Sparse-RS
     cannot find the single-point optimum, the best-so-far energy never
     increases.
  4. `:paper_pixel` constructor validation: invalid configurations raise
     ArgumentError; valid configurations are accepted.
  5. `:paper_pixel` propose mechanics: position bits always change, colour
     bits arbitrary, encode/decode round-trip preserved.
  6. `:paper_pixel` propose distribution: position uniform on U \\\\ {p*},
     colour uniform on the 2^n_colour corners (chi-squared sanity).
  7. `:paper_pixel` reproducibility: same seed + same energy → identical chain.
  8. `:paper_pixel` greedy monotonicity on a paper-faithful pixel landscape.
  9. `:paper_pixel` paper-§4 invariant trace: every chain step satisfies
     B ⊂ U \\\\ M (strict position change) on the algorithmic level.
"""

using Test
using Random
using Statistics
using qADV


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

"""
Simple parabolic energy centred at `target`: E(z) = Hamming(z, target).
This is smooth enough that greedy descent must strictly improve over time.
"""
function make_hamming_energy(target::Int, n::Int)
    return z -> Float64(count_ones((z ⊻ target) & ((1 << n) - 1)))
end


"""
Decode a `:paper_pixel`-style state into (position, colour) using the
sampler-internal layout: low n_pos bits = position, high bits = colour.
"""
function decode_paper_pixel(z::Integer, n_position_bits::Int, n_color_total::Int)
    pos_mask = (1 << n_position_bits) - 1
    p = Int(z) & pos_mask
    c = (Int(z) >> n_position_bits) & ((1 << n_color_total) - 1)
    return p, c
end


"""
Encode (position, colour) → state with the sampler-internal layout.
"""
function encode_paper_pixel(p::Integer, c::Integer, n_position_bits::Int)
    return Int(p) | (Int(c) << n_position_bits)
end


"""
Toy paper-faithful landscape: E(z) = ‖position(z) − target_pos‖₁ +
‖colour(z) − target_color‖₁ (Manhattan over decoded coords). Smooth enough
that greedy paper_pixel descent must reach the optimum.
"""
function make_pixel_energy(n_position_bits::Integer,
                           color_bits_per_channel::AbstractVector{<:Integer},
                           target_p::Integer, target_c::Integer)
    n_color_total = sum(color_bits_per_channel)
    n_pos = Int(n_position_bits)
    target_p_i = Int(target_p)
    target_c_i = Int(target_c)
    return function(z::Integer)
        p, c = decode_paper_pixel(z, n_pos, n_color_total)
        Float64(abs(p - target_p_i) + abs(c - target_c_i))
    end
end


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

@testset "Sparse-RS sampler" begin

    # ----------------------------------------------------------------
    # 1. Schedule shape
    # ----------------------------------------------------------------
    @testset "pₜ schedule halving pattern" begin
        p0 = 0.8
        n_steps = 10_000  # matches the reference 10k schedule exactly

        # Raw schedule (rescale=false), iteration thresholds match rs_attacks.py
        @test sparse_rs_p_schedule(1, p0, n_steps; rescale=false) ≈ p0 / 2
        @test sparse_rs_p_schedule(50, p0, n_steps; rescale=false) ≈ p0 / 2
        @test sparse_rs_p_schedule(51, p0, n_steps; rescale=false) ≈ p0 / 4
        @test sparse_rs_p_schedule(200, p0, n_steps; rescale=false) ≈ p0 / 4
        @test sparse_rs_p_schedule(201, p0, n_steps; rescale=false) ≈ p0 / 5
        @test sparse_rs_p_schedule(501, p0, n_steps; rescale=false) ≈ p0 / 6
        @test sparse_rs_p_schedule(1001, p0, n_steps; rescale=false) ≈ p0 / 8
        @test sparse_rs_p_schedule(2001, p0, n_steps; rescale=false) ≈ p0 / 10
        @test sparse_rs_p_schedule(4001, p0, n_steps; rescale=false) ≈ p0 / 12
        @test sparse_rs_p_schedule(6001, p0, n_steps; rescale=false) ≈ p0 / 15
        @test sparse_rs_p_schedule(9000, p0, n_steps; rescale=false) ≈ p0 / 20

        # Schedule is monotone non-increasing
        vals = [sparse_rs_p_schedule(it, p0, n_steps; rescale=false)
                for it in 1:n_steps]
        @test all(vals[i+1] <= vals[i] for i in 1:(length(vals)-1))

        # Rescale: 500 iters on a 500-step budget should match iter 10000/10000 = 10000
        # effective, i.e. p0/20 (the tail bucket).
        @test sparse_rs_p_schedule(500, p0, 500; rescale=true) ≈ p0 / 20
    end

    # ----------------------------------------------------------------
    # 2. Greedy acceptance: best energy is monotone non-increasing
    # ----------------------------------------------------------------
    @testset "Greedy monotonicity + finds target (small landscape)" begin
        # Small enough that random integer-pixel proposals will hit the
        # target with high probability inside the budget. 7-bit layout:
        # 4-bit position (16 positions) × 3-bit colour (8 corners) = 128
        # states. T=400 is ~3× the state count, plenty for greedy + the
        # state-space coverage of paper-faithful single-pixel propose.
        n_pos = 4
        color_bits = [1, 1, 1]
        n = n_pos + sum(color_bits)
        target = Int(0b011_0101)   # any bit pattern in the 7-bit space
        E = make_hamming_energy(target, n)

        sampler = SparseRSSampler(n, E;
            n_pixels = 1,
            p_init = 0.5,
            n_position_bits = n_pos,
            color_bits_per_channel = color_bits,
            seed = 1234)
        result = run_chain!(sampler, 0, 400)

        best_energies = [E(s) for s in result.samples]
        # Best-so-far is monotone non-increasing under greedy semantics.
        @test all(best_energies[i+1] <= best_energies[i]
                  for i in 1:(length(best_energies)-1))
        # And given the small state space + budget, greedy should reach
        # the target.
        @test best_energies[end] == 0.0
        @test length(result.proposals) == 400
    end

    # ----------------------------------------------------------------
    # 3. Greedy non-regression on δ-function barrier
    # ----------------------------------------------------------------
    @testset "Greedy non-regression on barrier landscape" begin
        # 8-bit single-pixel-style layout: 5-bit position + 3-bit colour.
        n_pos = 5
        color_bits = [1, 1, 1]
        n = n_pos + sum(color_bits)
        # Only state 0 is favoured; paper-faithful single-pixel propose can
        # only reach state 0 by chance. We assert greedy mode never
        # regresses — not that it wins.
        barrier_E = z -> (z == 0 ? 0.0 : 20.0)
        sampler = SparseRSSampler(n, barrier_E;
            n_pixels = 1,
            p_init = 0.5,
            n_position_bits = n_pos,
            color_bits_per_channel = color_bits,
            seed = 7)
        result = run_chain!(sampler, (1 << n) - 1, 500)
        best_energies = [barrier_E(s) for s in result.samples]
        @test all(best_energies[i+1] <= best_energies[i]
                  for i in 1:(length(best_energies)-1))
    end

    # ----------------------------------------------------------------
    # 4. `:paper_pixel` constructor validation
    # ----------------------------------------------------------------
    @testset ":paper_pixel constructor validation" begin
        E = z -> 0.0
        # Valid: n_qubits = n_position_bits + sum(color_bits_per_channel) = 13
        @test SparseRSSampler(13, E;
            n_pixels = 1,
            n_position_bits = 10,
            color_bits_per_channel = [1, 1, 1],
            seed = 1) isa SparseRSSampler

        # Bit total mismatch
        @test_throws ArgumentError SparseRSSampler(12, E;
            n_pixels = 1,
            n_position_bits = 10,
            color_bits_per_channel = [1, 1, 1])

        # Missing n_position_bits (required kwarg → Julia raises UndefKeywordError)
        @test_throws UndefKeywordError SparseRSSampler(13, E;
            n_pixels = 1,
            color_bits_per_channel = [1, 1, 1])

        # Missing color_bits_per_channel (required kwarg → UndefKeywordError)
        @test_throws UndefKeywordError SparseRSSampler(13, E;
            n_pixels = 1,
            n_position_bits = 10)

        # Channel bit count must be > 0
        @test_throws ArgumentError SparseRSSampler(13, E;
            n_pixels = 1,
            n_position_bits = 10,
            color_bits_per_channel = [1, 0, 2])

        # Different valid layouts: RGB222 (n=22 = 16 + 6) and grayscale (n=11 = 10 + 1)
        @test SparseRSSampler(22, E;
            n_pixels = 1,
            n_position_bits = 16,
            color_bits_per_channel = [2, 2, 2]) isa SparseRSSampler
        @test SparseRSSampler(11, E;
            n_pixels = 1,
            n_position_bits = 10,
            color_bits_per_channel = [1]) isa SparseRSSampler
    end

    # ----------------------------------------------------------------
    # 5. `:paper_pixel` propose mechanics
    # ----------------------------------------------------------------
    @testset ":paper_pixel propose mechanics" begin
        # 13-bit RGB111 layout: 10-bit position + 3-bit colour.
        n_pos = 10
        color_bits = [1, 1, 1]
        n_color_total = sum(color_bits)
        n_qubits = n_pos + n_color_total

        E = z -> 0.0  # flat energy: every proposal accepted vacuously
        sampler = SparseRSSampler(n_qubits, E;
            n_pixels = 1,
            n_position_bits = n_pos,
            color_bits_per_channel = color_bits,
            seed = 42)

        # Walk a chain from a fixed state and inspect every proposal.
        z_start = encode_paper_pixel(123, 0b101, n_pos)
        result = run_chain!(sampler, z_start, 500)
        @test length(result.proposals) == 500

        # Every proposal: position bits MUST differ from base position
        # (paper §4 "B ⊂ U \\ M"); colour bits may equal base colour bits.
        n_position_changes = 0
        n_color_changes = 0
        for prop in result.proposals
            base_p, base_c = decode_paper_pixel(prop.current_state, n_pos, n_color_total)
            new_p, new_c = decode_paper_pixel(prop.proposed_state, n_pos, n_color_total)
            @test new_p != base_p                          # paper invariant
            @test 0 <= new_p < (1 << n_pos)
            @test 0 <= new_c < (1 << n_color_total)
            n_position_changes += 1
            if new_c != base_c
                n_color_changes += 1
            end
        end
        @test n_position_changes == 500                    # all 500 changed position
        # Colour changes ~7/8 of the time (uniform 8 corners, prob ≠ base = 7/8 = 87.5%);
        # 500 trials => expected 437.5 ± a few sigma. Use a wide-band sanity bound.
        @test 380 < n_color_changes < 480
    end

    # ----------------------------------------------------------------
    # 6. `:paper_pixel` propose distribution sanity
    # ----------------------------------------------------------------
    @testset ":paper_pixel propose distribution (chi-squared sanity)" begin
        # Smaller config so empirical bins are well-populated:
        # 4-bit position (16 positions) + 3-bit colour (8 corners) = 7-bit state.
        n_pos = 4
        color_bits = [1, 1, 1]
        n_color_total = sum(color_bits)
        n_qubits = n_pos + n_color_total
        n_positions = 1 << n_pos
        n_colors = 1 << n_color_total

        E = z -> 0.0
        sampler = SparseRSSampler(n_qubits, E;
            n_pixels = 1,
            n_position_bits = n_pos,
            color_bits_per_channel = color_bits,
            seed = 2026)

        # Fix base position p_cur = 7, base colour c_cur = 0b011.
        p_cur = 7
        c_cur = 0b011
        z_cur = encode_paper_pixel(p_cur, c_cur, n_pos)

        # Sample many proposals and bin by (p_new, c_new).
        n_samples = 100_000
        position_counts = zeros(Int, n_positions)
        color_counts = zeros(Int, n_colors)
        for _ in 1:n_samples
            z_new = qADV.propose(sampler, z_cur, 1)
            p_new, c_new = decode_paper_pixel(z_new, n_pos, n_color_total)
            position_counts[p_new + 1] += 1
            color_counts[c_new + 1] += 1
        end

        # Position p_cur must NEVER appear (paper §4 invariant).
        @test position_counts[p_cur + 1] == 0
        # Other 15 positions should each get ~ n_samples / 15 ≈ 6666 hits.
        # Allow ±15% deviation per bin (loose bound).
        expected_pos = n_samples / (n_positions - 1)
        for p in 0:(n_positions - 1)
            if p == p_cur
                continue
            end
            @test 0.85 * expected_pos < position_counts[p + 1] < 1.15 * expected_pos
        end

        # Colour distribution: uniform on all 8 corners, expected = n_samples / 8 = 12500.
        # ±10% per corner.
        expected_color = n_samples / n_colors
        for c in 0:(n_colors - 1)
            @test 0.9 * expected_color < color_counts[c + 1] < 1.1 * expected_color
        end
    end

    # ----------------------------------------------------------------
    # 7. `:paper_pixel` reproducibility (same seed → identical chain)
    # ----------------------------------------------------------------
    @testset ":paper_pixel reproducibility" begin
        n_pos = 8
        color_bits = [1, 1, 1]
        n_qubits = n_pos + sum(color_bits)

        # Use a near-flat energy (no early greedy convergence) so the
        # chain visits many states and the seed difference is observable.
        E = z -> Float64((z * 1031 + 7) % 17)   # pseudo-random small range

        function run_seeded(seed)
            sampler = SparseRSSampler(n_qubits, E;
                    n_pixels = 1,
                    n_position_bits = n_pos,
                color_bits_per_channel = color_bits,
                seed = seed)
            return run_chain!(sampler, 0, 200)
        end

        # Same seed → byte-identical chain.
        r1 = run_seeded(99)
        r2 = run_seeded(99)
        @test r1.samples == r2.samples
        @test [(p.current_state, p.proposed_state) for p in r1.proposals] ==
              [(p.current_state, p.proposed_state) for p in r2.proposals]

        # Different seed → different proposals (statistical sanity, not a
        # hard invariant: greedy chains can collide if both seeds land on
        # the same global optimum quickly. We compare the *proposal trace*
        # which sees every step's RNG draw, much harder to coincide.)
        r3 = run_seeded(100)
        proposals_99  = [(p.current_state, p.proposed_state) for p in r1.proposals]
        proposals_100 = [(p.current_state, p.proposed_state) for p in r3.proposals]
        @test proposals_99 != proposals_100
    end

    # ----------------------------------------------------------------
    # 8. `:paper_pixel` greedy monotonicity on pixel landscape
    # ----------------------------------------------------------------
    @testset ":paper_pixel greedy monotonicity (pixel landscape)" begin
        n_pos = 6                     # 64 positions
        color_bits = [1, 1, 1]        # 8 corners
        n_color_total = sum(color_bits)
        n_qubits = n_pos + n_color_total

        target_p = 42
        target_c = 0b110
        E = make_pixel_energy(n_pos, color_bits, target_p, target_c)

        sampler = SparseRSSampler(n_qubits, E;
            n_pixels = 1,
            n_position_bits = n_pos,
            color_bits_per_channel = color_bits,
            seed = 314159)

        # Start far from target.
        z_start = encode_paper_pixel(0, 0, n_pos)
        result = run_chain!(sampler, z_start, 600)

        best_energies = [E(s) for s in result.samples]
        # Greedy invariant: best-so-far never increases.
        @test all(best_energies[i+1] <= best_energies[i]
                  for i in 1:(length(best_energies) - 1))
        # Smooth landscape: paper_pixel must make progress
        @test best_energies[end] < best_energies[1]
        # And (with this seed + budget) actually reach the optimum.
        @test best_energies[end] == 0.0
    end

    # ----------------------------------------------------------------
    # 9. `:paper_pixel` paper-§4 invariant trace
    # ----------------------------------------------------------------
    @testset ":paper_pixel B⊂U\\M invariant trace" begin
        # Independent of acceptance: every PROPOSAL must shift position.
        # We verify this in greedy mode (where some proposals get rejected
        # and the proposal kernel keeps centring on best-so-far) and confirm
        # the invariant on the from→to position pair of every recorded
        # ProposalInfo.
        n_pos = 5
        color_bits = [1, 1, 1]
        n_color_total = sum(color_bits)
        n_qubits = n_pos + n_color_total

        # Random barrier energy: most states are bad, only one is good.
        # Forces lots of proposal rejection; we still want every PROPOSE call
        # to produce a position-different state.
        E = z -> (z == 12 ? 0.0 : 100.0)

        sampler = SparseRSSampler(n_qubits, E;
            n_pixels = 1,
            n_position_bits = n_pos,
            color_bits_per_channel = color_bits,
            seed = 271828)

        result = run_chain!(sampler, 31, 1000)
        @test length(result.proposals) == 1000

        for prop in result.proposals
            from_p, _ = decode_paper_pixel(prop.current_state, n_pos, n_color_total)
            to_p, _ = decode_paper_pixel(prop.proposed_state, n_pos, n_color_total)
            @test from_p != to_p   # paper §4: B ⊂ U \\ {p*}, position must shift
        end
    end

    # ----------------------------------------------------------------
    # 10. `:paper_pixel` end-to-end paper algorithm trace (small landscape)
    # ----------------------------------------------------------------
    @testset ":paper_pixel end-to-end paper algorithm trace" begin
        # 7-bit landscape: 4-bit position (16 positions) + 3-bit RGB111
        # (8 corners). Total 128 states. Solution = position 5, colour 0b010.
        # Verify (a) chain reaches the solution, (b) first-hit detection
        # works, (c) every proposal obeys paper invariant.
        n_pos = 4
        color_bits = [1, 1, 1]
        n_color_total = sum(color_bits)
        n_qubits = n_pos + n_color_total

        target_p = 5
        target_c = 0b010
        target_state = encode_paper_pixel(target_p, target_c, n_pos)
        E = z -> (z == target_state ? -1.0 : 1.0)

        sampler = SparseRSSampler(n_qubits, E;
            n_pixels = 1,
            n_position_bits = n_pos,
            color_bits_per_channel = color_bits,
            seed = 1729)

        z_start = encode_paper_pixel(0, 0, n_pos)
        solution_set = Set{Int}([target_state])
        result = run_chain!(sampler, z_start, 500;
                            solution_set = solution_set)

        @test result.first_hit_index !== nothing
        @test result.first_hit_index >= 1
        # Best-so-far energy at first-hit step (and after) should be -1.0
        @test E(result.samples[result.first_hit_index]) == -1.0
        @test E(result.samples[end]) == -1.0

        # Confirm chain ends at target_state (greedy keeps best forever).
        @test result.samples[end] == target_state
    end

end
