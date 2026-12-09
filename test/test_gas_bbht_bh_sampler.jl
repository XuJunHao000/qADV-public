"""
Tests for `GASBBHTBHSampler` (Bulger 2005 quantum basin hopping)
+ `hamming1_steepest_descent` callback.

Covers:
  1. Hamming-1 best-neighbor steepest descent
     a. global minimum input → no move, 0 classical queries past one ring scan
     b. single-slope landscape → walks to the unique local minimum
     c. hill-climb invariant: E(z_local) <= E(z_in)
     d. n_classical = n_qubits × n_hill_climb_steps (one full ring scan per step)
  2. GASBBHTBHSampler ctor
     a. struct fields well-formed
     b. default lambda = 6/5 (BBHT 1998 paper default)
     c. dimension mismatch raises
  3. run_basin_hopping_gas!
     a. cumulative Grover queries respect budget
     b. cumulative classical queries grow strictly when hits occur
     c. Dürr-Høyer threshold monotone non-increasing invariant
  4. Eventually finds the global minimum on a small designed landscape

Note: tests are deterministic given the seed; rng is fixed inside the
sampler ctor and the schedule, so any failure here is structural.
"""

using Test
using Random
using Statistics
using qADV


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

"""
Single-slope landscape: E(z) = popcount(z), so the unique minimum is z=0
(E=0) and every Hamming-1 step toward zero decreases the energy by 1.
Returns Ez (length 2^n).
"""
function popcount_landscape(n::Int)::Vector{Float64}
    N = 1 << n
    Ez = Vector{Float64}(undef, N)
    @inbounds for z in 0:(N - 1)
        Ez[z + 1] = Float64(count_ones(z))
    end
    Ez
end

"""
Single-marked landscape: Ez[idx+1] = -1.0, all other = +1.0.
"""
function single_marked_landscape(n::Int, marked::Int)::Vector{Float64}
    N = 1 << n
    Ez = fill(+1.0, N)
    Ez[marked + 1] = -1.0
    Ez
end


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

@testset "BasinHoppingGAS sampler" begin

    # -----------------------------------------------------------------
    # 1. hamming1_steepest_descent
    # -----------------------------------------------------------------
    @testset "hamming1_steepest_descent" begin

        # 1a. Global minimum input → no move, exactly n classical queries
        # (one ring scan; nothing improves so we stop).
        @testset "at global minimum" begin
            n = 6
            Ez = popcount_landscape(n)
            z0 = 0
            z_local, n_cls = hamming1_steepest_descent(z0, n, Ez)
            @test z_local == 0
            @test n_cls == n
        end

        # 1b. Single-slope landscape: from z = 0b111111 (energy = n) the
        # callback should descend to z = 0 (energy = 0). Each hill-climb
        # iteration reduces popcount by exactly 1, requires n classical
        # queries (full ring), and runs n + 1 iterations total (n descending
        # + one terminal scan that finds no improvement).
        @testset "single-slope to unique min" begin
            n = 6
            Ez = popcount_landscape(n)
            z0 = (1 << n) - 1   # all bits set
            z_local, n_cls = hamming1_steepest_descent(z0, n, Ez)
            @test z_local == 0
            @test Ez[z_local + 1] == 0.0
            # n descending steps + 1 terminal scan = n+1 iterations × n queries each
            @test n_cls == (n + 1) * n
        end

        # 1c. Hill-climb invariant: output energy ≤ input energy
        @testset "hill-climb invariant" begin
            n = 8
            rng = MersenneTwister(42)
            Ez = randn(rng, 1 << n)
            for _ in 1:20
                z0 = rand(rng, 0:((1 << n) - 1))
                z_local, _ = hamming1_steepest_descent(z0, n, Ez)
                @test Ez[z_local + 1] <= Ez[z0 + 1]
            end
        end

        # 1d. n_classical is always a positive multiple of n_qubits
        # (each iteration scans the full Hamming-1 ring of size n).
        @testset "n_classical = k × n_qubits" begin
            n = 5
            rng = MersenneTwister(7)
            Ez = randn(rng, 1 << n)
            for _ in 1:10
                z0 = rand(rng, 0:((1 << n) - 1))
                _, n_cls = hamming1_steepest_descent(z0, n, Ez)
                @test n_cls > 0
                @test n_cls % n == 0
            end
        end
    end

    # -----------------------------------------------------------------
    # 2. GASBBHTBHSampler ctor
    # -----------------------------------------------------------------
    @testset "ctor" begin

        # 2a. Struct fields
        @testset "struct fields" begin
            n = 6
            Ez = popcount_landscape(n)
            s = GASBBHTBHSampler(n, Ez; seed = 42)
            @test s.n_qubits == n
            @test length(s.Ez) == 1 << n
            @test s.seed == 42
            # gas_bh wraps a GroverAdaptiveSearch + the local_search! callback
            @test s.gas_bh.cumulative_classical_queries == 0
            @test isempty(s.gas_bh.trajectory_bh)
        end

        # 2b. Default lambda = 6/5 (BBHT 1998 paper default)
        @testset "default lambda = 6/5" begin
            n = 6
            Ez = popcount_landscape(n)
            s = GASBBHTBHSampler(n, Ez; seed = 42)
            @test s.gas_bh.gas.schedule.lambda == 6 / 5
        end

        # 2c. Dimension mismatch raises
        @testset "Ez length mismatch raises" begin
            n = 6
            Ez_bad = zeros(Float64, (1 << n) - 1)
            @test_throws DimensionMismatch GASBBHTBHSampler(n, Ez_bad; seed = 1)
        end
    end

    # -----------------------------------------------------------------
    # 3. run_basin_hopping_gas!
    # -----------------------------------------------------------------
    @testset "run_basin_hopping_gas!" begin

        # 3a. Cumulative Grover queries respect the budget gate.
        # qADV's run_gas_bh! exits when EITHER cumulative_queries >= budget
        # OR the GAS becomes exhausted (current_threshold ≤ global min ⇒
        # marked set empty ⇒ result.exhausted=true ⇒ break). On easy
        # landscapes (e.g. popcount where the global min is z=0) GAS can
        # exhaust in 1-2 rounds, well before any budget. Assert only the
        # upper-bound invariant; exhausted runs are sanity-checked separately.
        @testset "Grover budget gate" begin
            n = 6
            Ez = popcount_landscape(n)
            budget = 200
            s = GASBBHTBHSampler(n, Ez; seed = 7)
            run_basin_hopping_gas!(s; budget = budget)
            m_max = ceil(Int, sqrt(1 << n)) + 1
            @test s.gas_bh.gas.cumulative_queries <= budget + m_max
            # If we exited under budget, the only legal reason is exhaustion
            # (best_energy must equal the global min).
            if s.gas_bh.gas.cumulative_queries < budget
                @test s.gas_bh.gas.best_energy == minimum(Ez)
            end
        end

        # 3b. Hits trigger hill-climb → cumulative_classical_queries grows
        # strictly when at least one Grover round hits.
        @testset "classical queries grow on hit" begin
            n = 6
            # Single-slope landscape → many hits + non-trivial hill-climb each
            Ez = popcount_landscape(n)
            s = GASBBHTBHSampler(n, Ez; seed = 7)
            run_basin_hopping_gas!(s; budget = 100)
            # If any round improved (hill-climb invoked), classical > 0
            n_improved = count(t -> t.improved, s.gas_bh.trajectory_bh)
            if n_improved > 0
                @test s.gas_bh.cumulative_classical_queries > 0
                # Each hill-climb call returns >= n classical (one ring scan)
                @test s.gas_bh.cumulative_classical_queries >= n_improved * n
            end
        end

        # 3c. Dürr-Høyer threshold monotone non-increasing invariant
        # The current_threshold of the wrapped GAS only ever decreases
        # (or stays equal) across rounds — never increases.
        @testset "threshold monotone non-increasing" begin
            n = 6
            Ez = popcount_landscape(n)
            s = GASBBHTBHSampler(n, Ez; seed = 7)
            run_basin_hopping_gas!(s; budget = 200)
            thresholds = [t.threshold for t in s.gas_bh.trajectory_bh]
            for i in 2:length(thresholds)
                @test thresholds[i] <= thresholds[i - 1]
            end
        end
    end

    # -----------------------------------------------------------------
    # 4. Eventually finds global minimum on a small designed landscape
    # -----------------------------------------------------------------
    @testset "finds global min on small landscape" begin
        n = 6
        Ez = popcount_landscape(n)        # global min at z = 0, E = 0
        s = GASBBHTBHSampler(n, Ez; seed = 13)
        run_basin_hopping_gas!(s; budget = 500)
        @test s.gas_bh.gas.best_energy == 0.0
        @test s.gas_bh.gas.best_z == 0
    end

    # -----------------------------------------------------------------
    # 4b. Best-neighbor (argmin of full Hamming-1 ring), not first-improvement.
    #     DESIGN §2.2 Q4 paper-locked spec is steepest-descent: each hill-climb
    #     step picks the lowest-energy neighbor of the FULL ring, not the first
    #     neighbor with strictly lower energy. Construct a landscape where the
    #     two strategies diverge on the very first step so the unit test
    #     distinguishes them deterministically.
    # -----------------------------------------------------------------
    @testset "best-neighbor not first-improvement" begin
        # n=3, z=0 (E=0). Ring energies (bits 0,1,2 in scan order):
        #   bit 0 → state 1, E = +1.0  (NOT an improvement)
        #   bit 1 → state 2, E = -2.0  (FIRST improvement encountered)
        #   bit 2 → state 4, E = -3.0  (TRUE argmin)
        # First-improvement walks to state 2. Best-neighbor walks to state 4.
        # From state 4, ring is {5,6,0} with energies {10,10,0} — none strictly
        # below e_cur=-3.0, so hill-climb terminates immediately.
        n = 3
        Ez = fill(10.0, 1 << n)
        Ez[0 + 1] = 0.0
        Ez[(1 << 0) + 1] =  1.0
        Ez[(1 << 1) + 1] = -2.0
        Ez[(1 << 2) + 1] = -3.0
        z_local, n_cls = hamming1_steepest_descent(0, n, Ez)
        @test z_local == 1 << 2          # bit-2 flip = state 4 (argmin), NOT bit-1 = 2
        @test Ez[z_local + 1] == -3.0    # corresponding energy
        # Two iterations × n queries each (descend ring + terminal scan).
        @test n_cls == 2 * n
    end

    # -----------------------------------------------------------------
    # 5. Threshold initialisation never preemptively encodes the global
    #    minimum (Dürr-Høyer Stage 1 protocol invariant — best_z must come
    #    from a random sample, not from cheating the landscape).
    # -----------------------------------------------------------------
    @testset "no preemptive global-min encoding" begin
        n = 6
        # Place the global minimum at a single non-trivial position so that
        # best_z = 0 cannot accidentally coincide with the global argmin.
        marked = 42
        Ez = single_marked_landscape(n, marked)
        # Seed 42 → MersenneTwister picks z0 deterministically; we only assert
        # the negative property (best_z is not preemptively the marked state
        # before any Grover round runs).
        s = GASBBHTBHSampler(n, Ez; seed = 42)
        @test isempty(s.gas_bh.trajectory_bh)
        # Pre-run: best_z is whatever Dürr-Høyer Stage 1 sampled; the
        # invariant is that it is NOT injected from minimum(Ez).
        # We can only test this probabilistically — across 16 distinct
        # seeds, best_z should differ from the marked state at least once.
        n_match = 0
        for seed in 1:16
            s2 = GASBBHTBHSampler(n, Ez; seed = seed)
            if s2.gas_bh.gas.best_z == marked
                n_match += 1
            end
        end
        # Random init across 16 seeds in N=64 hits the marked state with
        # probability ~16/64 = 0.25 if random; if the ctor were cheating
        # by initializing best_z = argmin(Ez), n_match would be 16.
        @test n_match < 16
    end

    # -----------------------------------------------------------------
    # 6. threshold_floor: attack-enumeration mode (qADV default 0.0)
    # -----------------------------------------------------------------
    @testset "threshold_floor (attack-enumeration)" begin

        @testset "default floor=0.0" begin
            n = 6; N = 1 << n
            Ez = randn(MersenneTwister(0xc1), N)
            s = GASBBHTBHSampler(n, Ez; seed = 0)
            @test s.gas_bh.gas.threshold_floor === 0.0
        end

        @testset "floor=0 clamps τ at 0 across attack-laden landscape" begin
            n = 5; N = 1 << n
            # Landscape with several E < 0 attack states
            Ez = randn(MersenneTwister(0xc2), N)
            s = GASBBHTBHSampler(n, Ez; seed = 0xc3)
            run_basin_hopping_gas!(s; budget = 200)
            traj = s.gas_bh.trajectory_bh
            for t in traj
                @test t.threshold >= 0.0
            end
            @test s.gas_bh.gas.current_threshold >= 0.0
        end

        @testset "vanilla mode (threshold_floor=nothing) reaches argmin" begin
            n = 5; N = 1 << n
            Ez = popcount_landscape(n)
            s = GASBBHTBHSampler(n, Ez; seed = 0xc4, threshold_floor = nothing)
            run_basin_hopping_gas!(s; budget = 500)
            # Vanilla Bulger 2005: τ shrinks to min(Ez)=0 (popcount min)
            @test s.gas_bh.gas.best_energy == 0.0
        end
    end
end
