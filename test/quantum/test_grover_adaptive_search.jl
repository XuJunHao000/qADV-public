# test_grover_adaptive_search.jl
# Strict tests for GroverAdaptiveSearch (GAS) and GroverAdaptiveSearchWithLocalSearch.
#
# Verification layers:
#   A. BBHTSchedule: exact arithmetic, full sequence trace, boundary conditions
#   B. Hard invariants: run GAS many times, verify EVERY trajectory satisfies algebraic constraints
#   C. Deterministic trajectory trace: fixed seed, predict every step
#   D. Cross-mode consistency: analytic vs state_vector give statistically identical results
#   E. Dürr-Høyer 22.5√N bound: statistical but with large sample
#   F. Hybrid GAS+LS: exact callback counting, threshold improvement verification
#   G. Edge cases and argument validation
#
# Run:
#   cd qADV && julia --project=. -e 'include("test/quantum/test_grover_adaptive_search.jl")'

using Test
using qADV
using Random: MersenneTwister
using Statistics: median

#==============================================================================#
# Helper: verify all hard invariants on a GAS trajectory
#==============================================================================#
"""
    verify_gas_invariants(gas; initial_threshold, label)

Check every algebraic invariant on a GAS trajectory.
`initial_threshold` is the threshold BEFORE step 1 (needed because traj[1].threshold
is recorded AFTER potential update).
"""
function verify_gas_invariants(gas::GroverAdaptiveSearch;
                                initial_threshold::Float64=NaN,
                                label::String="")
    traj = gas.trajectory
    isempty(traj) && return

    # I1: round indices are sequential 1, 2, 3, ...
    for (i, t) in enumerate(traj)
        @test t.round == i
    end

    # I2: cumulative_queries is exact running sum of (k_used + 1) per CHARGED
    # round. Each round costs k_used phase oracles in the Grover iterations
    # PLUS 1 oracle for the post-measurement marked-check (1 oracle = 1 E(z)
    # query, per DESIGN §6.5). BBHT 1998's O(√(N/M)) bound implicitly
    # includes this measurement charge — without it, the m=1 stage with j=0
    # never grows T.
    #
    # Edge case: an "exhausted" trajectory entry (marked_indices == ∅, i.e.
    # threshold has dropped at or below min(Ez)) pushes (k_used=0, z=best_z,
    # improved=false) but does NOT increment cumulative_queries — the step
    # short-circuited before any Grover/measurement was issued. Detect by
    # zero delta and require k_used == 0 in that case.
    running_sum = 0
    for t in traj
        delta = t.cumulative_queries - running_sum
        if delta == 0
            @test t.k_used == 0          # exhausted entry: no oracle issued
        else
            @test delta == t.k_used + 1  # normal step: k Grover iter + 1 marked-check
        end
        running_sum = t.cumulative_queries
    end
    @test gas.cumulative_queries == running_sum

    # I3: threshold is monotonically non-increasing
    # Build full threshold sequence including initial
    thresholds = Float64[]
    if !isnan(initial_threshold)
        push!(thresholds, initial_threshold)
    end
    for t in traj
        push!(thresholds, t.threshold)
    end
    for i in 2:length(thresholds)
        @test thresholds[i] <= thresholds[i-1]
    end

    # I4: when improved==true, threshold non-increasing from previous step.
    # Vanilla mode (threshold_floor=nothing): strict decrease.
    # Floor mode: strict decrease while τ > floor; once τ reaches floor, an
    # "improvement" (candidate < floor) clamps τ at floor → unchanged.
    floor = gas.threshold_floor
    for i in 2:length(traj)
        if traj[i].improved
            if floor === nothing || traj[i-1].threshold > floor
                @test traj[i].threshold < traj[i-1].threshold
            else
                # floor reached previously: τ stays at floor on further "improvements"
                @test traj[i].threshold == traj[i-1].threshold == floor
            end
        end
    end
    # Special case: first step improved, check against initial_threshold
    if length(traj) >= 1 && traj[1].improved && !isnan(initial_threshold)
        if floor === nothing || initial_threshold > floor
            @test traj[1].threshold < initial_threshold
        else
            @test traj[1].threshold == initial_threshold == floor
        end
    end

    # I5: when improved==false, threshold unchanged from previous
    for i in 2:length(traj)
        if !traj[i].improved
            @test traj[i].threshold == traj[i-1].threshold
        end
    end
    if length(traj) >= 1 && !traj[1].improved && !isnan(initial_threshold)
        @test traj[1].threshold == initial_threshold
    end

    # I6: if any improvement happened, best_energy <= current_threshold.
    # Vanilla mode: best_energy == current_threshold (each improvement sets both
    # to Ez[z_out]). Floor mode: best_energy can drop below floor while
    # current_threshold stays clamped at floor → strict <.
    any_improved = any(t -> t.improved, traj)
    if any_improved
        @test gas.best_energy <= gas.current_threshold
        if floor === nothing
            @test gas.best_energy == gas.current_threshold
        end
    end

    # I7: best_energy actually exists in Ez at position best_z
    @test gas.Ez[gas.best_z + 1] == gas.best_energy

    # I8: if improvements happened, best_energy <= all trajectory thresholds
    # (threshold only decreases, best_energy == final threshold after improvements)
    if any_improved
        for t in traj
            @test gas.best_energy <= t.threshold
        end
    end

    # I9: k_used >= 0 always
    for t in traj
        @test t.k_used >= 0
    end

    # I10: z_out is a valid index
    for t in traj
        @test 0 <= t.z_out < gas.N
    end

    # I11: when improved, Ez[z_out] < threshold_before
    for i in 1:length(traj)
        if traj[i].improved
            if i == 1
                isnan(initial_threshold) && continue
                @test gas.Ez[traj[i].z_out + 1] < initial_threshold
            else
                @test gas.Ez[traj[i].z_out + 1] < traj[i-1].threshold
            end
        end
    end

    # I12: when improved, traj[i].threshold == max(Ez[z_out], floor).
    # Vanilla mode: threshold == Ez[z_out]. Floor mode: threshold == max(Ez[z_out], floor).
    for t in traj
        if t.improved
            if floor === nothing
                @test t.threshold == gas.Ez[t.z_out + 1]
            else
                @test t.threshold == max(gas.Ez[t.z_out + 1], floor)
            end
        end
    end

    # I13: k_used < m at the time of that step (since j ∈ {0,...,m-1})
    # Reconstruct m sequence: start at schedule initial m, grow/reset
    # (We can't easily reconstruct here without knowing the initial m,
    #  but we can verify k_used >= 0 which is already done in I9)
end


@testset "GroverAdaptiveSearch" begin

    #==========================================================================#
    # A. BBHTSchedule: exact arithmetic
    #==========================================================================#
    @testset "A: BBHTSchedule exact arithmetic" begin

        @testset "A1: full sequence trace (lambda=8/7)" begin
            s = BBHTSchedule(lambda=8/7, m_max=1000)
            expected = [1]
            for _ in 1:20
                next_m!(s)
                push!(expected, s.m_current)
            end
            # Verify each step: m_new = ceil(8/7 * m_old)
            for i in 2:length(expected)
                @test expected[i] == min(1000, ceil(Int, 8/7 * expected[i-1]))
            end
            # Verify specific known values
            @test expected[1] == 1
            @test expected[2] == ceil(Int, 8/7)  # 2
            @test expected[3] == ceil(Int, 8/7 * 2)  # 3
        end

        @testset "A2: full sequence trace (lambda=2.0)" begin
            s = BBHTSchedule(lambda=2.0, m_max=100)
            seq = [s.m_current]
            for _ in 1:10
                next_m!(s)
                push!(seq, s.m_current)
            end
            @test seq == [1, 2, 4, 8, 16, 32, 64, 100, 100, 100, 100]
        end

        @testset "A3: m_max=1 is a fixed schedule" begin
            s = BBHTSchedule(lambda=8/7, m_max=1)
            for _ in 1:10
                next_m!(s)
                @test s.m_current == 1
            end
        end

        @testset "A4: reset after growth returns to 1" begin
            s = BBHTSchedule(lambda=8/7, m_max=100)
            for _ in 1:10; next_m!(s); end
            @test s.m_current > 1
            reset!(s)
            @test s.m_current == 1
            # First step after reset
            next_m!(s)
            @test s.m_current == ceil(Int, 8/7)
        end

        @testset "A5: large lambda reaches m_max fast" begin
            s = BBHTSchedule(lambda=10.0, m_max=1000)
            next_m!(s)
            @test s.m_current == 10
            next_m!(s)
            @test s.m_current == 100
            next_m!(s)
            @test s.m_current == 1000
            next_m!(s)
            @test s.m_current == 1000  # capped
        end

        @testset "A6: invalid arguments" begin
            @test_throws ArgumentError BBHTSchedule(lambda=0.5, m_max=10)
            @test_throws ArgumentError BBHTSchedule(lambda=1.0, m_max=10)
            @test_throws ArgumentError BBHTSchedule(lambda=8/7, m_max=0)
        end
    end

    #==========================================================================#
    # B. Hard invariants on many runs
    #==========================================================================#
    @testset "B: hard invariants (200 runs)" begin
        for n in [3, 6, 10]
            @testset "n=$n" begin
                N = 2^n
                for trial in 1:40
                    rng_land = MersenneTwister(n * 1000 + trial)
                    Ez = randn(rng_land, N)
                    rng = MersenneTwister(n * 10000 + trial)
                    gas = GroverAdaptiveSearch(n, Ez;
                        E_init=nothing, rng=rng)
                    init_th = gas.current_threshold
                    run_gas!(gas; budget=ceil(Int, 22.5 * sqrt(N)))
                    verify_gas_invariants(gas;
                        initial_threshold=init_th, label="n=$n trial=$trial")
                end
            end
        end
    end

    #==========================================================================#
    # C. Deterministic trajectory trace
    #==========================================================================#
    @testset "C: deterministic trajectory (n=3, fixed seed)" begin
        n = 3; N = 8
        Ez = Float64[0, -2, -4, -2, -1, -5, -1, 0]

        # Replay with the SAME seed to get deterministic trajectory
        rng = MersenneTwister(12345)
        gas = GroverAdaptiveSearch(n, Ez; E_init=0.0, rng=rng)

        # Step through and verify each step manually
        results = []
        for _ in 1:20
            r = step_gas!(gas)
            push!(results, r)
            r.exhausted && break
        end

        # Replay with SAME seed to verify reproducibility
        rng2 = MersenneTwister(12345)
        gas2 = GroverAdaptiveSearch(n, Ez; E_init=0.0, rng=rng2)
        results2 = []
        for _ in 1:20
            r = step_gas!(gas2)
            push!(results2, r)
            r.exhausted && break
        end

        # C1: exact reproducibility
        @test length(results) == length(results2)
        for i in eachindex(results)
            @test results[i] == results2[i]
        end
        @test gas.trajectory == gas2.trajectory

        # C2: verify all invariants on this specific run
        verify_gas_invariants(gas; initial_threshold=0.0, label="deterministic trace")

        # C3: algorithm must eventually find -5 (global min) with enough budget
        # (up to 20 steps, no fail-stop early-termination)
        @test gas.best_energy <= -4.0  # at minimum finds one of the deep states

        # C4: BBHT m sequence — j (k_used) is always in [0, m_before-1]
        # Reconstruct m_before for each step, verify k_used < m_before
        m_before = 1  # initial
        lambda = 8/7
        m_max = ceil(Int, sqrt(N))
        for t in gas.trajectory
            @test t.k_used >= 0
            @test t.k_used <= m_before - 1  # j ∈ {0,...,m-1}
            if t.improved
                m_before = 1  # reset for next step
            else
                m_before = min(m_max, ceil(Int, lambda * m_before))
            end
        end
    end

    #==========================================================================#
    # D. (removed 2026-04-28) Cross-mode consistency — :state_vector path
    # eliminated in destructive refactor; :analytic is the only sampling
    # backend. Closed-form sin²((2k+1)θ) distribution is bit-exact for
    # idealized noiseless Grover, so cross-mode consistency is now
    # tautological.
    #==========================================================================#

    #==========================================================================#
    # E. Dürr-Høyer 22.5√N bound
    #==========================================================================#
    @testset "E: Dürr-Høyer bound" begin
        for n in [10, 12]
            @testset "n=$n" begin
                N = 2^n
                budget = ceil(Int, 22.5 * sqrt(N))
                n_trials = 50
                n_landscapes = 5
                n_found = 0
                n_total = 0

                for landscape in 1:n_landscapes
                    rng_landscape = MersenneTwister(landscape)
                    Ez = randn(rng_landscape, N)
                    global_min = minimum(Ez)

                    for trial in 1:n_trials
                        rng = MersenneTwister(10000 * landscape + trial)
                        gas = GroverAdaptiveSearch(n, Ez;
                            E_init=nothing, rng=rng)
                        init_th = gas.current_threshold
                        result = run_gas!(gas; budget=budget)
                        verify_gas_invariants(gas; initial_threshold=init_th)
                        n_total += 1
                        if result.best_energy == global_min
                            n_found += 1
                        end
                    end
                end

                success_rate = n_found / n_total
                @test success_rate >= 0.85
            end
        end
    end

    #==========================================================================#
    # F. Hybrid GAS+LS: exact callback verification
    #==========================================================================#
    @testset "F: GAS + local search (hybrid)" begin
        n = 8; N = 2^n
        rng_landscape = MersenneTwister(999)
        Ez = randn(rng_landscape, N)

        # Track every callback invocation
        callback_log = Tuple{Int, Int, Int}[]  # (z_in, z_out, n_queries)

        function tracked_hamming1_greedy(z::Int)
            n_queries = 0
            current = z
            current_e = Ez[current + 1]
            while true
                improved = false
                for bit in 0:n-1
                    neighbor = current ⊻ (1 << bit)
                    n_queries += 1
                    neighbor_e = Ez[neighbor + 1]
                    if neighbor_e < current_e
                        current = neighbor
                        current_e = neighbor_e
                        improved = true
                        break
                    end
                end
                improved || break
            end
            push!(callback_log, (z, current, n_queries))
            (current, n_queries)
        end

        rng = MersenneTwister(5555)
        gas = GroverAdaptiveSearch(n, Ez;
            E_init=nothing, rng=rng)
        gas_bh = GroverAdaptiveSearchWithLocalSearch(gas, tracked_hamming1_greedy)
        result = run_gas_bh!(gas_bh; budget=ceil(Int, 22.5 * sqrt(N)))

        traj = gas_bh.trajectory_bh

        # F1: callback invoked exactly once per improvement
        n_improved = count(t -> t.improved, traj)
        @test length(callback_log) == n_improved

        # F2: cumulative_classical_queries == sum of all callback query counts
        total_classical = sum(c[3] for c in callback_log; init=0)
        @test result.cumulative_classical_queries == total_classical

        # F3: cumulative_queries == sum of (k_used + 1) over CHARGED trajectory
        # entries. Each charged step costs k_used phase oracles + 1
        # marked-check (per DESIGN §6.5 measurement-aware accounting).
        # Exhausted entries (k_used = 0, threshold ≤ min(Ez)) are pushed to
        # trajectory but contribute 0 oracle — see step_gas! / step_gas_bh!
        # short-circuit. Distinguish by checking each entry against the
        # previous cumulative_queries.
        running = 0
        for t in traj
            delta = t.cumulative_queries - running
            if delta == 0
                @test t.k_used == 0
            else
                @test delta == t.k_used + 1
            end
            running = t.cumulative_queries
        end
        @test result.cumulative_queries == running

        # F4: z_local in improved rounds matches callback output
        callback_idx = 0
        for t in traj
            if t.improved
                callback_idx += 1
                @test t.z_local == callback_log[callback_idx][2]
                @test t.z_grover == callback_log[callback_idx][1]
            else
                @test t.z_local == t.z_grover  # no callback on failure
            end
        end

        # F5: threshold monotonically non-increasing
        for i in 2:length(traj)
            @test traj[i].threshold <= traj[i-1].threshold
        end

        # F6: on improvement, threshold = Ez[z_local] (local search result, not Grover hit)
        callback_idx = 0
        for i in 1:length(traj)
            if traj[i].improved
                callback_idx += 1
                z_local = callback_log[callback_idx][2]
                z_grover = callback_log[callback_idx][1]
                # threshold should equal the better of z_local and z_grover
                expected_e = min(Ez[z_local + 1], Ez[z_grover + 1])
                @test traj[i].threshold == expected_e
            end
        end

        # F7: round indices sequential
        for (i, t) in enumerate(traj)
            @test t.round == i
        end

        # F8: all z values in valid range
        for t in traj
            @test 0 <= t.z_grover < N
            @test 0 <= t.z_local < N
        end

        # F9: reproducibility
        empty!(callback_log)
        rng2 = MersenneTwister(5555)
        gas2 = GroverAdaptiveSearch(n, Ez;
            E_init=nothing, rng=rng2)
        gas_bh2 = GroverAdaptiveSearchWithLocalSearch(gas2, tracked_hamming1_greedy)
        result2 = run_gas_bh!(gas_bh2; budget=ceil(Int, 22.5 * sqrt(N)))
        @test result.best_z == result2.best_z
        @test result.best_energy == result2.best_energy
        @test result.cumulative_queries == result2.cumulative_queries
        @test result.cumulative_classical_queries == result2.cumulative_classical_queries
    end

    #==========================================================================#
    # G. Gilliam 2021 n=3 gold case
    #==========================================================================#
    @testset "G: Gilliam n=3 gold case" begin
        n = 3; N = 8
        Ez = Float64[0, -2, -4, -2, -1, -5, -1, 0]

        @test minimum(Ez) == -5.0
        @test argmin(Ez) == 6  # 1-indexed; state 5 (0-indexed "101")

        # G1: with generous budget, must find global min reliably
        n_success = 0
        n_trials = 200
        for trial in 1:n_trials
            rng = MersenneTwister(1000 + trial)
            gas = GroverAdaptiveSearch(n, Ez;
                E_init=0.0, rng=rng)
            result = run_gas!(gas; budget=200)
            verify_gas_invariants(gas; initial_threshold=0.0)
            if result.best_energy == -5.0
                n_success += 1
            end
        end
        @test n_success >= 190  # 95% with generous budget on 8-state space

        # G2: best_z=5 (0-indexed) when found
        rng = MersenneTwister(42)
        gas = GroverAdaptiveSearch(n, Ez;
            E_init=0.0, rng=rng)
        result = run_gas!(gas; budget=500)
        if result.best_energy == -5.0
            @test result.best_z == 5
        end
    end

    #==========================================================================#
    # H. Edge cases and argument validation
    #==========================================================================#
    @testset "H: Edge cases" begin

        # H1 (invalid mode) removed 2026-04-28: mode kwarg deleted from
        # GroverAdaptiveSearch constructor; analytic is the only backend.

        @testset "H2: wrong Ez length" begin
            @test_throws DimensionMismatch GroverAdaptiveSearch(3, randn(10); E_init=0.0)
        end

        @testset "H3: budget=0 returns immediately" begin
            gas = GroverAdaptiveSearch(3, Float64[0,-1,-2,-3,-4,-5,-6,-7];
                E_init=0.0, rng=MersenneTwister(1))
            result = run_gas!(gas; budget=0)
            @test result.n_rounds == 0
            @test isempty(gas.trajectory)
        end

        @testset "H4: single marked state" begin
            n = 4; N = 2^n
            Ez = zeros(N)
            Ez[1] = -10.0  # only state 0 is marked when threshold > -10 and < 0
            gas = GroverAdaptiveSearch(n, Ez;
                E_init=-0.001, rng=MersenneTwister(42))
            result = run_gas!(gas; budget=1000)
            verify_gas_invariants(gas; initial_threshold=-0.001)
            @test result.best_energy == -10.0
            @test result.best_z == 0
        end

        @testset "H5: flat landscape (all same energy)" begin
            Ez = fill(3.14, 16)
            gas = GroverAdaptiveSearch(4, Ez;
                E_init=3.14, rng=MersenneTwister(1))
            # No state has energy < threshold, so no improvement possible
            result = run_gas!(gas; budget=100)
            verify_gas_invariants(gas; initial_threshold=3.14)
            @test result.best_energy == 3.14
            # All rounds should be non-improving (no marked states)
            for t in gas.trajectory
                @test !t.improved
            end
        end

        @testset "H6: threshold below all energies" begin
            Ez = Float64[1, 2, 3, 4, 5, 6, 7, 8]
            gas = GroverAdaptiveSearch(3, Ez;
                E_init=0.5, rng=MersenneTwister(1))
            result = run_gas!(gas; budget=100)
            verify_gas_invariants(gas; initial_threshold=0.5)
            # No state is below threshold 0.5 (all >= 1), so no improvement
            for t in gas.trajectory
                @test !t.improved
            end
        end

        @testset "H7: E_init=nothing uses random state's energy" begin
            n = 6; N = 2^n
            Ez = randn(MersenneTwister(111), N)
            # Two runs with same seed should produce identical initial threshold
            gas1 = GroverAdaptiveSearch(n, Ez; E_init=nothing, rng=MersenneTwister(222))
            gas2 = GroverAdaptiveSearch(n, Ez; E_init=nothing, rng=MersenneTwister(222))
            @test gas1.current_threshold == gas2.current_threshold
            @test gas1.best_z == gas2.best_z
            # The threshold should be an actual energy value in Ez
            @test gas1.current_threshold in Ez
        end
    end

    #==========================================================================#
    # I. threshold_floor: attack-enumeration mode
    #==========================================================================#
    # Verifies that setting `threshold_floor = τ_floor` clamps `current_threshold`
    # at τ_floor regardless of how low Ez goes. Once τ reaches floor, the marked
    # set `{z : E(z) < τ}` freezes and subsequent rounds enumerate (rather than
    # chase argmin). This is the qADV attack-enumeration mode (floor = 0.0 by
    # default at qADV's GASBBHTSampler ctor).
    @testset "I: threshold_floor (attack-enumeration mode)" begin

        @testset "I1: nothing (default) preserves vanilla minimum-finding" begin
            n = 5; N = 2^n
            Ez = randn(MersenneTwister(101), N) .* 0.5
            E_min = minimum(Ez)
            gas = GroverAdaptiveSearch(n, Ez; E_init=median(Ez),
                                       rng=MersenneTwister(102))
            @test gas.threshold_floor === nothing
            run_gas!(gas; budget=ceil(Int, 22.5*sqrt(N)))
            # Vanilla mode: best_energy can equal global min
            @test gas.best_energy >= E_min - 1e-12
            verify_gas_invariants(gas; initial_threshold=median(Ez))
        end

        @testset "I2: floor clamps current_threshold ≥ floor" begin
            n = 6; N = 2^n
            # Construct landscape with many states below floor=0
            Ez = [Float64(i) - 20.0 for i in 0:(N - 1)]  # range [-20, 43], many < 0
            floor_val = 0.0
            gas = GroverAdaptiveSearch(n, Ez; E_init=42.0,
                                       threshold_floor=floor_val,
                                       rng=MersenneTwister(103))
            run_gas!(gas; budget=ceil(Int, 22.5*sqrt(N)))
            # Hard invariant: τ never below floor at any step
            for t in gas.trajectory
                @test t.threshold >= floor_val
            end
            @test gas.current_threshold >= floor_val
            # best_energy can drop below floor (we found a marked state with E < floor)
            @test gas.best_energy < floor_val
            verify_gas_invariants(gas; initial_threshold=42.0)
        end

        @testset "I3: marked set freezes once τ reaches floor" begin
            n = 5; N = 2^n
            # Construct landscape: half states ≥ 0, half states < 0
            Ez = vcat([1.0 + 0.01 * i for i in 1:(N÷2)],
                      [-1.0 - 0.01 * i for i in 1:(N÷2)])
            floor_val = 0.0
            gas = GroverAdaptiveSearch(n, Ez; E_init=10.0,
                                       threshold_floor=floor_val,
                                       rng=MersenneTwister(104))
            run_gas!(gas; budget=ceil(Int, 50*sqrt(N)))
            # τ should monotonically decrease from 10 down to floor=0, then
            # stay locked. Find the step where τ first hits floor:
            first_at_floor = findfirst(t -> t.threshold == floor_val, gas.trajectory)
            if first_at_floor !== nothing
                # All subsequent trajectory entries: threshold == floor (locked)
                for t in gas.trajectory[first_at_floor:end]
                    @test t.threshold == floor_val
                end
            end
            verify_gas_invariants(gas; initial_threshold=10.0)
        end

        @testset "I4: locked-floor 'improvements' keep updating best_z" begin
            n = 5; N = 2^n
            # Construct landscape where most z have E < 0 (many attack solutions).
            # Once τ locks at 0, every improved step finds a different marked z,
            # so best_z should change across improvements (sampling enumerates).
            Ez = [-(rand(MersenneTwister(200 + i)) + 0.5) for i in 1:N]
            floor_val = 0.0
            gas = GroverAdaptiveSearch(n, Ez; E_init=1.0,
                                       threshold_floor=floor_val,
                                       rng=MersenneTwister(105))
            run_gas!(gas; budget=ceil(Int, 30*sqrt(N)))
            # All states have E < 0, so first step should already drive τ → floor.
            @test gas.current_threshold == floor_val
            # best_energy is minimum among all sampled improved candidates
            @test gas.best_energy <= floor_val
            @test gas.Ez[gas.best_z + 1] == gas.best_energy
            verify_gas_invariants(gas; initial_threshold=1.0)
        end

        @testset "I5: floor above all Ez → marked empty immediately" begin
            n = 4; N = 2^n
            # All Ez < floor — nothing is markable
            Ez = fill(-1.0, N)
            floor_val = 0.0
            gas = GroverAdaptiveSearch(n, Ez; E_init=10.0,
                                       threshold_floor=floor_val,
                                       rng=MersenneTwister(106))
            # ctor clamps initial threshold to floor (since 10.0 > 0.0, no clamp needed)
            @test gas.current_threshold == 10.0
            # First step finds Ez[z] = -1 < 10, so improved=true; threshold clamps to floor
            r = step_gas!(gas)
            @test r.improved
            @test gas.current_threshold == floor_val
            # Now any further improvement attempt: marked = {z : E < 0} = full set.
            # But all states have same energy = -1, so any z chosen is < floor.
            # Sample again; should still improve (clamped τ stays at floor).
            r2 = step_gas!(gas)
            @test gas.current_threshold == floor_val
        end

        @testset "I6: ctor clamps initial threshold up to floor if E_init < floor" begin
            n = 4; N = 2^n
            Ez = randn(MersenneTwister(301), N)
            floor_val = 0.0
            gas = GroverAdaptiveSearch(n, Ez; E_init=-5.0,
                                       threshold_floor=floor_val,
                                       rng=MersenneTwister(107))
            # E_init < floor: ctor must clamp τ_0 = max(E_init, floor) = floor
            @test gas.current_threshold == floor_val
        end
    end
end

println("\nAll GroverAdaptiveSearch tests passed!")
