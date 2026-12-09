# test_pauli_noise.jl
# Unit tests for PauliNoiseChannel (FEATURE_REQUEST §3.1, tests 1-7; test 8 lives in GPU suite).
#
# Layers:
#   1. apply_noise! rate=0 bit-exact (red-line §5.10)
#   2. Full-flip sanity (p_X=1 deterministic)
#   3. Pure Z preserves |amp|²
#   4. Trace preservation over many steps
#   5. noisy_evolve! / noisy_grover_search / noisy_step_gas! p=0 bit-exact ideal
#   6. p_match_with_noise vs MCWF sample average
#   7. Pure dephasing on |+⟩ decays ⟨X⟩ = (1-2p_Z)^N
#   8. Helper constructors equivalent to explicit
#
# Run:
#   cd qADV && julia --project=. -e 'include("test/quantum/test_pauli_noise.jl")'

using Test
using qADV
using Random: MersenneTwister
using Statistics: median

@testset "PauliNoiseChannel" begin

#==============================================================================#
# Constructor validation
#==============================================================================#
@testset "constructor arg validation" begin
    @test_throws ArgumentError PauliNoiseChannel(0, 0.0, 0.0, 0.0)
    @test_throws ArgumentError PauliNoiseChannel(3, -0.01, 0.0, 0.0)
    @test_throws ArgumentError PauliNoiseChannel(3, 0.5, 0.5, 0.5)  # sum > 1
    # Right at the boundary should work
    ch = PauliNoiseChannel(3, 0.0, 0.0, 0.0)
    @test ch.p_eq == 0.0
    ch2 = PauliNoiseChannel(3, 0.1, 0.2, 0.3)
    @test ch2.p_eq ≈ 0.6
end

@testset "helper constructors equivalent to explicit" begin
    # 7a
    ch_s = pauli_noise_symmetric(8, 0.03; seed=42)
    @test ch_s.p_x ≈ 0.01
    @test ch_s.p_y ≈ 0.01
    @test ch_s.p_z ≈ 0.01
    @test ch_s.p_eq ≈ 0.03

    # 7b
    ch_pd = pauli_noise_pure_dephasing(5, 0.02; seed=7)
    @test ch_pd.p_x == 0.0
    @test ch_pd.p_y == 0.0
    @test ch_pd.p_z ≈ 0.02

    # biased
    ch_b = pauli_noise_biased(6, 0.04, (1, 1, 2))
    @test ch_b.p_x ≈ 0.01
    @test ch_b.p_y ≈ 0.01
    @test ch_b.p_z ≈ 0.02
end

#==============================================================================#
# Test 1a: rate=0 bit-exact (red line §5.10)
#==============================================================================#
@testset "1a: apply_noise! rate=0 bit-exact" begin
    n = 5; N = 2^n
    ch = PauliNoiseChannel(n, 0.0, 0.0, 0.0; seed=1)
    s = randn(MersenneTwister(1), ComplexF64, N)
    s ./= sqrt(sum(abs2, s))
    s_ref = copy(s)
    for _ in 1:100
        apply_noise!(s, ch)
    end
    @test s == s_ref
end

#==============================================================================#
# Test 1b: full flip p_X=1 deterministic → |0...0⟩ → |1...1⟩
#==============================================================================#
@testset "1b: p_X=1 flips all qubits deterministically" begin
    for n in [2, 3, 5]
        N = 2^n
        ch = PauliNoiseChannel(n, 1.0, 0.0, 0.0; seed=42)
        s = zeros(ComplexF64, N); s[1] = 1.0  # |0...0⟩
        apply_noise!(s, ch)
        # |1...1⟩ is the last index (0-indexed N-1)
        expected = zeros(ComplexF64, N); expected[N] = 1.0
        @test s == expected
    end
end

#==============================================================================#
# Test 1c: pure Z preserves |amp|²
#==============================================================================#
@testset "1c: pure Z channel preserves |amp|²" begin
    n = 4; N = 2^n
    ch = PauliNoiseChannel(n, 0.0, 0.0, 0.5; seed=7)
    s = randn(MersenneTwister(1), ComplexF64, N)
    s ./= sqrt(sum(abs2, s))
    probs_before = abs2.(s)
    for _ in 1:100
        apply_noise!(s, ch)
    end
    probs_after = abs2.(s)
    @test isapprox(probs_before, probs_after; atol=1e-14)
end

#==============================================================================#
# Test 2: trace preservation — sum |ψ_z|² ≈ 1
#==============================================================================#
@testset "2: trace preserved after many apply_noise!" begin
    n = 5; N = 2^n
    for (px, py, pz) in [(0.05, 0.05, 0.05), (0.1, 0.0, 0.2), (0.0, 0.0, 0.3)]
        ch = PauliNoiseChannel(n, px, py, pz; seed=123)
        s = randn(MersenneTwister(2), ComplexF64, N)
        s ./= sqrt(sum(abs2, s))
        for _ in 1:200
            apply_noise!(s, ch)
        end
        @test isapprox(sum(abs2, s), 1.0; atol=1e-12)
    end
end

#==============================================================================#
# Test 3: noisy_evolve! p=0 bit-exact to evolve!
#==============================================================================#
@testset "3: noisy_evolve! p=0 bit-exact" begin
    n = 5; N = 2^n
    Ez = randn(MersenneTwister(100), N)
    te = ExactTrotterEvolution(n, Ez; gamma=0.3, dt=0.1)

    s1 = zeros(ComplexF64, N); s1[1] = 1.0
    s2 = copy(s1)

    ch_zero = PauliNoiseChannel(n, 0.0, 0.0, 0.0)
    evolve!(s1, te; steps=20)
    noisy_evolve!(s2, te, ch_zero; trotter_steps=20)
    @test s1 == s2
end

#==============================================================================#
# Test 4: noisy_grover_search p=0 bit-exact to grover_search
#==============================================================================#
@testset "4: noisy_grover_search p=0 bit-exact" begin
    n = 5; N = 2^n
    M = 3
    Ez = vcat(fill(-1.0, M), fill(1.0, N - M))
    ge = GroverEvolution(n, Ez; E0=0.0)
    ch_zero = PauliNoiseChannel(n, 0.0, 0.0, 0.0)
    s1 = grover_search(ge; iterations=5)
    s2 = noisy_grover_search(ge, ch_zero; iterations=5)
    @test s1 == s2
end

#==============================================================================#
# Test 4b: noisy_step_gas! p=0 bit-exact to step_gas!
#==============================================================================#
@testset "4b: noisy_step_gas! p=0 bit-exact" begin
    n = 5; N = 2^n
    Ez = randn(MersenneTwister(1001), N)
    ch_zero = PauliNoiseChannel(n, 0.0, 0.0, 0.0)

    # GAS struct now has analytic-only sampling. noisy_step_gas! at p=0 short-
    # circuits to step_gas! and must produce identical outputs.
    gas1 = GroverAdaptiveSearch(n, Ez; E_init=0.0, rng=MersenneTwister(7))
    gas2 = GroverAdaptiveSearch(n, Ez; E_init=0.0, rng=MersenneTwister(7))

    for _ in 1:5
        r1 = step_gas!(gas1)
        r2 = noisy_step_gas!(gas2, ch_zero)
        @test r1.z_out == r2.z_out
        @test r1.improved == r2.improved
    end
end

#==============================================================================#
# Test 5: p_match_with_noise vs MCWF sample average
#==============================================================================#
@testset "5: p_match_with_noise vs MCWF (small p, formula is 1st-order approx)" begin
    # The spec §2.2.5 formula is a 1st-order approximation valid for small p_eq.
    # At p_eq = 1e-4 with n=6, k=3 the decay factor (1-2p)^(2kn) ≈ 0.993 and
    # MCWF average should match within statistical error (~1/√N_traj).
    n = 6; N = 2^n
    Ez = vcat([-1.0], fill(1.0, N - 1))
    ge = GroverEvolution(n, Ez; E0=0.0)
    ga = GroverAnalytic(n, Ez; E0=0.0)
    k = 3

    n_traj = 1000
    p_total = 1e-4
    p_marked_count = 0.0
    for trial in 1:n_traj
        ch = pauli_noise_symmetric(n, p_total; seed=trial)
        state = noisy_grover_search(ge, ch; iterations=k)
        p_marked_count += abs2(state[1])
    end
    p_observed = p_marked_count / n_traj
    p_analytic = p_match_with_noise(ga, k, pauli_noise_symmetric(n, p_total))
    p_ideal = p_match(ga, k)
    println("  p=$p_total: ideal=$(round(p_ideal,digits=4))  analytic=$(round(p_analytic,digits=4))  MCWF avg=$(round(p_observed,digits=4))")

    # Small-p regime: analytic ≈ ideal ≈ MCWF within statistical error.
    # stderr ~ 1/√n_traj · sqrt(p_ideal·(1-p_ideal)) ≈ 0.016
    @test isapprox(p_observed, p_analytic; rtol=0.05, atol=0.05)

    # Qualitative: at moderate p=0.01 the analytic formula is an approximation
    # (not a tight bound) — it predicts faster decay than the MCWF actually shows
    # at p=0.01. This reflects the fact that our noise injection is ONCE per
    # Grover iteration, while the 2-design formula assumes gate-level noise.
    # We document this asymmetry but do not require a tight analytic/MCWF match
    # at moderate p — this test only pins the small-p regime.
end

#==============================================================================#
# Test 6: anisotropy — pure dephasing decays ⟨X⟩ on |+⟩
#==============================================================================#
@testset "6: pure Z on |+⟩ decays ⟨X⟩ ≈ (1-2p_Z)^N" begin
    # For 1 qubit:
    #   |+⟩ = (|0⟩+|1⟩)/√2. ⟨X⟩ = 1.
    #   Apply Z channel N times: each step, with prob p_z apply Z → flip sign of |1⟩
    #   component. Effective ⟨X⟩ decay is (1-2p_z)^N averaged over realizations.
    # Using MCWF: each trajectory has deterministic ±1 ⟨X⟩ sequence; sample average
    # yields the ensemble decay.
    n = 1; N = 2^n
    p_z = 0.1
    N_steps = 20
    n_traj = 2000

    expected_X = (1 - 2 * p_z)^N_steps

    sum_X = 0.0
    for trial in 1:n_traj
        ch = PauliNoiseChannel(n, 0.0, 0.0, p_z; seed=trial)
        s = ComplexF64[1/sqrt(2), 1/sqrt(2)]  # |+⟩
        for _ in 1:N_steps
            apply_noise!(s, ch)
        end
        # ⟨X⟩ = 2·Re(conj(s[1])·s[2]) for 1 qubit
        sum_X += 2 * real(conj(s[1]) * s[2])
    end
    observed_X = sum_X / n_traj
    println("  expected ⟨X⟩=$(round(expected_X,digits=4))  observed=$(round(observed_X,digits=4))")
    # 3σ of binomial mean for ±1 outcomes: 3/√n_traj ≈ 0.067
    @test isapprox(observed_X, expected_X; atol=0.08)
end

#==============================================================================#
# Test: Pauli operators have correct algebra (independent spot-check)
#==============================================================================#
@testset "spot: X, Z, Y operator application" begin
    # X on qubit 0 of |01⟩ (state index 2 = binary "10"): swaps bit 0.
    # |01⟩ as state vector: amplitudes [0, 1, 0, 0] with bit ordering (high,low) = (1,0).
    # Actually, for n=2 qubit system: state[j+1] is amplitude of |j⟩ binary representation.
    # |j=1⟩ = |01⟩ with bit_0=1, bit_1=0. X on qubit 0 flips bit_0 → |j=0⟩ = |00⟩.
    n = 2; N = 4
    ch_x = PauliNoiseChannel(n, 1.0, 0.0, 0.0; seed=1)
    s = ComplexF64[0, 1, 0, 0]  # |01⟩ = |j=1⟩
    apply_noise!(s, ch_x)
    # X on qubit 0 AND X on qubit 1 (both qubits get flipped since p_x=1):
    # |01⟩ → |10⟩ (flip qubit 0: |00⟩; flip qubit 1: |10⟩). state index of |10⟩ = 2.
    # Wait: |01⟩ in our convention is bit_1=0, bit_0=1 → j = 0*2 + 1 = 1. After X_0 + X_1:
    # bit_1=1, bit_0=0 → j = 1*2 + 0 = 2.
    @test s[3] == 1.0  # |10⟩ is state index 2, 1-indexed = 3
    @test sum(abs2, s) ≈ 1.0

    # Z on |11⟩ with Z_0 + Z_1: (-1)·(-1) = +1 → no net sign change
    ch_z = PauliNoiseChannel(n, 0.0, 0.0, 1.0; seed=2)
    s = ComplexF64[0, 0, 0, 1]  # |11⟩
    apply_noise!(s, ch_z)
    @test s == ComplexF64[0, 0, 0, 1]  # even parity of set bits → no sign flip
end

#==============================================================================#
# P0 audit补丁 (agent): Y operator 独立物理 reference
#==============================================================================#
@testset "P0 Y: physics reference (|0⟩, |1⟩, |+⟩, |-⟩)" begin
    # Y = [[0 -i][i 0]]. Without global phase tracking the implementation uses
    # XZ = -iY = [[0 -1][1 0]]. Below we test against hand-computed references
    # derived from first principles, NOT by re-executing the implementation's
    # own formula (audit flagged this as Pattern C).

    # Y|0⟩ = i|1⟩. After dropping ±i global phase, expected |1⟩ = [0, 1].
    s = ComplexF64[1, 0]
    ch = PauliNoiseChannel(1, 0.0, 1.0, 0.0; seed=1)
    apply_noise!(s, ch)
    # Our XZ convention: (s_a, s_b) = (1, 0) → (-0, 1) = (0, 1) == |1⟩
    @test s == ComplexF64[0, 1]

    # Y|1⟩ = -i|0⟩. After dropping ±i, expected -|0⟩ = [-1, 0].
    s = ComplexF64[0, 1]
    ch = PauliNoiseChannel(1, 0.0, 1.0, 0.0; seed=2)
    apply_noise!(s, ch)
    @test s == ComplexF64[-1, 0]

    # Y|+⟩ = (Y|0⟩ + Y|1⟩)/√2 = (i|1⟩ - i|0⟩)/√2 = i·(|1⟩-|0⟩)/√2 = i·(-|-⟩) = -i|-⟩
    # Dropping ±i: expected is ±|-⟩ = ±(|0⟩-|1⟩)/√2. Our XZ convention gives -|-⟩:
    s = ComplexF64[1/sqrt(2), 1/sqrt(2)]  # |+⟩
    ch = PauliNoiseChannel(1, 0.0, 1.0, 0.0; seed=3)
    apply_noise!(s, ch)
    # (a, b) = (1/√2, 1/√2) → (-1/√2, 1/√2) = -|-⟩. Expected: ⟨X⟩ = -1.
    @test s ≈ ComplexF64[-1/sqrt(2), 1/sqrt(2)]
    exp_X = 2 * real(conj(s[1]) * s[2])
    @test isapprox(exp_X, -1.0; atol=1e-14)

    # Y² = I (up to global phase -1). Apply Y twice, state returns to |ψ⟩ (± phase).
    for init in [ComplexF64[1, 0], ComplexF64[0, 1], ComplexF64[1/sqrt(2), 1/sqrt(2)]]
        s = copy(init)
        ch = PauliNoiseChannel(1, 0.0, 1.0, 0.0; seed=99)
        apply_noise!(s, ch)
        apply_noise!(s, ch)
        # XZ · XZ = (-iY)² = -Y² = -I. So state → -init.
        @test isapprox(s, -init; atol=1e-14)
    end
end

#==============================================================================#
# P0 audit补丁 (agent): Z operator 非 tautology 证据
#==============================================================================#
@testset "P0 Z: non-tautological sign flip at specific bits" begin
    # Audit: earlier spot test Z·|11⟩ = (-1)² = +1 is tautology; any bit
    # convention passes. The test below distinguishes little-endian from
    # big-endian by applying Z to a SINGLE non-zero amplitude at index 1.

    # For p_z=1, Z is applied on EVERY qubit. Z_i · |01⟩ = (-1)^(bit_i of 01)·|01⟩.
    # n=2, |j=1⟩ has binary representation (bit_1, bit_0) = (0, 1). So:
    #   Z_0·Z_1 |01⟩ = (-1)^1 · (-1)^0 · |01⟩ = -|01⟩
    ch = PauliNoiseChannel(2, 0.0, 0.0, 1.0; seed=1)
    s = ComplexF64[0, 1, 0, 0]  # |01⟩
    apply_noise!(s, ch)
    @test s == ComplexF64[0, -1, 0, 0]

    # |10⟩ = |j=2⟩ binary (1, 0) → Z_0·Z_1 gives (-1)^0·(-1)^1 = -1 as well
    ch = PauliNoiseChannel(2, 0.0, 0.0, 1.0; seed=2)
    s = ComplexF64[0, 0, 1, 0]  # |10⟩
    apply_noise!(s, ch)
    @test s == ComplexF64[0, 0, -1, 0]

    # |00⟩ untouched (bit 0 = 0 on all qubits)
    ch = PauliNoiseChannel(2, 0.0, 0.0, 1.0; seed=3)
    s = ComplexF64[1, 0, 0, 0]
    apply_noise!(s, ch)
    @test s == ComplexF64[1, 0, 0, 0]

    # Superposition basis test: only Z_0 on |+⟩ ⊗ |0⟩ (need p_z that hits only qubit 0).
    # Can't easily do "only qubit 0" via symmetric channel, but we can use the
    # fact that for n=1 with p_z=1, |+⟩ → |-⟩:
    ch = PauliNoiseChannel(1, 0.0, 0.0, 1.0; seed=4)
    s = ComplexF64[1/sqrt(2), 1/sqrt(2)]  # |+⟩
    apply_noise!(s, ch)
    @test isapprox(s, ComplexF64[1/sqrt(2), -1/sqrt(2)]; atol=1e-14)  # |-⟩
end

#==============================================================================#
# P0 audit补丁 (agent): §5.10 zero-cost red-line by construction
# (no rng consumed, no allocation beyond `state` itself)
#==============================================================================#
@testset "P0 §5.10 red-line: p=0 consumes no rng, no alloc" begin
    using Random: copy
    ch = PauliNoiseChannel(6, 0.0, 0.0, 0.0; seed=42)
    s = randn(MersenneTwister(1), ComplexF64, 64); s ./= sqrt(sum(abs2, s))

    # 1) rng not consumed — parallel-rng check: snapshot a sibling rng, do
    # apply_noise!, the sibling stays in the same state because no rand()
    # call was made inside.
    sibling = deepcopy(ch.rng)
    next_from_sibling_before = rand(sibling)
    apply_noise!(s, ch)
    sibling_after = deepcopy(ch.rng)
    next_from_sibling_after = rand(sibling_after)
    @test next_from_sibling_before == next_from_sibling_after

    # 2) zero allocation (beyond stack frame): apply_noise! at p=0 must not
    # allocate heap memory. Warm up twice for JIT then @allocated.
    apply_noise!(s, ch); apply_noise!(s, ch)  # warm
    bytes = @allocated apply_noise!(s, ch)
    @test bytes == 0
end

#==============================================================================#
# Y operator direct state comparison vs (Z then X) — kept as Pattern-C-aware
# sanity; the authoritative check above is `P0 Y: physics reference`.
#==============================================================================#
@testset "Y operator: direct state comparison vs (Z then X)" begin
    # Y = iXZ up to global phase ±i. My implementation drops the phase:
    #   (s_a, s_b) → (-s_b, s_a)
    # Independent reference: compute X(Z|ψ⟩) manually (no global i).
    n = 3; N = 2^n

    for trial in 1:5
        ψ = randn(MersenneTwister(trial), ComplexF64, N)
        ψ ./= sqrt(sum(abs2, ψ))
        ψ_copy = copy(ψ)

        # Apply Y_0 via PauliNoiseChannel with p_y=1
        ch_y = PauliNoiseChannel(n, 0.0, 1.0, 0.0; seed=1)
        apply_noise!(ψ, ch_y)

        # Reference: apply Z_0 then X_0 to ψ_copy, manually. The iXZ global phase
        # is dropped for MCWF; what we have is the XZ action (which equals iY)
        # or the ZX action (= -iY). Either way, compare up to ±1 on final state.
        # Specifically: Y|0⟩ = i|1⟩, Y|1⟩ = -i|0⟩. Dropping ±i:
        #    |0⟩ → |1⟩,  |1⟩ → -|0⟩
        # So (a_0, a_1) → (-a_1, a_0) per pair on bit 0.
        ref = copy(ψ_copy)
        bit = 1
        for base in 0:(2*bit):N-1
            for off in 0:bit-1
                a_idx = base + off + 1
                b_idx = a_idx + bit
                s_a = ref[a_idx]
                s_b = ref[b_idx]
                ref[a_idx] = -s_b
                ref[b_idx] = s_a
            end
        end
        # And Y_1, Y_2 are also applied (p_y=1 hits every qubit). Apply them similarly.
        for q in 1:n-1
            bit = 1 << q
            for base in 0:(2*bit):N-1
                for off in 0:bit-1
                    a_idx = base + off + 1
                    b_idx = a_idx + bit
                    s_a = ref[a_idx]
                    s_b = ref[b_idx]
                    ref[a_idx] = -s_b
                    ref[b_idx] = s_a
                end
            end
        end
        @test isapprox(ψ, ref; atol=1e-14)
    end
end

#==============================================================================#
# P1 audit补丁: p_match_with_noise 硬编码 snapshot (Pattern C 防御)
#==============================================================================#
@testset "p_match_with_noise analytic snapshot" begin
    # Hard-coded numerical snapshot — decouple test from implementation formula.
    # For n=6, r=1, k=3, p_eq=0.01 the spec formula is
    #   decay = (1-2·0.01)^(2·3·6) = 0.98^36
    # sin²(7·arcsin(1/8))² = sin²(7·0.1253278)²
    n = 6; N = 2^n
    Ez = vcat([-1.0], fill(1.0, N - 1))
    ga = GroverAnalytic(n, Ez; E0=0.0)

    # Snapshot 1: p=0.01
    ch = pauli_noise_symmetric(n, 0.01)
    # Expected from independent hand calc:
    #   θ = arcsin(1/8) ≈ 0.12533
    #   sin²(7θ) ≈ sin²(0.87732) ≈ 0.59138
    #   decay = 0.98^36 ≈ 0.48401
    #   P_noisy = 0.48401·0.59138 + (1-0.48401)·(1/64) ≈ 0.29384
    # (value computed independently — not via the implementation)
    @test isapprox(p_match_with_noise(ga, 3, ch), 0.29384; atol=1e-4)

    # Snapshot 2: p=0 → exactly ideal
    ch_zero = pauli_noise_symmetric(n, 0.0)
    @test p_match_with_noise(ga, 3, ch_zero) == p_match(ga, 3)

    # Snapshot 3: p large → converges to r/N
    ch_big = pauli_noise_symmetric(n, 0.3)
    # decay = (1-0.6)^36 ≈ 1e-14 → P ≈ r/N = 1/64 ≈ 0.015625
    p_big = p_match_with_noise(ga, 3, ch_big)
    @test isapprox(p_big, 1/64; atol=1e-3)
end

#==============================================================================#
# P1 audit补丁 (agent) — upgrade M/W to S
#==============================================================================#

@testset "P1 — Property: X² = Z² = Y² = ±I (Pauli algebra)" begin
    # Property-based: for any random state and any seed, applying a single
    # Pauli gate twice must return the state (up to ±1 global phase).
    for n in [2, 4, 6], seed in 1:10
        rng_state = MersenneTwister(seed)
        ψ0 = randn(rng_state, ComplexF64, 2^n); ψ0 ./= sqrt(sum(abs2, ψ0))

        # X² = I (identity)
        ch_x = PauliNoiseChannel(n, 1.0, 0.0, 0.0; seed=seed)
        ψ = copy(ψ0)
        apply_noise!(ψ, ch_x); apply_noise!(ψ, ch_x)
        @test ψ == ψ0

        # Z² = I
        ch_z = PauliNoiseChannel(n, 0.0, 0.0, 1.0; seed=seed)
        ψ = copy(ψ0)
        apply_noise!(ψ, ch_z); apply_noise!(ψ, ch_z)
        @test ψ == ψ0

        # apply_noise! with p_y=1 applies Y on every qubit. Applying twice ≡
        # (Y⊗…⊗Y)² = (Y²)⊗ⁿ = (-I)⊗ⁿ = (-1)ⁿ · I. For even n: identity. For odd n: -ψ.
        ch_y = PauliNoiseChannel(n, 0.0, 1.0, 0.0; seed=seed)
        ψ = copy(ψ0)
        apply_noise!(ψ, ch_y); apply_noise!(ψ, ch_y)
        expected_y = iseven(n) ? ψ0 : -ψ0
        @test ψ ≈ expected_y  atol=1e-14
    end
    # Odd-n case separately to exercise the -ψ branch
    for n in [3, 5], seed in 1:5
        ψ0 = randn(MersenneTwister(seed + 1000), ComplexF64, 2^n); ψ0 ./= sqrt(sum(abs2, ψ0))
        ch_y = PauliNoiseChannel(n, 0.0, 1.0, 0.0; seed=seed)
        ψ = copy(ψ0)
        apply_noise!(ψ, ch_y); apply_noise!(ψ, ch_y)
        @test ψ ≈ -ψ0  atol=1e-14
    end
end

@testset "P1 — CPU trace preservation stress test (n=10, 500 steps)" begin
    # Long-run trace drift: 500 apply_noise! at p_eq=0.3 on n=10 random state.
    # Every operator is exact Pauli → trace must stay 1.0 within floating-point.
    n = 10; N = 2^n
    for seed in 1:5
        ch = pauli_noise_symmetric(n, 0.3; seed=seed)
        ψ = randn(MersenneTwister(seed + 100), ComplexF64, N); ψ ./= sqrt(sum(abs2, ψ))
        for _ in 1:500
            apply_noise!(ψ, ch)
        end
        # Tolerance: each apply_noise! is exact (no arithmetic); trace drift is
        # only due to sqrt/normalization round-off, which is FP ε · 500.
        @test isapprox(sum(abs2, ψ), 1.0; atol=1e-12)
    end
end

@testset "P1 — biased helper coverage (non-symmetric ratios)" begin
    # Audit P1: original test only (1,1,2). Cover more ratios.
    for (ratio, p, expected_xyz) in [
        ((3, 1, 5), 0.09, (0.03, 0.01, 0.05)),
        ((1, 0, 0), 0.02, (0.02, 0.0, 0.0)),
        ((0, 0, 1), 0.05, (0.0, 0.0, 0.05)),
        ((2, 2, 2), 0.06, (0.02, 0.02, 0.02)),
    ]
        ch = pauli_noise_biased(8, p, ratio)
        @test ch.p_x ≈ expected_xyz[1]
        @test ch.p_y ≈ expected_xyz[2]
        @test ch.p_z ≈ expected_xyz[3]
        @test ch.p_eq ≈ p
    end
end

@testset "P1 — Helper constructors: strict equality (not approx)" begin
    # Audit P9: upgrade from `≈` to `==` where possible.
    # For p=0.03/3 = 0.01 exactly representable (no rounding), so test strict ==:
    ch = pauli_noise_symmetric(5, 0.03)
    @test ch.p_x == 0.03 / 3
    @test ch.p_y == 0.03 / 3
    @test ch.p_z == 0.03 / 3
    # For pure_dephasing, p_x, p_y are hard-coded 0.0 → strict equality
    ch2 = pauli_noise_pure_dephasing(5, 0.02)
    @test ch2.p_x === 0.0
    @test ch2.p_y === 0.0
    @test ch2.p_z === 0.02
end

@testset "P1 — Pure Z ⟨X_i⟩ decay at n=3 (non-trivial multi-qubit)" begin
    # Audit P6 W: original test 1c on |amp|² preservation is trivial (any phase
    # op passes). Real physics signal: ⟨X_i⟩ on |+⟩^⊗n decays as (1-2p_z)^N.
    # n=3, |+⟩^⊗3 state: prepare uniform positive superposition
    n = 3; N = 2^n
    p_z = 0.1; N_steps = 10
    expected_decay = (1 - 2 * p_z)^N_steps

    n_traj = 3000
    sum_X0 = 0.0
    for trial in 1:n_traj
        ch = PauliNoiseChannel(n, 0.0, 0.0, p_z; seed=trial)
        ψ = fill(ComplexF64(1/sqrt(N)), N)  # |+⟩^⊗n
        for _ in 1:N_steps
            apply_noise!(ψ, ch)
        end
        # ⟨X_0⟩ = Σ conj(ψ[j+1]) · ψ[(j⊕1)+1]
        x0 = 0.0 + 0.0im
        for j in 0:N-1
            x0 += conj(ψ[j+1]) * ψ[(j ⊻ 1) + 1]
        end
        sum_X0 += real(x0)
    end
    observed = sum_X0 / n_traj
    println("  n=$n ⟨X_0⟩: expected=$(round(expected_decay,digits=4)) observed=$(round(observed,digits=4))")
    # 3σ of binomial: 3/sqrt(n_traj) ≈ 0.055
    @test isapprox(observed, expected_decay; atol=0.06)
end

@testset "P1 — analytic snapshot extended to moderate p (p=0.01, k=10)" begin
    # Audit P7: small-p=1e-4 doesn't distinguish k·n vs 2·k·n exponent.
    # p=0.01, k=10 makes decay tiny so any exponent error shows up strongly.
    n = 6; r = 1; N = 2^n
    Ez = vcat([-1.0], fill(1.0, N - 1))
    ga = GroverAnalytic(n, Ez; E0=0.0)
    ch = pauli_noise_symmetric(n, 0.01)

    # Expected by spec §2.2.5:
    #   decay = (1-0.02)^(2·10·6) = 0.98^120 ≈ 0.0886
    #   sin²(21·arcsin(1/8)) ≈ sin²(2.631)² ≈ sin²(2.631) ≈ 0.244 (well inside [0,1])
    # Let me pre-compute once:
    theta = asin(sqrt(1/64))
    p_ideal_k10 = sin(21 * theta)^2
    decay = (1 - 0.02)^120
    expected = decay * p_ideal_k10 + (1 - decay) * (r/N)
    @test isapprox(p_match_with_noise(ga, 10, ch), expected; atol=1e-10)
    # And verify that a wrong exponent (k·n instead of 2·k·n) would fail:
    wrong_exp = (1 - 0.02)^(10 * 6)
    wrong_expected = wrong_exp * p_ideal_k10 + (1 - wrong_exp) * (r/N)
    # The two must differ by > 0.01 — i.e., this test actually disambiguates
    @test abs(expected - wrong_expected) > 0.01
end

@testset "P1 — noisy_step_gas! p>0 runs (smoke) and trajectory is non-empty" begin
    # Audit Section 4.4: p>0 code path was untested. noisy_step_gas! now
    # builds its own state-vector GroverEvolution internally; the GAS struct
    # is analytic-only and that mismatch is no longer a runtime error.
    n = 5; N = 2^n
    Ez = randn(MersenneTwister(1), N)
    ch = pauli_noise_symmetric(n, 0.01; seed=99)

    gas = GroverAdaptiveSearch(n, Ez; E_init=median(Ez), rng=MersenneTwister(1))

    local result = nothing
    for _ in 1:5
        result = noisy_step_gas!(gas, ch)
        # Each step must return a NamedTuple with valid fields
        @test haskey(result, :improved)
        @test haskey(result, :z_out)
        @test 0 <= result.z_out < N
    end
    @test length(gas.trajectory) == 5
    # Cumulative queries is non-negative
    @test gas.cumulative_queries >= 0
end

# (P1 analytic-mode-error testset removed 2026-04-28 — mode field eliminated;
# noisy_step_gas! now constructs its own state-vector GE internally regardless
# of the GAS struct configuration.)

#==============================================================================#
# noisy_step_gas_bh! / noisy_run_gas_bh! tests (Bulger 2005 basin hopping
# under Pauli noise). Mirror the noisy_step_gas! tests above.
#==============================================================================#

# Trivial classical hill-climb for tests: returns input unchanged with 0
# classical queries. This isolates the Grover-leg noise behavior — we don't
# want the test outcome to depend on hill-climb structure.
_identity_ls!(z::Int) = (z, 0)

@testset "noisy_step_gas_bh! p=0 bit-exact to step_gas_bh!" begin
    n = 5; N = 2^n
    Ez = randn(MersenneTwister(2001), N)
    ch_zero = PauliNoiseChannel(n, 0.0, 0.0, 0.0)

    gas1 = GroverAdaptiveSearch(n, Ez; E_init=0.0, rng=MersenneTwister(11))
    gas2 = GroverAdaptiveSearch(n, Ez; E_init=0.0, rng=MersenneTwister(11))
    bh1  = GroverAdaptiveSearchWithLocalSearch(gas1, _identity_ls!)
    bh2  = GroverAdaptiveSearchWithLocalSearch(gas2, _identity_ls!)

    for _ in 1:5
        r1 = step_gas_bh!(bh1)
        r2 = noisy_step_gas_bh!(bh2, ch_zero)
        @test r1.z_grover == r2.z_grover
        @test r1.z_local  == r2.z_local
        @test r1.improved == r2.improved
    end
    @test gas1.cumulative_queries == gas2.cumulative_queries
end

@testset "noisy_run_gas_bh! p=0 bit-exact to run_gas_bh!" begin
    n = 5; N = 2^n
    Ez = randn(MersenneTwister(2002), N)
    ch_zero = PauliNoiseChannel(n, 0.0, 0.0, 0.0)

    gas1 = GroverAdaptiveSearch(n, Ez; E_init=0.0, rng=MersenneTwister(13))
    gas2 = GroverAdaptiveSearch(n, Ez; E_init=0.0, rng=MersenneTwister(13))
    bh1  = GroverAdaptiveSearchWithLocalSearch(gas1, _identity_ls!)
    bh2  = GroverAdaptiveSearchWithLocalSearch(gas2, _identity_ls!)

    out1 = run_gas_bh!(bh1; budget=200)
    out2 = noisy_run_gas_bh!(bh2, ch_zero; budget=200)
    @test out1.best_z == out2.best_z
    @test out1.best_energy == out2.best_energy
    @test out1.cumulative_queries == out2.cumulative_queries
    @test out1.n_rounds == out2.n_rounds
end

@testset "noisy_step_gas_bh! p>0 smoke test" begin
    n = 5; N = 2^n
    Ez = randn(MersenneTwister(2003), N)
    ch = pauli_noise_symmetric(n, 0.01; seed=2003)

    gas = GroverAdaptiveSearch(n, Ez; E_init=median(Ez), rng=MersenneTwister(2003))
    bh  = GroverAdaptiveSearchWithLocalSearch(gas, _identity_ls!)

    local result = nothing
    for _ in 1:5
        result = noisy_step_gas_bh!(bh, ch)
        @test haskey(result, :improved)
        @test haskey(result, :z_grover)
        @test haskey(result, :z_local)
        @test 0 <= result.z_grover < N
        @test 0 <= result.z_local  < N
    end
    @test length(bh.trajectory_bh) == 5
    @test gas.cumulative_queries >= 0
end

#==============================================================================#
# Prep-noise injection tests (noisy_prep kwarg)
# At p>0, noisy_prep=true must produce a different state vector (and decayed
# survival probability) than noisy_prep=false on average. Both must equal the
# ideal at p=0 regardless of noisy_prep.
#==============================================================================#

@testset "noisy_grover_search noisy_prep kwarg p=0 bit-exact regardless" begin
    n = 5
    Ez = randn(MersenneTwister(3001), 2^n)
    ge = GroverEvolution(n, Ez; E0=0.0)
    ch_zero = PauliNoiseChannel(n, 0.0, 0.0, 0.0)
    ideal = grover_search(ge; iterations=3)
    @test noisy_grover_search(ge, ch_zero; iterations=3, noisy_prep=true)  ≈ ideal
    @test noisy_grover_search(ge, ch_zero; iterations=3, noisy_prep=false) ≈ ideal
end

@testset "noisy_grover_search prep noise reduces marked overlap (p>0)" begin
    # On a Grover instance with M=1 marked state, the marked-amplitude after
    # k iterations is well above the unmarked floor. With prep noise the
    # state additionally suffers ~1 Q-iter of decoherence before any Grover
    # iteration, so over many MCWF samples the marked occupancy is strictly
    # lower than without prep noise.
    n = 6; N = 2^n
    Ez = vcat([-1.0], fill(1.0, N - 1))   # state 0 marked
    ge = GroverEvolution(n, Ez; E0=0.0)
    k = 3                                  # Grover iterations
    p_total = 0.05                         # large p to amplify the gap
    n_traj = 400

    p_with    = 0.0
    p_without = 0.0
    for trial in 1:n_traj
        ch_a = pauli_noise_symmetric(n, p_total; seed=trial)
        ch_b = pauli_noise_symmetric(n, p_total; seed=trial)
        s_a  = noisy_grover_search(ge, ch_a; iterations=k, noisy_prep=true)
        s_b  = noisy_grover_search(ge, ch_b; iterations=k, noisy_prep=false)
        p_with    += abs2(s_a[1])
        p_without += abs2(s_b[1])
    end
    p_with    /= n_traj
    p_without /= n_traj
    # Prep-noise version has strictly lower marked occupancy on average.
    # Gap should clear stderr (~1/√n_traj ≈ 0.025).
    @test p_with < p_without - 0.005
end

@testset "noisy_aa_search noisy_prep kwarg p=0 bit-exact regardless" begin
    n = 5; N = 2^n
    Ez = vcat(fill(-1.0, N ÷ 4), fill(1.0, N - N ÷ 4))   # 1/4 marked
    ch_zero = PauliNoiseChannel(n, 0.0, 0.0, 0.0)

    aa = AmplitudeAmplification(n, Ez, 0.0;
        prepare! = prepare_hamming_ball!,
        prepare_args = (0, 2, n),     # z0=0, d=2, n
        mode = :state_vector,
        backend = :cpu,
        rng = MersenneTwister(3002))

    ideal = aa_search(aa; iterations=2)
    @test noisy_aa_search(aa, ch_zero; iterations=2, noisy_prep=true)  ≈ ideal
    @test noisy_aa_search(aa, ch_zero; iterations=2, noisy_prep=false) ≈ ideal
end

end  # @testset "PauliNoiseChannel"

println("\nAll PauliNoiseChannel CPU tests passed!")
