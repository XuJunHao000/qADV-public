"""
Tests for QuenchTBHSampler + run_quench_t_bh_chain! (locked spec 2026-04-28).

Mirrors test_quench_bh_sampler.jl structure with adaptations:
- gamma → c (transverse-field strength escalation)
- Frobenius α auto → α_direct = 1/(1−B_perp) override
- N_QAE counting bootstrap → cum_oracle_counting = 0 always
- t_grid = [t−6dt, t, t+6dt] (3 points spaced 6dt) instead of [7,8,9]
- Ez_thr ∈ {−1, 0} (paper2 §sec:hamiltonian sign convention)
- t auto-derive = 7n (paper2 Theorem 1 fit, d=2, M_d=1, C_2 ≈ 7)

Covers:
- Ctor: defaults, validation, Ez_thr binarisation, t auto, t_grid construction,
  per_sample_oracle = round(t/dt), c_max < √n constraint
- CSV schema 9 cols, cum_counting=0, cum_total = sum, monotone
- 阶段 A: gating (chain start + per-iteration), Hamming-1 ring full sweep,
  strict descent, 退出后立即进 quench
- 阶段 B: z_pre pivot fixed across K, c reset, c cap, P_avg closed form,
  MH limits, accept break
- Result: first_hit forced, mixed-path
"""

using Test
using Random
using Statistics
using qADV
using qADV: _sample_from_probabilities


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

"E(z) = popcount(z) − offset; with offset > 0, popcount(z)<offset states
are solutions (E<0)."
function popcount_landscape(n::Int; offset::Real = 0.0)::Vector{Float64}
    N = 1 << n
    Ez = Vector{Float64}(undef, N)
    @inbounds for z in 0:(N - 1)
        Ez[z + 1] = Float64(count_ones(z)) - Float64(offset)
    end
    Ez
end

const CSV_HEADER = "seed,step,z,E_z,is_solution,cum_oracle_counting,cum_oracle_grover,cum_oracle_classical,cum_oracle_total"

function _run_and_parse_t(s::QuenchTBHSampler, init::Integer, T::Integer;
    threshold::Float64=0.0,
    solution_set::Union{Set{Int},Nothing}=nothing,
    record_first_P_avg::Union{Vector{Float64},Nothing}=nothing)
    io = IOBuffer()
    println(io, CSV_HEADER)
    result = run_quench_t_bh_chain!(s, init, T;
        io=io, seed_for_csv=1, threshold=threshold,
        solution_set=solution_set,
        record_first_P_avg=record_first_P_avg)
    lines = split(strip(String(take!(io))), '\n')
    @assert lines[1] == CSV_HEADER
    rows = [split(line, ',') for line in lines[2:end]]
    return result, rows
end

"Per-row delta of (cum_grover, cum_classical) — classifies row as quench / hill-climb."
function _row_event_class_t(rows, i::Int, per_sample::Int)
    cum_grov_i  = parse(Int, rows[i][7])
    cum_class_i = parse(Int, rows[i][8])
    cum_grov_p  = i == 1 ? 0 : parse(Int, rows[i-1][7])
    cum_class_p = i == 1 ? 0 : parse(Int, rows[i-1][8])
    d_grov  = cum_grov_i  - cum_grov_p
    d_class = cum_class_i - cum_class_p
    if d_grov == per_sample && d_class == 0
        return :quench
    elseif d_grov == 0 && d_class == 1
        return :hillclimb
    else
        return :illegal
    end
end


# ===========================================================================
# Tests
# ===========================================================================

@testset "Quench-T-BH sampler (locked spec 2026-04-28)" begin

    # =====================================================================
    # 1. Ctor — defaults + validation + locked spec invariants
    # =====================================================================
    @testset "ctor invariants" begin

        @testset "default fields (n=6, t auto = 7n = 42)" begin
            n = 6
            Ez = popcount_landscape(n; offset=1.5)
            s = QuenchTBHSampler(n, Ez; seed=42)
            @test s.n_qubits == n
            @test s.c_init == 1.0
            @test s.c_step == 0.1
            @test s.c_max == 2.0
            @test s.t == 7.0 * n          # auto = 7n = 42
            @test s.dt == 0.2
            @test s.n_quench_samples == 5
            @test s.beta == 1.0
            # t_grid = [t − 6dt, t, t + 6dt] = [40.8, 42, 43.2]
            @test length(s.t_grid) == 3
            @test isapprox(s.t_grid[1], 7.0*n - 1.2; atol=1e-12)
            @test isapprox(s.t_grid[2], 7.0*n; atol=1e-12)
            @test isapprox(s.t_grid[3], 7.0*n + 1.2; atol=1e-12)
            # per_sample_oracle = round(t/dt) = round(42/0.2) = 210
            @test s.per_sample_oracle == 210
            @test isempty(s.c_history)
        end

        @testset "Ez_thr ∈ {−1, 0} (paper2 sign convention)" begin
            n = 3
            # 解集: indices with Ez < 0 are positions 0, 1, 6
            Ez = Float64[-2.0, -0.5, 0.0, 0.5, 1.0, 2.0, -3.0, 4.0]
            s = QuenchTBHSampler(n, Ez; c_max=1.5)
            @test s.Ez_thr[1] == -1.0   # Ez[1] = -2.0 (< 0)
            @test s.Ez_thr[2] == -1.0   # Ez[2] = -0.5
            @test s.Ez_thr[3] == 0.0    # Ez[3] =  0.0 (NOT < 0)
            @test s.Ez_thr[4] == 0.0
            @test s.Ez_thr[5] == 0.0
            @test s.Ez_thr[6] == 0.0
            @test s.Ez_thr[7] == -1.0   # Ez[7] = -3.0
            @test s.Ez_thr[8] == 0.0
        end

        @testset "Ez 与 Ez_thr 都被存 (Ez 用于 hill-climb, Ez_thr 用于 H)" begin
            n = 5
            Ez = popcount_landscape(n; offset=1.5)
            s = QuenchTBHSampler(n, Ez; c_max=1.9)
            @test s.Ez == Ez
            @test all(e -> e == -1.0 || e == 0.0, s.Ez_thr)
        end

        @testset "t custom override + t_grid recomputed + per_sample_oracle" begin
            n = 5
            Ez = popcount_landscape(n; offset=1.5)
            s = QuenchTBHSampler(n, Ez; t=10.0)
            @test s.t == 10.0
            @test isapprox(s.t_grid[1], 10.0 - 1.2; atol=1e-12)
            @test isapprox(s.t_grid[3], 10.0 + 1.2; atol=1e-12)
            @test s.per_sample_oracle == 50    # round(10/0.2)
        end

        @testset "c validation" begin
            n = 5; Ez = popcount_landscape(n; offset=1.5)
            @test_throws ArgumentError QuenchTBHSampler(n, Ez; c_init=-0.1)
            @test_throws ArgumentError QuenchTBHSampler(n, Ez; c_max=-0.5)
            @test_throws ArgumentError QuenchTBHSampler(n, Ez; c_step=0.0)
            @test_throws ArgumentError QuenchTBHSampler(n, Ez; c_step=-0.05)
            @test_throws ArgumentError QuenchTBHSampler(n, Ez;
                c_init=0.5, c_max=0.3)
            # c_max ≥ √n raises (n=5, √5 ≈ 2.236 → c_max=2.5 fails)
            @test_throws ArgumentError QuenchTBHSampler(n, Ez; c_max=2.5)
            # n=4, √4 = 2.0; default c_max=2.0 fails (must be strict <)
            @test_throws ArgumentError QuenchTBHSampler(4,
                popcount_landscape(4; offset=1.5); c_max=2.0)
        end

        @testset "dt / t / K / β validation" begin
            n = 5; Ez = popcount_landscape(n; offset=1.5)
            @test_throws ArgumentError QuenchTBHSampler(n, Ez; dt=0.0)
            @test_throws ArgumentError QuenchTBHSampler(n, Ez; dt=-0.1)
            @test_throws ArgumentError QuenchTBHSampler(n, Ez; t=0.0)
            @test_throws ArgumentError QuenchTBHSampler(n, Ez; t=-1.0)
            # t ≤ 6·dt fails (default dt=0.2 → 6dt = 1.2)
            @test_throws ArgumentError QuenchTBHSampler(n, Ez; t=1.0)
            @test_throws ArgumentError QuenchTBHSampler(n, Ez; t=1.2)   # boundary
            @test_throws ArgumentError QuenchTBHSampler(n, Ez; n_quench_samples=0)
            @test_throws ArgumentError QuenchTBHSampler(n, Ez; n_quench_samples=-1)
            @test_throws ArgumentError QuenchTBHSampler(n, Ez; beta=0.0)
            @test_throws ArgumentError QuenchTBHSampler(n, Ez; beta=-1.0)
        end

        @testset "Ez length mismatch raises" begin
            wrong = popcount_landscape(3)
            @test_throws DimensionMismatch QuenchTBHSampler(5, wrong)
        end

        @testset "per_sample_oracle hardcoded for default + custom t" begin
            n = 5; Ez = popcount_landscape(n; offset=1.5)
            # Default: t = 7·5 = 35, dt = 0.2 → 35/0.2 = 175
            s_default = QuenchTBHSampler(n, Ez)
            @test s_default.per_sample_oracle == 175
            # Custom t = 10, dt = 0.5 → 20
            s_custom = QuenchTBHSampler(n, Ez; t=10.0, dt=0.5)
            @test s_custom.per_sample_oracle == 20
        end
    end

    # =====================================================================
    # 2. CSV schema invariants — 9 cols, cum_counting=0, monotone
    # =====================================================================
    @testset "CSV schema = 9 cols + cum_counting always 0 + cum_total invariants" begin
        n = 5; Ez = popcount_landscape(n; offset=1.5)
        s = QuenchTBHSampler(n, Ez; t=2.0, seed=7)
        _, rows = _run_and_parse_t(s, 0x1F, 5000)

        @test length(rows) ≥ 2
        prev_total = 0
        for cells in rows
            @test length(cells) == 9
            cum_count = parse(Int, cells[6])
            cum_grov  = parse(Int, cells[7])
            cum_class = parse(Int, cells[8])
            cum_tot   = parse(Int, cells[9])
            @test cum_count == 0                            # T-BH 无 QAE
            @test cum_tot == cum_count + cum_grov + cum_class
            @test cum_tot ≥ prev_total                       # 单调
            prev_total = cum_tot
        end
    end

    # =====================================================================
    # 3. 阶段 A 门控 (chain start)
    # =====================================================================
    @testset "阶段 A skipped when starting in solution set (E<0)" begin
        # popcount<2.5 are solutions (Ez<0); z=0 has popcount=0, Ez=-2.5<0
        n = 5; Ez = popcount_landscape(n; offset=2.5)
        s = QuenchTBHSampler(n, Ez; t=2.0, seed=7)
        _, rows = _run_and_parse_t(s, 0, 5000)
        @test length(rows) ≥ 1
        # First row must be a quench row: classical=0, grover ≥ per_sample
        @test parse(Int, rows[1][8]) == 0
        @test parse(Int, rows[1][7]) ≥ s.per_sample_oracle
    end

    @testset "阶段 A fires first when starting above threshold (E≥0)" begin
        # popcount≥2 are E≥0 with offset=1.5; z=0x1F has popcount=5 → E=3.5
        n = 5; Ez = popcount_landscape(n; offset=1.5)
        s = QuenchTBHSampler(n, Ez; t=2.0, seed=7)
        _, rows = _run_and_parse_t(s, 0x1F, 5000)
        @test length(rows) ≥ 1
        # First row: hill-climb (classical=1, grover=0)
        @test parse(Int, rows[1][8]) == 1
        @test parse(Int, rows[1][7]) == 0
    end

    # =====================================================================
    # T15. 阶段 A 单 ring 必探查全部 n 个邻居
    # =====================================================================
    @testset "T15: Hamming-1 邻域全遍历" begin
        n = 5; Ez = popcount_landscape(n; offset=1.5)
        s = QuenchTBHSampler(n, Ez; t=2.0, seed=7)
        _, rows = _run_and_parse_t(s, 0x1F, 5000)
        @test length(rows) ≥ n

        actual = Set{Int}()
        for k in 1:n
            cells = rows[k]
            @test parse(Int, cells[8]) == k
            @test parse(Int, cells[7]) == 0
            push!(actual, parse(Int, cells[3]))
        end
        expected = Set(0x1F ⊻ (1 << i) for i in 0:(n-1))
        @test actual == expected
    end

    # =====================================================================
    # T4. Strict descent — plateau 不接受
    # =====================================================================
    @testset "T4: strict descent (plateau 不接受, 单 ring 后进 quench)" begin
        n = 5; Ez = fill(1.0, 1 << n)            # 全 plateau
        s = QuenchTBHSampler(n, Ez; t=2.0, seed=7)
        _, rows = _run_and_parse_t(s, 0, 5000)
        @test length(rows) ≥ n + 1

        for k in 1:n
            @test _row_event_class_t(rows, k, s.per_sample_oracle) == :hillclimb
        end
        @test _row_event_class_t(rows, n + 1, s.per_sample_oracle) == :quench
    end

    # =====================================================================
    # T5. 阶段 A 退出: hill-climb 拽进解集后必进 quench
    # =====================================================================
    @testset "T5: hill-climb 拽进解集后立即进 quench" begin
        # 起始 0x1F (E=1), 全部 Hamming-1 邻居 E=-1 (一步进解集)
        n = 5; Ez = fill(-1.0, 1 << n); Ez[0x1F + 1] = 1.0
        s = QuenchTBHSampler(n, Ez; t=2.0, seed=7)
        _, rows = _run_and_parse_t(s, 0x1F, 1000)
        @test length(rows) ≥ n + 1

        for k in 1:n
            @test _row_event_class_t(rows, k, s.per_sample_oracle) == :hillclimb
        end
        # 下一行必是 quench (jump 进解集 → 退出 hill-climb)
        @test _row_event_class_t(rows, n + 1, s.per_sample_oracle) == :quench
    end

    # =====================================================================
    # T6. z_pre pivot 跨同 batch 全 K 候选不变
    # =====================================================================
    @testset "T6: z_pre pivot 跨同 batch K 候选共享 (β=∞ 强制全拒)" begin
        # Landscape: z=0 唯一深井 (E=-100), 其他全高 (E=+100); 起始 z=0
        # → 起始 E=-100 < threshold=0 → skip 阶段 A → 直接进 quench batch
        # → 第一 K=5 proposals 必全部 z_pre=0 (单 batch 内 pivot 不变)
        n = 5; Ez = fill(100.0, 1 << n); Ez[1] = -100.0
        s = QuenchTBHSampler(n, Ez;
            c_init=1.0, c_max=2.0, c_step=0.1,
            beta=10.0, t=2.0, seed=11)
        T = 50 * s.per_sample_oracle
        result = run_quench_t_bh_chain!(s, 0, T; threshold=0.0)
        K = s.n_quench_samples
        @test length(result.proposals) ≥ K
        first_batch_pivots = unique(p.current_state for p in result.proposals[1:K])
        @test length(first_batch_pivots) == 1
        @test first_batch_pivots[1] == 0
    end

    # =====================================================================
    # T7. c_local 每次进阶段 B 重置回 c_init
    # =====================================================================
    @testset "T7: c_local 重置 c_init 每次进阶段 B" begin
        n = 5; Ez = popcount_landscape(n; offset=1.5)
        s = QuenchTBHSampler(n, Ez; t=2.0, seed=11)
        run_quench_t_bh_chain!(s, 0x1F, 10000; threshold=0.0)

        @test length(s.c_history) ≥ 1
        # c_history 第一个 entry 必 = c_init (chain 第一个 quench batch 起点)
        @test s.c_history[1] == s.c_init
        # c_init 必出现在 c_history (每次进阶段 B 重置, 至少一次)
        @test s.c_init in s.c_history
        # 不允许出现 c < c_init (escalation 单调升)
        @test all(c -> c ≥ s.c_init, s.c_history)
    end

    # =====================================================================
    # T8. c escalation cap c_max 0.8
    # =====================================================================
    @testset "T8: c escalation 触发 + cap c_max 不超" begin
        # 大 n + 高 c_init + 深井 + 默认 t=7n 长演化 → P(z=0) 散开 →
        # K=5 几乎不命中 z=0 → 全拒 → escalation 路径
        n = 7        # √7 ≈ 2.65, c_max=2.0 < 2.65 OK
        Ez = fill(100.0, 1 << n); Ez[1] = -100.0
        s = QuenchTBHSampler(n, Ez;
            c_init=1.5, c_max=2.0, c_step=0.1,
            beta=10.0, seed=7)         # 用默认 t=49 长演化
        run_quench_t_bh_chain!(s, 0, 200000; threshold=0.0)

        @test !isempty(s.c_history)
        @test maximum(s.c_history) ≤ s.c_max
        @test maximum(s.c_history) > s.c_init
        # 升级路径: {1.5, 1.6, 1.7, 1.8, 1.9, 2.0}
        valid = [1.5, 1.6, 1.7, 1.8, 1.9, 2.0]
        @test all(c -> any(g -> isapprox(c, g; atol=1e-12), valid),
                  s.c_history)
    end

    # =====================================================================
    # T9. P_avg = mean(P_g over t_grid) — pure transverse field closed form
    # =====================================================================
    @testset "T9: P_avg = mean of P_g across 3-point t_grid (pure σ_x closed form)" begin
        # Ez_thr = all 0 (no marked) → diag part 0 → H = B_perp · Σ σ_x
        # qADV's parameterisation: γ = B_perp, α = 1/(1−B_perp).
        # 因 diag 为 0, (1−γ)·α·diag = 0, H 严格为 +γ·Σ σ_x = +B_perp·Σ σ_x.
        # 单 qubit: U(τ) = exp(−i B_perp τ σ_x), |0⟩ → cos(B_perp τ)|0⟩ − i sin(B_perp τ)|1⟩
        # |⟨w|ψ(τ)⟩|² = cos^(2(n−popcount(w)))(B_perp τ) · sin^(2 popcount(w))(B_perp τ)
        # (sign of σ_x doesn't affect probabilities)
        n = 3
        Ez = fill(1.0, 1 << n)        # all ≥ 0 → Ez_thr = all 0
        s = QuenchTBHSampler(n, Ez;
            c_init=1.0, c_max=1.0, c_step=0.05,    # 锁 c=1 不 escalate
            t=2.0, dt=0.2,
            beta=1.0, seed=42)
        sqrt3 = sqrt(3.0)
        B_perp = 1.0 / sqrt3

        P_avg_recorded = zeros(1 << n)
        run_quench_t_bh_chain!(s, 0, 1000;
            threshold=-1.0,                  # Ez=1 ≥ -1 → hill-climb 进, 但 plateau 不下降
            record_first_P_avg=P_avg_recorded)

        function expected_P_at(w::Int, τ::Float64, n::Int, B::Float64)
            angle = B * τ
            k_one  = count_ones(w)
            k_zero = n - k_one
            return cos(angle)^(2*k_zero) * sin(angle)^(2*k_one)
        end
        # t_grid = [0.8, 2.0, 3.2]
        for w in 0:((1 << n) - 1)
            expected = (expected_P_at(w, 0.8, n, B_perp) +
                        expected_P_at(w, 2.0, n, B_perp) +
                        expected_P_at(w, 3.2, n, B_perp)) / 3
            @test isapprox(P_avg_recorded[w + 1], expected; atol=1e-6)
        end
    end

    # =====================================================================
    # T10/T11 合并. MH 公式双极限
    # =====================================================================
    @testset "T10/T11: MH 公式 (β→0 立即接受+break, β→∞ 全拒升级)" begin
        @testset "β→0 + flat Ez: 第一候选 ΔE=0 立即接受 break (1 行/batch)" begin
            n = 5; Ez = fill(1.0, 1 << n)            # 全 plateau
            s = QuenchTBHSampler(n, Ez; beta=1e-12, t=2.0, seed=7)
            _, rows = _run_and_parse_t(s, 0x1F, 1000)

            n_quench = count(i -> _row_event_class_t(rows, i, s.per_sample_oracle) == :quench,
                             1:length(rows))
            n_climb  = count(i -> _row_event_class_t(rows, i, s.per_sample_oracle) == :hillclimb,
                             1:length(rows))
            n_illegal = length(rows) - n_quench - n_climb
            @test n_illegal == 0
            @test n_climb ≥ n

            # 关键 invariant: 每 quench batch 写 1 行 (β≈0 总接受首候选).
            last_grov = parse(Int, rows[end][7])
            @test last_grov == n_quench * s.per_sample_oracle
        end

        @testset "β→∞ + 高 ΔE: 5 全拒 → escalate (validates reject-side)" begin
            # n=5, 唯一深井 z=0 (E=-100); 起始 z=0; threshold=-1 仍跳过 hill-climb;
            # K=5 候选大都 z≠0 (P_avg 平摊), ΔE=+200 全拒.
            n = 5; Ez = fill(100.0, 1 << n); Ez[1] = -100.0
            s = QuenchTBHSampler(n, Ez;
                c_init=1.0, c_max=2.0, c_step=0.1,
                beta=10.0, t=2.0, seed=42)
            T = s.n_quench_samples * s.per_sample_oracle
            _, rows = _run_and_parse_t(s, 0, T; threshold=-1.0)
            @test length(rows) == s.n_quench_samples
            for i in 1:length(rows)
                @test _row_event_class_t(rows, i, s.per_sample_oracle) == :quench
            end
        end
    end

    # =====================================================================
    # T13. first_hit_index 强制必命中
    # =====================================================================
    @testset "T13: first_hit_index 强制必命中" begin
        # 起始 z=1 (E=1), 邻居 z=0 是唯一解 (E=-1). hill-climb 第一 ring 中
        # bit_i=0 给邻居 1⊻1=0 (解), 必在 step 1 命中.
        n = 5; Ez = fill(1.0, 1 << n); Ez[1] = -1.0
        sset = Set([0])
        s = QuenchTBHSampler(n, Ez; t=2.0, seed=42)
        result = run_quench_t_bh_chain!(s, 1, 1000;
            solution_set=sset, threshold=0.0)

        @test result.first_hit_index !== nothing
        @test result.first_hit_index == 1
        @test result.samples[result.first_hit_index] == 0
    end

    # =====================================================================
    # T14. mixed-path: hill-climb + quench rows 都出现
    # =====================================================================
    @testset "T14: 行事件 invariant + 强制 mixed-path" begin
        n = 5; Ez = popcount_landscape(n; offset=1.5)
        s = QuenchTBHSampler(n, Ez; t=2.0, seed=7)
        _, rows = _run_and_parse_t(s, 0x1F, 5000)
        @test length(rows) ≥ 2

        event_types = Set{Symbol}()
        for i in 1:length(rows)
            cls = _row_event_class_t(rows, i, s.per_sample_oracle)
            @test cls != :illegal
            push!(event_types, cls)
        end
        @test :quench in event_types
        @test :hillclimb in event_types
    end

    # =====================================================================
    # T16. per-iteration gating: quench → E≥0 → re-enter hill-climb
    # =====================================================================
    @testset "T16: per-iteration 阶段 A gating (跨多次进退)" begin
        n = 5; Ez = popcount_landscape(n; offset=1.5)
        s = QuenchTBHSampler(n, Ez; t=2.0, seed=11)
        _, rows = _run_and_parse_t(s, 0x1F, 10000)

        # 找证据: 存在某 row k 是 quench (E_z ≥ 0), row k+1 是 hill-climb.
        # 这证明 gating 是 per-iteration, 不是 chain-start lock-in.
        found = false
        for k in 1:(length(rows) - 1)
            cls_k  = _row_event_class_t(rows, k,   s.per_sample_oracle)
            cls_k1 = _row_event_class_t(rows, k+1, s.per_sample_oracle)
            E_z_k  = parse(Float64, rows[k][4])
            if cls_k == :quench && E_z_k ≥ 0.0 && cls_k1 == :hillclimb
                found = true
                break
            end
        end
        @test found
    end

    # =====================================================================
    # 审计补漏 A1. c_local 跨 batch 重置 (不止 chain 起点的第一 batch)
    # =====================================================================
    @testset "审计 A1: c_local 跨多 batch 重置, 而非单次起点行为" begin
        # 长 chain 跨多 阶段 B 入口. 漏点: bug "c_local 在 batch 间残留" 仍然让
        # c_init 出现在 history[1]; 单次出现不能区分单 batch vs 多 batch reset.
        # 强测: c_init 必出现 ≥ 2 次 (chain 至少跨过 2 个 阶段 B 入口).
        n = 5; Ez = popcount_landscape(n; offset=1.5)
        s = QuenchTBHSampler(n, Ez; t=2.0, seed=11)
        run_quench_t_bh_chain!(s, 0x1F, 50000; threshold=0.0)
        n_resets = count(c -> c == s.c_init, s.c_history)
        @test n_resets ≥ 2     # 至少 2 个 阶段 B 入口都从 c_init 起步
    end

    # =====================================================================
    # 审计补漏 A2. hill-climb 看连续 Ez (多步下降) — 锁 "用 Ez 不是 Ez_thr"
    # =====================================================================
    @testset "审计 A2: hill-climb 多步下降证明用连续 Ez, 不是二值化 Ez_thr" begin
        # popcount_landscape with offset=2.5: Ez = popcount − 2.5
        # 起始 0x1F (popcount 5, Ez=2.5). Ez 单调梯度 2.5→1.5→0.5→-0.5
        # 应 3 步下降 (3·n=15 hill-climb queries) 进入解集 (popcount 2, Ez=-0.5<0).
        #
        # 漏点 bug: hill-climb 用 Ez_thr — 在 Ez≥0 整段 Ez_thr ≡ 0, 单 ring
        # (n=5 行) 后无法下降, 立刻退到 quench.
        n = 5; Ez = popcount_landscape(n; offset=2.5)
        s = QuenchTBHSampler(n, Ez; t=2.0, seed=11)
        _, rows = _run_and_parse_t(s, 0x1F, 1000)

        hillclimb_count = 0
        for i in 1:length(rows)
            cls = _row_event_class_t(rows, i, s.per_sample_oracle)
            if cls == :hillclimb
                hillclimb_count += 1
            elseif cls == :quench
                break
            end
        end
        # ≥ 2·n 行证明 ≥ 2 个 ring (multi-step descent 在 Ez≥0 区段);
        # 二值化 Ez_thr bug 给 ≤ n 行单 ring.
        @test hillclimb_count ≥ 2 * n
    end

    # =====================================================================
    # 审计补漏 A3. t_grid offset = 6·dt 在自定义 dt 下也成立
    # =====================================================================
    @testset "审计 A3: t_grid offset = 6·dt 在自定义 dt 下成立" begin
        n = 5; Ez = popcount_landscape(n; offset=1.5)
        # dt=0.1 → offset = 0.6; t=10 → t_grid = [9.4, 10, 10.6]
        s1 = QuenchTBHSampler(n, Ez; t=10.0, dt=0.1)
        @test isapprox(s1.t_grid[1], 10.0 - 0.6; atol=1e-12)
        @test isapprox(s1.t_grid[3], 10.0 + 0.6; atol=1e-12)
        # dt=0.05 → offset = 0.3; t=5 → t_grid = [4.7, 5, 5.3]
        s2 = QuenchTBHSampler(n, Ez; t=5.0, dt=0.05)
        @test isapprox(s2.t_grid[1], 5.0 - 0.3; atol=1e-12)
        @test isapprox(s2.t_grid[3], 5.0 + 0.3; atol=1e-12)
    end

    # =====================================================================
    # 审计补漏 A4. Ez_thr 真正传入 Trotter (P_avg 因 marked detuning 改变)
    # =====================================================================
    @testset "审计 A4: Ez_thr 真传入 Trotter — marked detuning 改 P_avg" begin
        # 两 chain 同 n / c / t / z_pre, 唯一差: Ez_thr 是否含 marked 状态.
        # 期望: 含 marked z_pre 的 chain 因 detuning, P(z_pre) 比无 marked 的高.
        n = 4; sqrt_n = sqrt(4.0)
        # Run A: 唯一深井 z=0 (Ez<0), 其他 Ez=1 → Ez_thr[1]=-1, 其他 0
        Ez_marked = fill(1.0, 1 << n); Ez_marked[1] = -1.0
        s_A = QuenchTBHSampler(n, Ez_marked;
            c_init=1.0, c_max=1.5, c_step=0.1,
            t=2.0, dt=0.2, beta=1.0, seed=42)
        @test s_A.Ez_thr[1] == -1.0     # 确认 marked
        # Run B: 全 plateau Ez=1, 无 marked → Ez_thr ≡ 0
        Ez_unmarked = fill(1.0, 1 << n)
        s_B = QuenchTBHSampler(n, Ez_unmarked;
            c_init=1.0, c_max=1.5, c_step=0.1,
            t=2.0, dt=0.2, beta=1.0, seed=42)
        @test all(==(0.0), s_B.Ez_thr)

        P_A = zeros(1 << n)
        P_B = zeros(1 << n)
        # threshold=-1 让 hill-climb 都进 (Ez=-1<-1 false / Ez=1≥-1 true)
        # Run A: z_pre=0 (Ez=-1, current_E < threshold=-1 false ⇒ skip hill-climb)
        # 不对 — Ez=-1 ≥ -1 是 true. threshold=-2 才 skip.
        run_quench_t_bh_chain!(s_A, 0, 1000; threshold=-2.0,
            record_first_P_avg=P_A)
        run_quench_t_bh_chain!(s_B, 0, 1000; threshold=-2.0,
            record_first_P_avg=P_B)

        # 关键: detuning 抑制 |z=0⟩ 出去的转移 → P_A(z=0) > P_B(z=0)
        # 若 Ez_thr 没传到 Trotter, 两 P_avg 完全相同 → 测试 fail.
        @test P_A[1] > P_B[1] + 0.01    # detuning 给非琐碎差异
    end

    # =====================================================================
    # 审计补漏 A5. record_first_P_avg length 不匹配抛 DimensionMismatch
    # =====================================================================
    @testset "审计 A5: record_first_P_avg length mismatch 抛 DimensionMismatch" begin
        n = 4; Ez = popcount_landscape(n; offset=1.5)
        s = QuenchTBHSampler(n, Ez; t=2.0, c_max=1.9)
        wrong_buf = zeros(1 << (n - 1))    # 长度错 (2^3 = 8 ≠ 16)
        @test_throws DimensionMismatch run_quench_t_bh_chain!(
            s, 0xF, 100; record_first_P_avg=wrong_buf)
    end
end
