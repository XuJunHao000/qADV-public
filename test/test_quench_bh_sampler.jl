"""
Tests for `QuenchBHSampler` + `run_quench_bh_chain!` (new spec 2026-04-28:
time-smoothed avg evolution + 5-sample MH escalation + γ cap).

Phase 0 from DESIGN_Quench-BH零科学漏洞测试方案_2026-04-28.md, scope-trimmed
to the science-critical subset (defensive / boundary tests intentionally
excluded; user explicit instruction "重点是科学性, 不是防御性").

Covers:
  - Ctor: defaults, validation throws, frobenius_alpha hand-calc, N_QAE
    hardcoded ground truth (Trap C closer, replaces formula-reuse test),
    per_sample_oracle hardcoded
  - Helper: _sample_from_probabilities i.i.d. distribution correctness (T1)
  - CSV schema 9 columns + cum_total invariants
  - 阶段 A gating: chain start (E<0 vs E≥0) + strict descent (T4) +
    退出条件 (T5) + 邻域全遍历 (T15) + per-iteration gating (T16)
  - 阶段 B: z_pre pivot fixed (T6) + γ reset (T7) + γ cap 0.8 (T8) +
    time-smoothed P_avg (T9, γ=1 closed form) + MH formula double-limit
    (T10) + acceptance break (T11)
  - SamplerResult: first_hit forced-hit (T13) + mixed-path interleaving
    (T14)
"""

using Test
using Random
using Statistics
using qADV
using qADV: _sample_from_probabilities


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

"E(z) = popcount(z) − offset; with `offset > 0`, popcount(z)<offset states
are solutions (E<0). offset=0 places no state in the solution set."
function popcount_landscape(n::Int; offset::Real = 0.0)::Vector{Float64}
    N = 1 << n
    Ez = Vector{Float64}(undef, N)
    @inbounds for z in 0:(N - 1)
        Ez[z + 1] = Float64(count_ones(z)) - Float64(offset)
    end
    Ez
end

const CSV_HEADER = "seed,step,z,E_z,is_solution,cum_oracle_counting,cum_oracle_grover,cum_oracle_classical,cum_oracle_total"

"Run a chain and return the parsed CSV rows (header dropped)."
function _run_and_parse(s::QuenchBHSampler, init::Integer, T::Integer;
                       threshold::Float64=0.0,
                       solution_set::Union{Set{Int},Nothing}=nothing,
                       record_first_P_avg::Union{Vector{Float64},Nothing}=nothing)
    io = IOBuffer()
    println(io, CSV_HEADER)
    result = run_quench_bh_chain!(s, init, T;
        io=io, seed_for_csv=1, threshold=threshold,
        solution_set=solution_set,
        record_first_P_avg=record_first_P_avg)
    lines = split(strip(String(take!(io))), '\n')
    @assert lines[1] == CSV_HEADER
    rows = [split(line, ',') for line in lines[2:end]]
    return result, rows
end

"Per-row delta of (cum_grover, cum_classical) — classifies row as quench / hill-climb."
function _row_event_class(rows, i::Int, per_sample::Int)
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

@testset "Quench-BH sampler (new spec 2026-04-28)" begin

    # =====================================================================
    # 1. Ctor — defaults + validation + hardcoded ground truth
    # =====================================================================
    @testset "ctor invariants" begin

        @testset "default fields" begin
            n = 6
            Ez = popcount_landscape(n)
            s = QuenchBHSampler(n, Ez; seed=42)
            @test s.n_qubits == n
            @test s.gamma_init == 0.3
            @test s.gamma_step == 0.1
            @test s.gamma_max == 0.8
            @test s.t_grid == [7.0, 8.0, 9.0]
            @test s.dt == 0.2
            @test s.n_quench_samples == 5
            @test s.beta == 1.0
            @test s.qae_relative_precision == 0.1
            @test s.frobenius_alpha > 0.0
            @test s.n_qae > 0
            @test s.per_sample_oracle == 40   # mean(t_grid)/dt = 8/0.2
            @test isempty(s.gamma_history)
        end

        @testset "γ validation" begin
            n = 4; Ez = popcount_landscape(n)
            @test_throws ArgumentError QuenchBHSampler(n, Ez; gamma_init=-0.1)
            @test_throws ArgumentError QuenchBHSampler(n, Ez; gamma_init=1.1)
            @test_throws ArgumentError QuenchBHSampler(n, Ez; gamma_max=1.5)
            @test_throws ArgumentError QuenchBHSampler(n, Ez; gamma_step=0.0)
            @test_throws ArgumentError QuenchBHSampler(n, Ez;
                gamma_init=0.5, gamma_max=0.3)
        end

        @testset "dt / t_grid / K / β / δ validation" begin
            n = 4; Ez = popcount_landscape(n)
            @test_throws ArgumentError QuenchBHSampler(n, Ez; dt=0.0)
            @test_throws ArgumentError QuenchBHSampler(n, Ez; t_grid=Float64[])
            @test_throws ArgumentError QuenchBHSampler(n, Ez; t_grid=[7.0, -1.0])
            @test_throws ArgumentError QuenchBHSampler(n, Ez; t_grid=[9.0, 7.0])
            @test_throws ArgumentError QuenchBHSampler(n, Ez; n_quench_samples=0)
            @test_throws ArgumentError QuenchBHSampler(n, Ez; beta=0.0)
            @test_throws ArgumentError QuenchBHSampler(n, Ez; qae_relative_precision=0.0)
        end

        @testset "Ez length mismatch raises" begin
            wrong = popcount_landscape(3)
            @test_throws DimensionMismatch QuenchBHSampler(4, wrong)
        end

        @testset "frobenius_alpha = √(n·N) / ‖Ez‖₂" begin
            n = 2; Ez = Float64[1.0, 2.0, 3.0, 4.0]
            s = QuenchBHSampler(n, Ez)
            @test isapprox(s.frobenius_alpha, sqrt(8) / sqrt(30); atol=1e-12)
        end

        @testset "N_QAE hardcoded from BHMT 2002 公式 (Trap C closer)" begin
            # Hand-compute, no test-side formula reuse.
            #
            # Case 1: â = 0.25 exact
            #   n=2, Ez=[2,0,0,0] → Ez²=[4,0,0,0] → mean=1, max=4, â=0.25
            #   N_QAE = ⌈2π / (0.1·√0.25)⌉ = ⌈2π/0.05⌉ = ⌈40π⌉ = ⌈125.664⌉ = 126
            s1 = QuenchBHSampler(2, Float64[2.0, 0.0, 0.0, 0.0];
                                 qae_relative_precision=0.1)
            @test s1.n_qae == 126

            # Case 2: â = 0.5 exact
            #   n=2, Ez=[1,0,0,1] → Ez²=[1,0,0,1] → mean=0.5, max=1, â=0.5
            #   N_QAE = ⌈2π / (0.1·√0.5)⌉ = ⌈2π/0.07071⌉ = ⌈88.857⌉ = 89
            s2 = QuenchBHSampler(2, Float64[1.0, 0.0, 0.0, 1.0];
                                 qae_relative_precision=0.1)
            @test s2.n_qae == 89

            # Case 3: tighter δ multiplies cost
            #   â = 0.25, δ = 0.05 → ⌈2π/(0.05·0.5)⌉ = ⌈80π⌉ = ⌈251.327⌉ = 252
            s3 = QuenchBHSampler(2, Float64[2.0, 0.0, 0.0, 0.0];
                                 qae_relative_precision=0.05)
            @test s3.n_qae == 252

            # Case 4: Ez 全 0 fallback (max_sq=0 → â=1.0)
            #   N_QAE = ⌈2π/(0.1·1.0)⌉ = ⌈20π⌉ = ⌈62.832⌉ = 63
            s4 = QuenchBHSampler(2, zeros(4); qae_relative_precision=0.1)
            @test s4.n_qae == 63
        end

        @testset "per_sample_oracle hardcoded for default + custom t_grid" begin
            n = 4; Ez = popcount_landscape(n)
            # Default: mean([7,8,9])/0.2 = 8/0.2 = 40
            s_default = QuenchBHSampler(n, Ez)
            @test s_default.per_sample_oracle == 40
            # Custom: mean([1,2,3,4])/0.1 = 2.5/0.1 = 25
            s_custom = QuenchBHSampler(n, Ez; t_grid=[1.0, 2.0, 3.0, 4.0], dt=0.1)
            @test s_custom.per_sample_oracle == 25
        end
    end

    # =====================================================================
    # T1. _sample_from_probabilities — i.i.d. weighted sampling
    # =====================================================================
    @testset "T1: _sample_from_probabilities helper" begin
        rng = MersenneTwister(42)

        @testset "P 全在 idx 0" begin
            samples = _sample_from_probabilities([1.0, 0.0, 0.0], 10000; rng=rng)
            @test all(==(0), samples)
        end

        @testset "P 全在末尾 idx" begin
            samples = _sample_from_probabilities([0.0, 0.0, 1.0], 10000; rng=rng)
            @test all(==(2), samples)
        end

        @testset "P 不归一 — 按权重比例抽" begin
            # P=[0.1, 0.4], sum=0.5; 期望 0:20%, 1:80%
            samples = _sample_from_probabilities([0.1, 0.4], 100000; rng=rng)
            counts = [count(==(i), samples) for i in 0:1]
            @test isapprox(counts[1] / 100000, 0.2; atol=0.01)
            @test isapprox(counts[2] / 100000, 0.8; atol=0.01)
        end

        @testset "偏倚 3-bin 分布" begin
            samples = _sample_from_probabilities([0.3, 0.3, 0.4], 100000; rng=rng)
            counts = [count(==(i), samples) for i in 0:2]
            @test isapprox(counts[1] / 100000, 0.3; atol=0.01)
            @test isapprox(counts[2] / 100000, 0.3; atol=0.01)
            @test isapprox(counts[3] / 100000, 0.4; atol=0.01)
        end

        @testset "全 0 P 触发 error" begin
            @test_throws ErrorException _sample_from_probabilities(
                [0.0, 0.0, 0.0], 1; rng=rng)
        end
    end

    # =====================================================================
    # 2. CSV schema invariants
    # =====================================================================
    @testset "CSV schema = 9 columns + cum_total invariants" begin
        n = 4; Ez = popcount_landscape(n)
        s = QuenchBHSampler(n, Ez; seed=7)
        _, rows = _run_and_parse(s, 0xF, 5000)

        @test length(rows) ≥ 2
        prev_total = 0
        for cells in rows
            @test length(cells) == 9
            cum_count = parse(Int, cells[6])
            cum_grov  = parse(Int, cells[7])
            cum_class = parse(Int, cells[8])
            cum_tot   = parse(Int, cells[9])
            @test cum_count == s.n_qae                 # S14/S34
            @test cum_tot == cum_count + cum_grov + cum_class   # S32
            @test cum_tot ≥ prev_total                  # S33
            prev_total = cum_tot
        end
    end

    # =====================================================================
    # 3. 阶段 A 门控 (chain start)
    # =====================================================================
    @testset "阶段 A skipped when starting in solution set (E<0)" begin
        n = 4; Ez = popcount_landscape(n; offset=1.5)
        s = QuenchBHSampler(n, Ez; seed=7)
        _, rows = _run_and_parse(s, 0, 4000)
        @test length(rows) ≥ 1
        # First row must be a quench row: classical=0, grover ≥ per_sample
        @test parse(Int, rows[1][8]) == 0
        @test parse(Int, rows[1][7]) ≥ s.per_sample_oracle
    end

    @testset "阶段 A fires first when starting above threshold (E≥0)" begin
        n = 4; Ez = popcount_landscape(n)
        s = QuenchBHSampler(n, Ez; seed=7)
        _, rows = _run_and_parse(s, 0xF, 5000)
        @test length(rows) ≥ 1
        # First row must be a hill-climb row: classical=1, grover=0
        @test parse(Int, rows[1][8]) == 1
        @test parse(Int, rows[1][7]) == 0
    end

    # =====================================================================
    # T15. 阶段 A 单 ring 必探查全部 n 个邻居
    # =====================================================================
    @testset "T15: Hamming-1 邻域全遍历" begin
        n = 4; Ez = popcount_landscape(n)         # 起始 0xF E=4 ≥ 0 触发 hill-climb
        s = QuenchBHSampler(n, Ez; seed=7)
        _, rows = _run_and_parse(s, 0xF, 5000)
        @test length(rows) ≥ n

        # 前 n 行是第一 ring; z 字段必须覆盖 0xF⊻(1<<bit_i) for bit_i = 0..n-1 全集
        actual = Set{Int}()
        for k in 1:n
            cells = rows[k]
            # 必须是 hill-climb 行
            @test parse(Int, cells[8]) == k       # cum_classical = k after k-th query
            @test parse(Int, cells[7]) == 0
            push!(actual, parse(Int, cells[3]))
        end
        expected = Set(0xF ⊻ (1 << i) for i in 0:(n-1))
        @test actual == expected
    end

    # =====================================================================
    # T4. Strict descent — plateau 不接受
    # =====================================================================
    @testset "T4: strict descent (plateau 不接受, 单 ring 后进 quench)" begin
        n = 4; Ez = fill(1.0, 1 << n)               # 全 plateau, 无任何下降可能
        s = QuenchBHSampler(n, Ez; seed=7)
        _, rows = _run_and_parse(s, 0, 5000)
        @test length(rows) ≥ n + 1

        # 第一 ring: n 行 hill-climb; 之后直接进 quench (不允许第二 ring)
        for k in 1:n
            @test _row_event_class(rows, k, s.per_sample_oracle) == :hillclimb
        end
        @test _row_event_class(rows, n + 1, s.per_sample_oracle) == :quench
    end

    # =====================================================================
    # T5. 阶段 A 退出: hill-climb 拽进解集后必进 quench
    # =====================================================================
    @testset "T5: hill-climb 拽进解集后立即进 quench" begin
        # 起始 0xF (E=1), 全部 Hamming-1 邻居 E=-1 (一步进解集)
        n = 4; Ez = fill(-1.0, 1 << n); Ez[0xF + 1] = 1.0
        s = QuenchBHSampler(n, Ez; seed=7)
        _, rows = _run_and_parse(s, 0xF, 1000)
        @test length(rows) ≥ n + 1

        # 第一 ring (n 行 hill-climb); best=任意邻居 (-1<1) → jump 进解集 → 退出 hill-climb
        for k in 1:n
            @test _row_event_class(rows, k, s.per_sample_oracle) == :hillclimb
        end
        # 下一行必是 quench (不允许第二 ring)
        @test _row_event_class(rows, n + 1, s.per_sample_oracle) == :quench
    end

    # =====================================================================
    # T6. z_pre pivot 跨同 batch 全 K 候选不变
    # =====================================================================
    @testset "T6: z_pre pivot 跨同 batch K 候选共享 (β=∞ 强制全拒)" begin
        # Landscape: z=0 唯一深井 (E=-100), 其他全高 (E=+100); 起始 z=0
        # → z_pre = 0; 任何 sample z≠0 给 ΔE=200, exp(-10·200)≈0, reject
        # sample z=0 给 ΔE=0, accept break (但 z=0 P 极小, 大部分 batch 全拒)
        n = 4; Ez = fill(100.0, 1 << n); Ez[1] = -100.0
        s = QuenchBHSampler(n, Ez;
            gamma_init=0.3, gamma_max=0.8, gamma_step=0.1,
            beta=10.0, seed=11)
        # 跑足够 budget 让前几个 batch 跑完 (γ escalate)
        T = s.n_qae + 50 * s.per_sample_oracle
        result = run_quench_bh_chain!(s, 0, T; threshold=0.0)

        # proposals 来自 quench batches (全 K 候选 each batch); current_state 字段
        # 在同一 batch 内必相同。鉴于 chain 只可能在 z=0 (起始) 或某个被接受的 z_i:
        # batches 之间 pivot 可不同; 但**单 batch 内**全部 K proposals 必共享。
        # 用第一个 K=5 proposals (来自第一 batch, 必是从 z_pre=0 出发):
        K = s.n_quench_samples
        @test length(result.proposals) ≥ K
        first_batch_pivots = unique(p.current_state for p in result.proposals[1:K])
        @test length(first_batch_pivots) == 1
        @test first_batch_pivots[1] == 0
    end

    # =====================================================================
    # T7. γ_local 每次进阶段 B 重置回 γ_init
    # =====================================================================
    @testset "T7: γ_local 重置 γ_init=0.3 每次进阶段 B" begin
        # 起始 0xF (E≥0) 触发 hill-climb → quench → ...; 跨长 chain 多个 阶段 B
        n = 4; Ez = popcount_landscape(n)
        s = QuenchBHSampler(n, Ez; seed=11)
        run_quench_bh_chain!(s, 0xF, 10000; threshold=0.0)

        # γ_history 至少 2 次 entries (chain 至少跨过 1 个完整 quench batch)
        @test length(s.gamma_history) ≥ 1
        # 每次进 quench inner loop 顶部记录的 γ_local 起点必须 = γ_init
        # 但中间也会有 escalation 后的 γ (0.4, 0.5 ...). 关键 invariant:
        # γ_history 第一个 entry 必 = γ_init (chain 第一个 quench batch 起点)
        @test s.gamma_history[1] == s.gamma_init
        # 任何 γ 跌回 0.3 都对应一次新阶段 B 入口; 即 γ_history 至少包含一次 0.3
        @test 0.3 in s.gamma_history
        # 不允许出现 γ < γ_init (escalation 单调升)
        @test all(γ -> γ ≥ s.gamma_init, s.gamma_history)
    end

    # =====================================================================
    # T8. γ escalation cap 0.8
    # =====================================================================
    @testset "T8: γ escalation 触发 + cap 0.8 不超" begin
        # 大 n + 高 γ_init + 深井 → P_avg(z_pre) 极小 → K=5 全拒概率高 →
        # γ_history 积累 escalation 路径
        n = 8
        Ez = fill(100.0, 1 << n); Ez[1] = -100.0
        s = QuenchBHSampler(n, Ez;
            gamma_init=0.5, gamma_max=0.8, gamma_step=0.1,
            beta=10.0, seed=7)
        run_quench_bh_chain!(s, 0, 200000; threshold=0.0)

        @test !isempty(s.gamma_history)
        @test maximum(s.gamma_history) ≤ s.gamma_max         # cap 不超
        @test maximum(s.gamma_history) > s.gamma_init        # 至少 escalate 一次
        # 升级路径每个 γ ∈ {0.5, 0.6, 0.7, 0.8}
        valid = [0.5, 0.6, 0.7, 0.8]
        @test all(γ -> any(g -> isapprox(γ, g; atol=1e-12), valid),
                  s.gamma_history)
    end

    # =====================================================================
    # T9. P_avg = (P_7 + P_8 + P_9) / 3 — γ=1 closed form
    # =====================================================================
    @testset "T9: P_avg = mean of P_g across t_grid (γ=1 closed form)" begin
        # γ=1 时 H = horizontal field only (对角部分 (1-γ)·α·... = 0).
        # 从 |z_pre⟩ 出发演化时间 t, qubit i 处于 cos(t)|z_{i,pre}⟩ - i sin(t)|¬z_{i,pre}⟩
        # |⟨w|ψ(t)⟩|² = ∏_i [cos²(t) if w_i = z_{i,pre} else sin²(t)]
        # 取 z_pre = 0 (n=3): 全部 bit = 0
        #   |⟨w|ψ(t)⟩|² = cos^(2k)(t) · sin^(2(n-k))(t),  k = 该状态中 0-bit 数
        #             = cos^(2(n - popcount(w)))(t) · sin^(2·popcount(w))(t)
        n = 3
        Ez = zeros(1 << n)        # 对角 0 不影响 (γ=1)
        s = QuenchBHSampler(n, Ez;
            gamma_init=1.0, gamma_max=1.0, gamma_step=0.05,
            t_grid=[7.0, 8.0, 9.0], dt=0.2,
            seed=42)

        P_avg_recorded = zeros(1 << n)
        run_quench_bh_chain!(s, 0, 10000;
            threshold=-1.0,                          # 防 chain 命中 sset 干扰
            record_first_P_avg=P_avg_recorded)

        function expected_P_at(w::Int, t::Float64, n::Int)
            k_one = count_ones(w)
            k_zero = n - k_one
            return cos(t)^(2*k_zero) * sin(t)^(2*k_one)
        end
        for w in 0:((1 << n) - 1)
            expected = (expected_P_at(w, 7.0, n) +
                        expected_P_at(w, 8.0, n) +
                        expected_P_at(w, 9.0, n)) / 3
            @test isapprox(P_avg_recorded[w + 1], expected; atol=1e-6)
        end
    end

    # =====================================================================
    # T10 + T11 合并. MH 公式双极限 + 接受 break
    # =====================================================================
    @testset "T10/T11: MH 公式 (β→0 立即接受+break, β→∞ 全拒升级)" begin
        @testset "β→0 + flat Ez: 第一候选 ΔE=0 立即接受 break (1 行/batch)" begin
            # 起始进解集 (offset 让 Ez<0 全为解), 跳过 hill-climb, 直接 quench.
            # 实际更稳的 setup: 起始进 hill-climb (E≥0), plateau 1 ring 后进 quench;
            # plateau Ez=1 全 ≥ threshold=0 → 不进解集; quench batch 内 ΔE=0
            # 总走 ≤0 分支 accept, 第一候选立刻 break.
            n = 4; Ez = fill(1.0, 1 << n)            # 全 plateau, 无解
            s = QuenchBHSampler(n, Ez; beta=1e-12, seed=7)
            _, rows = _run_and_parse(s, 0xF, 1000)

            # 第一 ring n=4 行 hill-climb; 之后每 batch 1 行 quench (β≈0 → ΔE 任何
            # 值 r < exp(-β·ΔE)→1 接受); 整 chain 行 = n + n_quench_batches × 1
            n_quench = count(i -> _row_event_class(rows, i, s.per_sample_oracle) == :quench,
                             1:length(rows))
            n_climb  = count(i -> _row_event_class(rows, i, s.per_sample_oracle) == :hillclimb,
                             1:length(rows))
            n_illegal = length(rows) - n_quench - n_climb
            @test n_illegal == 0   # 所有行合法分类
            @test n_climb ≥ n      # 至少第一 ring

            # 关键 invariant: 每 quench batch 写 1 行 (不是 K=5 行).
            # cum_oracle_grover_final = n_quench × per_sample_oracle.
            last_grov = parse(Int, rows[end][7])
            @test last_grov == n_quench * s.per_sample_oracle
        end

        @testset "β→∞ + 高 ΔE: 5 全拒 → escalate (validates T10 reject-side)" begin
            # 已由 T8 (γ cap 0.8) 验证: β=10 + 深井 强制全拒升级.
            # 这里加一个独立 check: cum_oracle_grover 增量必为 K × per_sample
            # (5 全拒 batch 写满 K 行).
            n = 3; Ez = fill(100.0, 1 << n); Ez[1] = -100.0
            s = QuenchBHSampler(n, Ez;
                gamma_init=0.3, gamma_max=0.8, gamma_step=0.1,
                beta=10.0, seed=42)
            # 跑短 chain 让第一 batch 完成 (5 全拒)
            T = s.n_qae + s.n_quench_samples * s.per_sample_oracle
            _, rows = _run_and_parse(s, 0, T; threshold=-1.0)
            # 起始 z=0 (E=-100 < threshold=-1 但 threshold=-1 跟 E=-100 不矛盾);
            # 实际上 z=0 仍 E<threshold so `current_E ≥ threshold` 为 false →
            # 跳过 hill-climb → quench。第一 batch 5 候选大部分 z≠0 (P_avg 平摊),
            # ΔE = +200 全部 reject.
            @test length(rows) == s.n_quench_samples
            for i in 1:length(rows)
                @test _row_event_class(rows, i, s.per_sample_oracle) == :quench
            end
        end
    end

    # =====================================================================
    # T13. first_hit_index 强制必命中 + 无条件 assert
    # =====================================================================
    @testset "T13: first_hit_index 强制必命中" begin
        # 起始 z=1, 邻居 z=0 是唯一解 (E=-1). hill-climb 第一 ring 中 bit_i=0 给
        # 邻居 1⊻1=0 (解), 必在 step 1 命中.
        n = 3; Ez = fill(1.0, 1 << n); Ez[1] = -1.0
        sset = Set([0])
        s = QuenchBHSampler(n, Ez; seed=42)
        result = run_quench_bh_chain!(s, 1, 1000;
            solution_set=sset, threshold=0.0)

        @test result.first_hit_index !== nothing
        @test result.first_hit_index == 1     # 第一行就命中 (bit_i=0 是 ring 第一个)
        @test result.samples[result.first_hit_index] == 0
    end

    # =====================================================================
    # T14. mixed-path: hill-climb + quench rows 都出现
    # =====================================================================
    @testset "T14: 行事件 invariant + 强制 mixed-path" begin
        n = 4; Ez = popcount_landscape(n)         # 起始 0xF E=4 ≥ 0 触发 hill-climb
        s = QuenchBHSampler(n, Ez; seed=7)
        _, rows = _run_and_parse(s, 0xF, 5000)
        @test length(rows) ≥ 2

        event_types = Set{Symbol}()
        for i in 1:length(rows)
            cls = _row_event_class(rows, i, s.per_sample_oracle)
            @test cls != :illegal
            push!(event_types, cls)
        end
        @test :quench in event_types
        @test :hillclimb in event_types          # 强制 mixed
    end

    # =====================================================================
    # T16. per-iteration gating: quench → E≥0 → re-enter hill-climb
    # =====================================================================
    @testset "T16: per-iteration 阶段 A gating (跨多次进退)" begin
        n = 4; Ez = popcount_landscape(n)
        s = QuenchBHSampler(n, Ez; seed=11)
        _, rows = _run_and_parse(s, 0xF, 10000)

        # 找证据: 存在某 row k 是 quench (E_z ≥ 0), row k+1 是 hill-climb.
        # 这证明 gating 是 per-iteration, 不是 chain-start lock-in.
        found = false
        for k in 1:(length(rows) - 1)
            cls_k  = _row_event_class(rows, k,   s.per_sample_oracle)
            cls_k1 = _row_event_class(rows, k+1, s.per_sample_oracle)
            E_z_k  = parse(Float64, rows[k][4])
            if cls_k == :quench && E_z_k ≥ 0.0 && cls_k1 == :hillclimb
                found = true
                break
            end
        end
        @test found
    end
end
