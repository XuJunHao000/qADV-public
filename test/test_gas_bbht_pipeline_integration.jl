"""
Pipeline integration test: run_neurips_pipeline with GASBBHT as the only
method, validating production CSV schema + oracle-honest accounting per
DESIGN §6.5.

Validates:
  P1 chain CSV header = the 9-column CHAIN_HEADER (production schema)
  P2 cum_oracle_total = counting + grover + classical (per row invariant)
  P3 cum_oracle_total monotone non-decreasing across rows
  P4 cum_oracle_counting == 0 across the whole chain
     (red line: GAS-BBHT is the only quantum method without counting,
      DESIGN §6.5.1)
  P5 per-row delta matches DESIGN §6.5.1:
       BBHT round  : grover_delta = k_used ≥ 0,  classical_delta = 1
       padding row : grover_delta = 0,           classical_delta = 1
     ⇒ classical_delta = 1 for every row; total_delta = grover_delta + 1
  P6 cum_oracle_total reaches T_max (budget-only termination,
      .context.md 红线 A)
  P7 multi-seed independence: different master_seed → different chains
"""

using Test
using qADV
using Random: MersenneTwister

let pipeline_path = joinpath(dirname(dirname(@__FILE__)),
                              "scripts", "run_neurips_pipeline.jl")
    isfile(pipeline_path) || error("pipeline not found at $pipeline_path")
    isdefined(@__MODULE__, :run_neurips_pipeline) || include(pipeline_path)
end


@testset "run_neurips_pipeline / GASBBHT" begin

    # Single-slope landscape: E(z) = popcount(z) − n/2; global min at z=0.
    # threshold = 0 ⇒ marked = popcount(z) < n/2. Small n=6 keeps the test
    # fast; T_max=200 is comfortably above the budget needed to converge to
    # the global min on this landscape, so the padding branch (P4 / P5)
    # gets exercised across most seeds.
    n_qubits = 6
    N = 1 << n_qubits
    Ez = [Float64(count_ones(z)) - n_qubits / 2 for z in 0:(N - 1)]

    # Run pipeline once with master_seed=0
    outdir = mktempdir()
    res = run_neurips_pipeline(
        Ez, n_qubits;
        methods = (:GASBBHT,),
        radii = [3],
        threshold = 0.0,
        T_max = 200,
        T_readouts = [50, 100, 200],
        n_seeds = 3,
        master_seed = 0,
        output_dir = outdir,
        parallel = false,
        method_pairs = [],
        n_position_bits = 3,
        color_bits_per_channel = [1, 1, 1],
    )

    raw_dir = joinpath(outdir, "raw")
    csv_files = filter(f -> startswith(f, "chain_history_GAS-BBHT"),
                        readdir(raw_dir))
    @test length(csv_files) == 3       # 3 seeds × 1 method

    expected_header = "seed,step,z,E_z,is_solution,cum_oracle_counting,cum_oracle_grover,cum_oracle_classical,cum_oracle_total"

    # ------------------------------------------------------------------
    # P1: header = CHAIN_HEADER
    # ------------------------------------------------------------------
    @testset "P1: header matches CHAIN_HEADER" begin
        for fn in csv_files
            lines = readlines(joinpath(raw_dir, fn))
            @test lines[1] == expected_header
        end
    end

    # ------------------------------------------------------------------
    # P2-P6: per-row invariants (parse all chain CSVs at once)
    # ------------------------------------------------------------------
    @testset "P2-P6: oracle accounting invariants" begin
        for fn in csv_files
            lines = readlines(joinpath(raw_dir, fn))
            data_rows = lines[2:end]
            @test !isempty(data_rows)

            prev_counting = 0
            prev_grover   = 0
            prev_class    = 0
            prev_total    = 0

            for line in data_rows
                cells = split(line, ',')
                @test length(cells) == 9
                cum_counting  = parse(Int, cells[6])
                cum_grover    = parse(Int, cells[7])
                cum_classical = parse(Int, cells[8])
                cum_total     = parse(Int, cells[9])

                # P2: per-row total = sum of subroutines
                @test cum_total == cum_counting + cum_grover + cum_classical
                # P3: monotone non-decreasing total
                @test cum_total >= prev_total
                # P4: counting always 0 for GAS-BBHT
                @test cum_counting == 0
                # P5: per-row delta — classical_delta = 1, grover_delta ≥ 0
                d_counting = cum_counting  - prev_counting
                d_grover   = cum_grover    - prev_grover
                d_class    = cum_classical - prev_class
                @test d_counting == 0
                @test d_class    == 1
                @test d_grover   >= 0
                @test (cum_total - prev_total) == d_grover + 1

                prev_counting = cum_counting
                prev_grover   = cum_grover
                prev_class    = cum_classical
                prev_total    = cum_total
            end

            # P6: budget consumed up to T_max (chain runner terminates iff
            # cum_total >= T_max). The loop guard is
            # `total(counters) < T_max` so the last row has total ≥ T_max.
            @test prev_total >= 200
        end
    end

    # ------------------------------------------------------------------
    # P7: multi-seed independence
    # ------------------------------------------------------------------
    @testset "P7: distinct seeds → distinct chains" begin
        gas_results = filter(r -> r.method_symbol == :GASBBHT, res.chain_results)
        @test length(gas_results) == 3
        # The streaming pipeline stores trajectories in CSV and deliberately
        # leaves ChainResult.samples empty. Compare the recorded state column.
        sample_signatures = Set([
            [parse(Int, split(line, ',')[3])
             for line in readlines(joinpath(raw_dir, fn))[2:end]]
            for fn in csv_files
        ])
        @test all(!isempty, sample_signatures)
        @test length(sample_signatures) >= 2
    end

    rm(outdir; recursive = true, force = true)
end
