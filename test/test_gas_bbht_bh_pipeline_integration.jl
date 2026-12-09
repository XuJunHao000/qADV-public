"""
Integration smoke test: run_neurips_pipeline on a tiny landscape with
GASBBHTBH as the only method, verifying the chain CSV emits the new
9-column schema with non-zero cum_oracle_classical (hill-climb evals).

Validates:
  - chain history CSV header matches new schema
  - cum_oracle_total = counting + grover + classical (per-row invariant)
  - cum_oracle_classical > 0 when at least one Grover round hits + hill-climb
  - cum_oracle_total non-decreasing
"""

using qADV
include(joinpath(@__DIR__, "..", "scripts", "run_neurips_pipeline.jl"))

const N_QUBITS = 6
const N = 1 << N_QUBITS

# Single-slope landscape: E(z) = popcount(z) - n/2; global min at z=0.
# Threshold = 0 ⇒ "marked" = E(z) < 0 ⇒ popcount(z) < n/2.
Ez = [Float64(count_ones(z)) - N_QUBITS / 2 for z in 0:(N - 1)]
n_marked = count(e -> e < 0, Ez)
println("[smoke] n_qubits=$N_QUBITS, N=$N, n_marked=$n_marked, ρ=$(n_marked/N)")

outdir = mktempdir()
println("[smoke] outdir = $outdir")

res = run_neurips_pipeline(
    Ez, N_QUBITS;
    methods = (:GASBBHTBH,),
    radii = [3],
    threshold = 0.0,
    T_max = 200,
    T_readouts = [50, 100, 200],
    n_seeds = 2,
    master_seed = 0,
    output_dir = outdir,
    parallel = false,
    method_pairs = [],
    n_position_bits = 3,
    color_bits_per_channel = [1, 1, 1],
)

# ---------------------------------------------------------------------------
# Inspect the raw CSV emitted for one of the BH chains.
# ---------------------------------------------------------------------------
raw_dir = joinpath(outdir, "raw")
csv_files = filter(f -> startswith(f, "chain_history_GAS-BBHT-BH"), readdir(raw_dir))
@assert !isempty(csv_files) "no GAS-BBHT-BH chain CSVs written"

csv_path = joinpath(raw_dir, csv_files[1])
println("[smoke] inspecting $(csv_files[1])")

lines = readlines(csv_path)
header = lines[1]
println("[smoke] header: $header")

expected_header = "seed,step,z,E_z,is_solution,cum_oracle_counting,cum_oracle_grover,cum_oracle_classical,cum_oracle_total"
@assert header == expected_header "header mismatch:\n  got:      $header\n  expected: $expected_header"

# Parse rows + check invariants
n_rows = length(lines) - 1
println("[smoke] n_rows = $n_rows")
@assert n_rows > 0

function check_invariants(lines)
    prev_total = 0
    for (i, line) in enumerate(lines[2:end])
        parts = split(line, ',')
        @assert length(parts) == 9 "row $i has $(length(parts)) cols (expected 9)"
        cum_counting  = parse(Int, parts[6])
        cum_grover    = parse(Int, parts[7])
        cum_classical = parse(Int, parts[8])
        cum_total     = parse(Int, parts[9])
        @assert cum_total == cum_counting + cum_grover + cum_classical "row $i: total=$cum_total ≠ counting+grover+classical=$(cum_counting+cum_grover+cum_classical)"
        @assert cum_total >= prev_total "row $i: cum_total decreased $prev_total → $cum_total"
        prev_total = cum_total
    end
    return prev_total
end

final_total_invariants = check_invariants(lines)

# Pull the final row as a sanity summary
final = split(lines[end], ',')
final_counting  = parse(Int, final[6])
final_grover    = parse(Int, final[7])
final_classical = parse(Int, final[8])
final_total     = parse(Int, final[9])
println("[smoke] final cum_oracle: total=$final_total | counting=$final_counting | grover=$final_grover | classical=$final_classical")

# GASBBHTBH uses GAS-BBHT (no counting), so cum_oracle_counting must be 0.
@assert final_counting == 0 "GASBBHTBH should have counting=0, got $final_counting"

# At least one Grover oracle should fire (BBHT round happened).
@assert final_grover >= 1 "no Grover oracle accumulated"

# At least one classical oracle should fire (marked-check or hill-climb).
@assert final_classical >= 1 "no classical oracle accumulated"

# ---------------------------------------------------------------------------
# Termination-padding sanity. The popcount-shifted landscape (n_marked=N/2)
# guarantees GAS-BBHT-BH converges to the global minimum (z=0, E=-n/2) within
# a handful of rounds, well below T_max=200. Once the threshold drops to
# E_min, run_chain_GASBBHTBH! pads the remaining budget with 1 classical
# oracle/step (per DESIGN §6.5.5 fair-budget protocol). Verify the padded
# chain consumes exactly T_max, terminal samples are constant at best_z,
# and per-row Δclassical=1, Δgrover=0 throughout the padded tail.
# ---------------------------------------------------------------------------
const N_MARKED_LANDSCAPE = N_QUBITS  # popcount-shifted landscape: E_min = -n/2 reached at z=0
@assert final_total == 200 "padding must fill budget to T_max=200, got $final_total"

# Locate the index where padding begins: first row whose grover counter no
# longer increments (Δgrover=0) AND Δclassical=1, indefinitely from there to
# the end. The popcount landscape's global min is z=0 with E=-n/2.
function find_padding_start(lines)
    prev_grover    = 0
    prev_classical = 0
    for (i, line) in enumerate(lines[2:end])
        parts        = split(line, ',')
        cum_grover   = parse(Int, parts[7])
        cum_classical = parse(Int, parts[8])
        Δg = cum_grover - prev_grover
        Δc = cum_classical - prev_classical
        prev_grover    = cum_grover
        prev_classical = cum_classical
        # Padding row signature: grover frozen, classical+1, sample == best_z.
        if i > 1 && Δg == 0 && Δc == 1
            return i
        end
    end
    return -1
end
function check_padding_tail(lines, pad_start)
    pad_z = parse(Int, split(lines[1 + pad_start], ',')[3])
    @assert pad_z == 0 "padding sample z=$pad_z but expected z=0 (popcount global min); padding restored stale state"
    prev_grover    = parse(Int, split(lines[1 + pad_start], ',')[7])
    prev_classical = parse(Int, split(lines[1 + pad_start], ',')[8])
    for i in (pad_start + 1):(length(lines) - 1)
        parts        = split(lines[1 + i], ',')
        z            = parse(Int, parts[3])
        is_sol       = parse(Bool, parts[5])
        cum_grover   = parse(Int, parts[7])
        cum_classical = parse(Int, parts[8])
        Δg = cum_grover - prev_grover
        Δc = cum_classical - prev_classical
        @assert Δg == 0 "padding row $i incremented grover by $Δg (expected 0)"
        @assert Δc == 1 "padding row $i incremented classical by $Δc (expected 1)"
        @assert z == 0 "padding row $i sample z=$z (expected best_z=0)"
        @assert is_sol "padding row $i is_solution=false (best_z must be a solution under threshold=0)"
        prev_grover    = cum_grover
        prev_classical = cum_classical
    end
end

pad_start = find_padding_start(lines)
@assert pad_start > 0 "no padding region detected — GAS-BBHT-BH did not exhaust before budget on n=$N_QUBITS popcount-shifted landscape"
println("[smoke] padding region begins at step $pad_start of $(length(lines)-1)")
check_padding_tail(lines, pad_start)
println("[smoke] ✓ termination padding consumes budget honestly (Δg=0, Δc=1, z=best_z)")

println("[smoke] ✓ all invariants pass for GASBBHTBH chain CSV schema")
println("[smoke] cleaning up $outdir")
rm(outdir; recursive = true, force = true)
println("[smoke] DONE")
