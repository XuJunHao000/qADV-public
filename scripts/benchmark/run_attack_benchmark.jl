#!/usr/bin/env julia
# run_attack_benchmark.jl — drive the three-method attack benchmark
# (Sparse-RS, GAS-BBHT, vanilla Grover) on a directory of energy landscape
# HDF5 files.
#
# Usage (Julia ≥ 1.9, multi-threaded):
#     julia -t 60 --project=qADV \
#         qADV/scripts/benchmark/run_attack_benchmark.jl \
#             --landscape-dir   <input>/<dataset>-<encoding>-<config>/ \
#             --output-dir      <output>/<dataset>-<encoding>-<config>/ \
#             --t-max           10000 \
#             --n-seeds         10 \
#             --p-init          0.3
#
# Optional NISQ noise sweep (paper Sec. 4.4):
#     --noise-p-eq 0,1e-3,5e-3,1e-2
#
# Each <input>/<...>/*.h5 file must follow the schema produced by
# `landscape_gen/ez_landscape.py`. For every landscape the script writes
# `<output>/<...>/cells/<dataset>_img<idx>/raw/chain_history_<method>[_p<rate>]_seed<n>.csv`.
#
# Distinct-hit termination is OFF by default (chains run until cum_oracle
# ≥ T_max). Set `--n-distinct-hits 2` to reproduce the post-hit budget
# behaviour used in main_v2.tex Sec. 4.2.

if abspath(PROGRAM_FILE) == abspath(@__FILE__) && any(x -> x in ("--help", "-h"), ARGS)
    println("""
qADV landscape benchmark
Usage: julia --project=. scripts/benchmark/run_attack_benchmark.jl [options]
Required: --landscape-dir PATH --output-dir PATH
  --methods LIST         Explicit selection: SparseRS,BBHTOnly,VanillaGrover
                         Upstream default: SparseRS,GASBBHT,VanillaGrover
  --t-max INT            Oracle-query stopping budget (default: 10000)
  --n-seeds INT          Chains per image and method (default: 10)
  --p-init FLOAT         Sparse-RS initial probability (default: 0.3)
  --n-distinct-hits INT  Early stopping after distinct hits; 0 disables it
  --noise-p-eq LIST      Comma-separated noise rates (default: 0.0)
  --targeted BOOL        Targeted metadata adapter (default: false)
Methods: SparseRS,BBHTOnly,GASBBHT,VanillaGrover,GASBBHT_NoFloor,GASCount,
         GASBBHT_NoReset,BBHTOnly_NoReset
BBHTOnly fixes the threshold at zero. GASBBHT tightens the threshold.
See docs/METHODS.md and docs/REPRODUCING.md for budget and data conventions.
""")
    exit(0)
end

using Pkg
const BENCHMARK_PROJECT = normpath(joinpath(@__DIR__, "..", ".."))
if abspath(PROGRAM_FILE) == abspath(@__FILE__) && Base.active_project() != joinpath(BENCHMARK_PROJECT, "Project.toml")
    Pkg.activate(BENCHMARK_PROJECT)
end

using qADV
using qADV: PauliNoiseChannel, pauli_noise_symmetric
using HDF5
using Printf
using Dates
using Base.Threads

include(joinpath(@__DIR__, "run_neurips_pipeline.jl"))

# ============================================================================
# CLI parsing for the benchmark entry point.
# ============================================================================

function _parse_cli(args::Vector{String})
    opts = Dict{String, String}(
        "landscape-dir"   => "",
        "output-dir"      => "",
        "t-max"           => "10000",
        "n-seeds"         => "10",
        "p-init"          => "0.3",
        "n-distinct-hits" => "0",      # 0 = no early-stop on distinct hits
        "noise-p-eq"      => "0.0",    # CSV list, e.g. "0,1e-3,5e-3,1e-2"
        "methods"         => "SparseRS,GASBBHT,VanillaGrover",
        "targeted"        => "false",
    )
    i = 1
    while i <= length(args)
        a = args[i]
        startswith(a, "--") || error("unknown positional argument: $a")
        key = a[3:end]
        haskey(opts, key) || error("unknown flag: --$key")
        i + 1 <= length(args) || error("--$key needs a value")
        opts[key] = args[i + 1]
        i += 2
    end
    isempty(opts["landscape-dir"]) && error("--landscape-dir is required")
    isempty(opts["output-dir"])    && error("--output-dir is required")
    return opts
end

# ============================================================================
# HDF5 landscape loader (matches ez_landscape.py output schema).
# ============================================================================

function load_Ez_from_landscape(h5_path::String)
    h5 = h5open(h5_path, "r")
    Ez = Float64.(read(h5["Ez"]))
    meta_grp = h5["metadata"]
    meta = Dict{String,Any}()
    for k in keys(HDF5.attributes(meta_grp))
        meta[k] = read_attribute(meta_grp, k)
    end
    close(h5)
    return Ez, meta
end

# ============================================================================
# Driver
# ============================================================================

# Per-task tuple shared by the worker pool; declared at module scope so
# closures inside `main` can reference it as an argument annotation.
const BenchTask = Tuple{NamedTuple, Symbol, Float64, Int}

# Keep the three historical targeted-loader corrections in one testable adapter.
# Untargeted metadata keeps the original benchmark interpretation.
function _encoding_metadata(Ez, meta; targeted::Bool=false)
    n_qubits = Int(meta["n_qubits"])
    if targeted
        n_qubits = Int(round(log2(length(Ez))))
        2^n_qubits == length(Ez) || error("Ez length is not a power of two")
        n_qubits == Int(meta["n_qubits"]) || @warn "Using Ez length for targeted n_qubits"
    end
    dataset = string(meta["dataset"])
    n_pixels_raw = haskey(meta, "n_pixels") ? Int(meta["n_pixels"]) : 1
    n_pixels, pixel_layout = if targeted && occursin("2pix_corr", dataset)
        (2, :correlated_2pixel)
    elseif n_pixels_raw == -2
        (2, :correlated_2pixel)
    elseif n_pixels_raw >= 1
        (n_pixels_raw, :independent)
    else
        error("h5 invalid n_pixels=$n_pixels_raw")
    end
    target_suffix = targeted && haskey(meta, "target_label") ? "_tgt$(Int(meta["target_label"]))" : ""
    return n_qubits, n_pixels, pixel_layout, target_suffix
end

function main()
    opts        = _parse_cli(ARGS)
    landscape_dir = opts["landscape-dir"]
    out_root      = opts["output-dir"]
    T_max         = parse(Int, opts["t-max"])
    n_seeds       = parse(Int, opts["n-seeds"])
    p_init        = parse(Float64, opts["p-init"])
    n_distinct    = parse(Int, opts["n-distinct-hits"])
    noise_levels  = [parse(Float64, s) for s in split(opts["noise-p-eq"], ",")]
    methods       = [Symbol(s) for s in split(opts["methods"], ",")]
    targeted      = parse(Bool, opts["targeted"])
    T_max > 0 || error("--t-max must be positive")
    n_seeds > 0 || error("--n-seeds must be positive")
    n_distinct >= 0 || error("--n-distinct-hits must be non-negative")
    0 < p_init <= 1 || error("--p-init must lie in (0, 1]")
    all(m -> m in METHOD_REGISTRY, methods) || error("Unknown method in --methods")
    length(unique(methods)) == length(methods) || error("Duplicate method in --methods")
    all(p -> isfinite(p) && 0 <= p <= 1, noise_levels) || error("Noise rates must lie in [0, 1]")

    isdir(landscape_dir) || error("landscape dir missing: $landscape_dir")
    h5s = sort(filter(p -> endswith(p, ".h5"), readdir(landscape_dir, join=true)))
    isempty(h5s) && error("no .h5 files in $landscape_dir")
    mkpath(out_root)

    println("[$(now())] [bench] start | landscapes=$(length(h5s)) methods=$methods")
    println("                       T_max=$T_max n_seeds=$n_seeds noise=$noise_levels")
    flush(stdout)

    # Build per-cell setups: read every Ez upfront. ImageNet n=19: 4 MB / cell;
    # 50 cells = 200 MB, fits in RAM.
    cell_setups = NamedTuple[]
    for h5_path in h5s
        Ez, meta = load_Ez_from_landscape(h5_path)
        dataset = string(meta["dataset"])
        n_qubits, n_pixels, pixel_layout, target_suffix = _encoding_metadata(Ez, meta; targeted=targeted)
        image_index = Int(meta["image_index"])
        n_position_bits = if haskey(meta, "n_position_bits")
            Int(meta["n_position_bits"])
        elseif haskey(meta, "x_bits") && haskey(meta, "y_bits")
            Int(meta["x_bits"]) + Int(meta["y_bits"])
        else
            error("h5 metadata missing n_position_bits / (x_bits, y_bits): $h5_path")
        end
        color_bits_per_channel = haskey(meta, "color_bits_per_channel") ?
            collect(Int, meta["color_bits_per_channel"]) :
            error("h5 metadata missing color_bits_per_channel: $h5_path")

        cell_dir = joinpath(out_root, "cells", "$(dataset)_img$(image_index)$(target_suffix)", "raw")
        mkpath(cell_dir)
        push!(cell_setups, (
            cell_dir = cell_dir, h5_path = h5_path, Ez = Ez,
            n_qubits = n_qubits, n_position_bits = n_position_bits,
            color_bits_per_channel = color_bits_per_channel,
            n_pixels = n_pixels, pixel_layout = pixel_layout,
            dataset = dataset, image_index = image_index,
        ))
    end

    # Build flat task list: (cell, method, noise_level, seed_offset).
    tasks = BenchTask[]
    for cs in cell_setups, method in methods, p_eq in noise_levels
        # Sparse-RS sees no quantum noise. For p_eq > 0 we skip it (the
        # noiseless run already covers it; this matches paper Sec. 4.4).
        method === :SparseRS && p_eq > 0.0 && continue
        for seed_offset in 1:n_seeds
            push!(tasks, (cs, method, p_eq, seed_offset))
        end
    end
    println("[$(now())] [bench] task list: $(length(tasks)) chains across $(length(cell_setups)) cells")
    flush(stdout)

    # Worker pool: parallel chain replay.
    progress = Atomic{Int}(0)
    failed   = Atomic{Int}(0)
    n_total  = length(tasks)

    function _run_one(task::BenchTask)
        (cs, method, p_eq, seed_offset) = task
        target_distinct = n_distinct > 0 ? n_distinct : typemax(Int)
        chain_seed = cs.image_index * 10_000 + seed_offset + _method_seed_offset(method)
        method_label_str = METHOD_DISPLAY_NAME[method]
        suffix = p_eq > 0.0 ? "_p$(p_eq)" : ""
        fname = "chain_history_$(method_label_str)$(suffix)_seed$(chain_seed).csv"
        csv_path = joinpath(cs.cell_dir, fname)
        # Resume guard: if the chain CSV exists and its last row's cum_total
        # already ≥ T_max, skip. Otherwise re-run (no bit-exact resume in this
        # supplementary slice; production uses sidecar checkpoints).
        if isfile(csv_path) && _last_cum_total(csv_path) >= T_max
            atomic_add!(progress, 1)
            return
        end
        channel = p_eq > 0.0 ? pauli_noise_symmetric(cs.n_qubits, p_eq;
                                                      seed = chain_seed) :
                                nothing
        try
            io = open_chain_csv(csv_path)
            try
                _dispatch_chain(method, io, seed_offset,
                                 cs.Ez, cs.n_qubits, 0.0;
                                 T_max = T_max, seed = chain_seed,
                                 sparse_rs_p_init = p_init,
                                 n_position_bits = cs.n_position_bits,
                                 color_bits_per_channel = cs.color_bits_per_channel,
                                 n_pixels = cs.n_pixels,
                                 pixel_layout = cs.pixel_layout,
                                 channel = channel,
                                 n_distinct_hits_target = target_distinct)
            finally
                close(io)
            end
        catch e
            atomic_add!(failed, 1)
            @warn "chain replay failed" cell=cs.cell_dir method=method p_eq=p_eq seed=chain_seed exception=(e, catch_backtrace())
        end
        atomic_add!(progress, 1)
    end

    chan = Channel{BenchTask}(max(n_total, 1))
    for t in tasks; put!(chan, t); end
    close(chan)
    monitor = Threads.@spawn begin
        last = 0
        t0 = time()
        while progress[] < n_total
            sleep(15.0)
            cur = progress[]
            if cur > last
                elapsed = time() - t0
                eta = elapsed * (n_total - cur) / max(cur, 1)
                println(@sprintf("[%s] [bench] %d/%d (%.1f%%) elapsed=%.1fs eta=%.1fs failed=%d",
                                 now(), cur, n_total, 100*cur/n_total,
                                 elapsed, eta, failed[]))
                flush(stdout)
                last = cur
            end
        end
    end
    n_workers = max(1, nthreads() - 1)
    workers = Base.Task[]
    for _ in 1:n_workers
        push!(workers, Threads.@spawn begin
            for t in chan
                _run_one(t)
            end
        end)
    end
    foreach(wait, workers)
    try; wait(monitor); catch; end

    println("[$(now())] [bench] DONE — $(progress[])/$(n_total) chains, $(failed[]) failures")
    failed[] == 0 || error("$(failed[]) benchmark chains failed; inspect warnings before using outputs")
end

# Read the last row of a chain CSV and return cum_oracle_total. Returns -1
# when the file is empty or only contains the header.
function _last_cum_total(csv_path::AbstractString)::Int
    isfile(csv_path) || return -1
    last_total = -1
    open(csv_path, "r") do io
        readline(io)  # header
        for line in eachline(io)
            isempty(strip(line)) && continue
            parts = split(line, ',')
            length(parts) >= 9 || continue
            cum = tryparse(Int, strip(parts[9]))
            cum === nothing || (last_total = cum)
        end
    end
    last_total
end

if abspath(PROGRAM_FILE) == @__FILE__
    main()
end
