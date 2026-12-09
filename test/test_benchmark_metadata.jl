using Test
module BenchmarkMetadataTest
    include(joinpath(@__DIR__, "..", "scripts", "benchmark", "run_attack_benchmark.jl"))
end
@testset "Benchmark metadata adapter" begin
    Ez = ones(32)
    meta = Dict("n_qubits"=>26, "dataset"=>"cifar10_2pix_corr_rgb111", "n_pixels"=>2, "target_label"=>7)
    @test BenchmarkMetadataTest._encoding_metadata(Ez, meta) == (26, 2, :independent, "")
    @test BenchmarkMetadataTest._encoding_metadata(Ez, meta; targeted=true) == (5, 2, :correlated_2pixel, "_tgt7")
    meta["target_label"] = 8
    @test last(BenchmarkMetadataTest._encoding_metadata(Ez, meta; targeted=true)) == "_tgt8"
    @test_throws ErrorException BenchmarkMetadataTest._encoding_metadata(ones(31), meta; targeted=true)
    ordinary = Dict("n_qubits"=>5, "dataset"=>"uci_gray1", "n_pixels"=>1)
    @test BenchmarkMetadataTest._encoding_metadata(Ez, ordinary; targeted=true) == (5, 1, :independent, "")
    ordinary["n_pixels"] = -2
    @test BenchmarkMetadataTest._encoding_metadata(Ez, ordinary) == (5, 2, :correlated_2pixel, "")
    opts = BenchmarkMetadataTest._parse_cli(["--landscape-dir", "input", "--output-dir", "output", "--targeted", "true"])
    @test parse(Bool, opts["targeted"])
end

using HDF5
@testset "Targeted CLI keeps target classes in separate output cells" begin
    mktempdir() do tmp
        input_dir = joinpath(tmp, "landscapes")
        output_dir = joinpath(tmp, "results")
        mkpath(input_dir)
        for target in (7, 8)
            h5open(joinpath(input_dir, "target$(target).h5"), "w") do h5
                h5["Ez"] = Float64[(i % 7 == 0 ? -0.25 : 0.1 + i/40) for i in 1:32]
                group = create_group(h5, "metadata")
                for (key, value) in Dict("n_qubits"=>26, "dataset"=>"cifar10_2pix_corr_rgb111", "image_index"=>3,
                                         "n_position_bits"=>2, "color_bits_per_channel"=>[1], "n_pixels"=>2, "target_label"=>target)
                    attributes(group)[key] = value
                end
            end
        end
        saved_args = copy(ARGS)
        try
            empty!(ARGS)
            append!(ARGS, ["--landscape-dir", input_dir, "--output-dir", output_dir,
                           "--targeted", "true", "--methods", "SparseRS", "--t-max", "16", "--n-seeds", "1"])
            BenchmarkMetadataTest.main()
        finally
            empty!(ARGS)
            append!(ARGS, saved_args)
        end
        for target in (7, 8)
            raw = joinpath(output_dir, "cells", "cifar10_2pix_corr_rgb111_img3_tgt$(target)", "raw")
            files = filter(p -> endswith(p, ".csv"), readdir(raw; join=true))
            @test length(files) == 1
            @test length(readlines(only(files))) > 1
        end
    end
end
