using Test
using qADV
include(joinpath(@__DIR__, "..", "scripts", "benchmark", "run_neurips_pipeline.jl"))

@testset "Counting-only completion logging" begin
    Ez = ones(Float64, 128)
    Ez[7] = -1.0
    io = IOBuffer()
    result = run_chain_VanillaGrover!(io, 1, Ez, 7, 0.0; T_max=1, seed=42)
    rows = split(chomp(String(take!(io))), '\n')
    @test length(rows) == 1
    fields = split(rows[1], ',')
    @test length(fields) == 9
    @test parse(Int, fields[2]) == 0
    @test parse(Int, fields[3]) == -1
    @test isnan(parse(Float64, fields[4]))
    @test fields[5] == "false"
    @test parse(Int, fields[6]) >= 1
    @test parse(Int, fields[7]) == 0
    @test parse(Int, fields[8]) == 0
    @test parse(Int, fields[9]) == parse(Int, fields[6])
end
