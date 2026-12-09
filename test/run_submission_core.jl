using Test
using qADV

@testset "Submission core samplers" begin
    include("test_sparse_rs_sampler.jl")
    include("test_gas_bbht_sampler.jl")
    include("test_vanilla_grover_sampler.jl")
end
