using Test
using qADV

function brute_force_physical(state, encoder, center, radius)
    total = 0.0
    for z in 0:(encoder.total_size - 1)
        x = decode(encoder, z)
        dist = maximum(abs.(x .- center))
        if dist <= radius
            total += abs2(state[z + 1])
        end
    end
    return total
end

function brute_force_discrete(state, encoder, center_idx, radius)
    offsets = encoder.bit_offsets
    masks = encoder.bit_masks
    total = 0.0
    for z in 0:(encoder.total_size - 1)
        ok = true
        for d in 1:length(offsets)
            idx = (z >> offsets[d]) & masks[d]
            if encoder.code_type == :gray
                idx = gray_decode(idx)
            end
            if abs(idx - center_idx[d]) > radius
                ok = false
                break
            end
        end
        if ok
            total += abs2(state[z + 1])
        end
    end
    return total
end

@testset "HyperCubeProbability" begin
    configs = [
        ParamConfig("x", (0.0, 1.0), 2),
        ParamConfig("y", (0.0, 1.0), 2)
    ]
    encoder_bin = ParameterEncoder(configs, ["x", "y"]; code_type=:binary, grid_alignment=:right)

    state = ComplexF64.(reshape(collect(1:encoder_bin.total_size), encoder_bin.total_size))
    state ./= sqrt(sum(abs2, state))

    center_idx = [1, 2]
    radius_idx = 1
    expected_discrete = brute_force_discrete(state, encoder_bin, center_idx, radius_idx)
    got_discrete = compute_hypercube_probability_discrete(state, encoder_bin, center_idx, radius_idx)
    @test isapprox(got_discrete, expected_discrete; rtol=0, atol=1e-12)

    center_phys = [-0.1, 0.2]
    radius_phys = 0.25
    expected_phys = brute_force_physical(state, encoder_bin, center_phys, radius_phys)
    got_phys = compute_hypercube_probability(state, encoder_bin, center_phys, radius_phys)
    @test isapprox(got_phys, expected_phys; rtol=0, atol=1e-12)

    encoder_gray = ParameterEncoder(configs, ["x", "y"]; code_type=:gray, grid_alignment=:right)
    expected_gray = brute_force_physical(state, encoder_gray, center_phys, radius_phys)
    got_gray = compute_hypercube_probability(state, encoder_gray, center_phys, radius_phys)
    @test isapprox(got_gray, expected_gray; rtol=0, atol=1e-12)
end
