# test/test_encoding.jl

@testset "Encoding" begin

    @testset "Gray code" begin
        # Gray encode/decode inverse
        for i in 0:15
            @test gray_decode(gray_encode(i)) == i
        end
    end

    @testset "Right alignment (half-open interval)" begin
        config = [Dict("name" => "x", "range" => (0, 8), "bits" => 3)]
        encoder = ParameterEncoder(config, ["x"]; grid_alignment=:right)

        # Grid points: 1, 2, 3, 4, 5, 6, 7, 8
        expected_grid = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]
        for (i, expected) in enumerate(expected_grid)
            decoded = decode(encoder, i-1)[1]
            @test isapprox(decoded, expected; atol=1e-10)
        end

        # Roundtrip
        for i in 0:7
            grid_val = decode(encoder, i)[1]
            @test encode(encoder, [grid_val]) == i
        end
    end

    @testset "Center alignment (bin center)" begin
        config = [Dict("name" => "x", "range" => (0, 8), "bits" => 3)]
        encoder = ParameterEncoder(config, ["x"]; grid_alignment=:center)

        # Grid points: 0.5, 1.5, 2.5, 3.5, 4.5, 5.5, 6.5, 7.5
        expected_grid = [0.5, 1.5, 2.5, 3.5, 4.5, 5.5, 6.5, 7.5]
        for (i, expected) in enumerate(expected_grid)
            decoded = decode(encoder, i-1)[1]
            @test isapprox(decoded, expected; atol=1e-10)
        end

        # Roundtrip
        for i in 0:7
            grid_val = decode(encoder, i)[1]
            @test encode(encoder, [grid_val]) == i
        end
    end

    @testset "Gray code + center" begin
        config = [Dict("name" => "x", "range" => (0, 4), "bits" => 2)]
        encoder = ParameterEncoder(config, ["x"]; code_type=:gray, grid_alignment=:center)

        expected_grid = [0.5, 1.5, 2.5, 3.5]
        for val in expected_grid
            decoded = decode(encoder, encode(encoder, [val]))[1]
            @test isapprox(decoded, val; atol=1e-10)
        end
    end

    @testset "Multi-dimensional" begin
        config = [
            Dict("name" => "x", "range" => (0, 4), "bits" => 2),
            Dict("name" => "y", "range" => (-2, 2), "bits" => 2),
        ]
        encoder = ParameterEncoder(config, ["x", "y"]; grid_alignment=:center)

        # x grid: 0.5, 1.5, 2.5, 3.5
        # y grid: -1.5, -0.5, 0.5, 1.5
        test_cases = [
            ([0.5, -1.5], 0b0000),
            ([3.5, 1.5], 0b1111),
            ([1.5, 0.5], 0b1001),
        ]
        for (vals, expected_bits) in test_cases
            encoded = encode(encoder, vals)
            decoded = decode(encoder, encoded)
            @test isapprox(decoded[1], vals[1]; atol=1e-10)
            @test isapprox(decoded[2], vals[2]; atol=1e-10)
        end
    end

    @testset "Quantization error" begin
        config = [Dict("name" => "x", "range" => (0, 10), "bits" => 4)]
        encoder = ParameterEncoder(config, ["x"]; grid_alignment=:center)

        bin_width = 10.0 / 16
        max_allowed_error = bin_width / 2 + 1e-10

        for _ in 1:100
            val = rand() * 10
            decoded = decode(encoder, encode(encoder, [val]))[1]
            error = abs(val - decoded)
            @test error <= max_allowed_error
        end
    end

end
