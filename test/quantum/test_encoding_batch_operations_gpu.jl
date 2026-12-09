# test/test_encoding_batch_operations_gpu.jl
# Tests for GPU-compatible batch operations in Encoding module (decode_batch, gray_decode_scalar)

@testset "Encoding Batch Operations GPU" begin

    #==========================================================================#
    # gray_decode_scalar Tests
    #==========================================================================#

    @testset "gray_decode_scalar" begin

        @testset "Matches gray_decode for all 16-bit values" begin
            # Test all values in 0:65535
            for i in 0:65535
                g = gray_encode(i)
                @test gray_decode_scalar(g) == gray_decode(g)
            end
        end

        @testset "64-bit boundary values" begin
            # Test at 32-bit boundary
            for k in [0, 1, 2, 3, 2^16-1, 2^16, 2^16+1, 2^31-1, 2^31, 2^31+1]
                g = gray_encode(k)
                @test gray_decode_scalar(g) == gray_decode(g)
            end
        end

        @testset "Large values (near 64-bit limit)" begin
            # Test values near Int64 limit
            for k in [2^62-1, 2^62, 2^62+1, 2^63-2, 2^63-1]
                g = gray_encode(k)
                @test gray_decode_scalar(g) == gray_decode(g)
            end
        end

        @testset "Roundtrip identity" begin
            for i in 0:1000
                @test gray_decode_scalar(gray_encode(i)) == i
            end
        end

        @testset "Type preservation" begin
            # Int64
            @test typeof(gray_decode_scalar(Int64(42))) == Int64
            # Int32
            @test typeof(gray_decode_scalar(Int32(42))) == Int32
        end

    end

    #==========================================================================#
    # decode_batch Tests
    #==========================================================================#

    @testset "decode_batch" begin

        @testset "1D binary right alignment" begin
            config = [Dict("name" => "x", "range" => (0.0, 8.0), "bits" => 3)]
            encoder = ParameterEncoder(config, ["x"]; code_type=:binary, grid_alignment=:right)

            states = collect(0:7)
            params_batch = decode_batch(encoder, states)

            @test size(params_batch) == (8, 1)

            # Verify each state matches single decode
            for (i, state) in enumerate(states)
                @test params_batch[i, 1] ≈ decode(encoder, state)[1] atol=1e-12
            end

            # Verify expected grid values
            expected = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]
            for i in 1:8
                @test params_batch[i, 1] ≈ expected[i] atol=1e-12
            end
        end

        @testset "1D binary center alignment" begin
            config = [Dict("name" => "x", "range" => (0.0, 8.0), "bits" => 3)]
            encoder = ParameterEncoder(config, ["x"]; code_type=:binary, grid_alignment=:center)

            states = collect(0:7)
            params_batch = decode_batch(encoder, states)

            # Verify each state matches single decode
            for (i, state) in enumerate(states)
                @test params_batch[i, 1] ≈ decode(encoder, state)[1] atol=1e-12
            end

            # Verify expected grid values (bin centers)
            expected = [0.5, 1.5, 2.5, 3.5, 4.5, 5.5, 6.5, 7.5]
            for i in 1:8
                @test params_batch[i, 1] ≈ expected[i] atol=1e-12
            end
        end

        @testset "1D gray right alignment" begin
            config = [Dict("name" => "x", "range" => (0.0, 8.0), "bits" => 3)]
            encoder = ParameterEncoder(config, ["x"]; code_type=:gray, grid_alignment=:right)

            states = collect(0:7)
            params_batch = decode_batch(encoder, states)

            # Verify each state matches single decode
            for (i, state) in enumerate(states)
                @test params_batch[i, 1] ≈ decode(encoder, state)[1] atol=1e-12
            end
        end

        @testset "1D gray center alignment" begin
            config = [Dict("name" => "x", "range" => (0.0, 8.0), "bits" => 3)]
            encoder = ParameterEncoder(config, ["x"]; code_type=:gray, grid_alignment=:center)

            states = collect(0:7)
            params_batch = decode_batch(encoder, states)

            # Verify each state matches single decode
            for (i, state) in enumerate(states)
                @test params_batch[i, 1] ≈ decode(encoder, state)[1] atol=1e-12
            end
        end

        @testset "2D binary" begin
            config = [
                Dict("name" => "x", "range" => (0.0, 4.0), "bits" => 2),
                Dict("name" => "y", "range" => (-2.0, 2.0), "bits" => 2),
            ]
            encoder = ParameterEncoder(config, ["x", "y"]; code_type=:binary, grid_alignment=:center)

            # All 16 states
            states = collect(0:15)
            params_batch = decode_batch(encoder, states)

            @test size(params_batch) == (16, 2)

            # Verify each state matches single decode
            for (i, state) in enumerate(states)
                decoded = decode(encoder, state)
                @test params_batch[i, 1] ≈ decoded[1] atol=1e-12
                @test params_batch[i, 2] ≈ decoded[2] atol=1e-12
            end
        end

        @testset "2D gray" begin
            config = [
                Dict("name" => "x", "range" => (0.0, 4.0), "bits" => 2),
                Dict("name" => "y", "range" => (-2.0, 2.0), "bits" => 2),
            ]
            encoder = ParameterEncoder(config, ["x", "y"]; code_type=:gray, grid_alignment=:center)

            states = collect(0:15)
            params_batch = decode_batch(encoder, states)

            for (i, state) in enumerate(states)
                decoded = decode(encoder, state)
                @test params_batch[i, 1] ≈ decoded[1] atol=1e-12
                @test params_batch[i, 2] ≈ decoded[2] atol=1e-12
            end
        end

        @testset "3D mixed bits" begin
            config = [
                Dict("name" => "a", "range" => (0.0, 1.0), "bits" => 4),
                Dict("name" => "b", "range" => (-1.0, 1.0), "bits" => 3),
                Dict("name" => "c", "range" => (10.0, 20.0), "bits" => 5),
            ]
            encoder = ParameterEncoder(config, ["a", "b", "c"]; code_type=:gray)

            # Sample 100 random states
            n_states = 2^12  # 4+3+5 = 12 bits
            states = collect(0:n_states-1)
            params_batch = decode_batch(encoder, states)

            @test size(params_batch) == (n_states, 3)

            # Spot check some states
            for state in [0, 100, 500, 1000, n_states-1]
                decoded = decode(encoder, state)
                idx = state + 1
                @test params_batch[idx, 1] ≈ decoded[1] atol=1e-12
                @test params_batch[idx, 2] ≈ decoded[2] atol=1e-12
                @test params_batch[idx, 3] ≈ decoded[3] atol=1e-12
            end
        end

        @testset "Large bit count (16 bits)" begin
            config = [Dict("name" => "x", "range" => (-10.0, 10.0), "bits" => 16)]
            encoder = ParameterEncoder(config, ["x"]; code_type=:gray)

            # Test all 65536 states
            states = collect(0:65535)
            params_batch = decode_batch(encoder, states)

            @test size(params_batch) == (65536, 1)

            # Spot check
            for state in [0, 1, 100, 32767, 32768, 65534, 65535]
                decoded = decode(encoder, state)
                @test params_batch[state+1, 1] ≈ decoded[1] atol=1e-12
            end
        end

        @testset "Different encoding orders" begin
            # Use different ranges so decode(code) produces different values for x vs y
            config = [
                Dict("name" => "x", "range" => (0.0, 1.0), "bits" => 4),   # x: step=0.0625
                Dict("name" => "y", "range" => (0.0, 10.0), "bits" => 4),  # y: step=0.625
            ]

            encoder_xy = ParameterEncoder(config, ["x", "y"])
            encoder_yx = ParameterEncoder(config, ["y", "x"])

            states = collect(0:255)
            params_xy = decode_batch(encoder_xy, states)
            params_yx = decode_batch(encoder_yx, states)

            # Verify decode_batch matches decode for both encoders
            for (i, state) in enumerate(states)
                decoded_xy = decode(encoder_xy, state)
                decoded_yx = decode(encoder_yx, state)
                @test params_xy[i, 1] ≈ decoded_xy[1] atol=1e-12
                @test params_xy[i, 2] ≈ decoded_xy[2] atol=1e-12
                @test params_yx[i, 1] ≈ decoded_yx[1] atol=1e-12
                @test params_yx[i, 2] ≈ decoded_yx[2] atol=1e-12
            end

            # Verify encoding order affects results
            # state 100: low 4 bits = 4, high 4 bits = 6
            # encoder_xy: col1=x from code 4, col2=y from code 6
            # encoder_yx: col1=y from code 4, col2=x from code 6
            # Since x and y have different ranges, same code produces different values
            @test params_xy[100, 1] != params_yx[100, 1]  # x(code4) vs y(code4)
        end

    end

    #==========================================================================#
    # Boundary Cases
    #==========================================================================#

    @testset "Boundary cases" begin

        @testset "Single bit parameter" begin
            config = [Dict("name" => "x", "range" => (0.0, 1.0), "bits" => 1)]
            encoder = ParameterEncoder(config, ["x"]; grid_alignment=:right)

            @test decode(encoder, 0)[1] ≈ 0.5
            @test decode(encoder, 1)[1] ≈ 1.0

            states = [0, 1]
            params = decode_batch(encoder, states)
            @test params[1, 1] ≈ 0.5
            @test params[2, 1] ≈ 1.0
        end

        @testset "Max state value" begin
            config = [Dict("name" => "x", "range" => (0.0, 100.0), "bits" => 8)]
            encoder = ParameterEncoder(config, ["x"]; grid_alignment=:right)

            # State 255 should decode to max value
            @test decode(encoder, 255)[1] ≈ 100.0

            states = [255]
            params = decode_batch(encoder, states)
            @test params[1, 1] ≈ 100.0
        end

        @testset "Negative range" begin
            config = [Dict("name" => "x", "range" => (-100.0, -10.0), "bits" => 4)]
            encoder = ParameterEncoder(config, ["x"]; grid_alignment=:center)

            states = collect(0:15)
            params = decode_batch(encoder, states)

            for (i, state) in enumerate(states)
                @test params[i, 1] ≈ decode(encoder, state)[1] atol=1e-12
                @test -100.0 < params[i, 1] < -10.0
            end
        end

        @testset "Asymmetric ranges" begin
            config = [
                Dict("name" => "x", "range" => (-100.0, 100.0), "bits" => 4),
                Dict("name" => "y", "range" => (0.0, 0.001), "bits" => 4),
            ]
            encoder = ParameterEncoder(config, ["x", "y"])

            states = collect(0:255)
            params = decode_batch(encoder, states)

            @test size(params) == (256, 2)
            @test all(-100.0 .< params[:, 1] .<= 100.0)
            @test all(0.0 .< params[:, 2] .<= 0.001)
        end

    end

    #==========================================================================#
    # Encode/Decode Roundtrip Consistency
    #==========================================================================#

    @testset "Roundtrip consistency" begin

        @testset "All configurations" begin
            for code_type in [:binary, :gray]
                for grid_alignment in [:right, :center]
                    config = [
                        Dict("name" => "x", "range" => (-5.0, 5.0), "bits" => 4),
                        Dict("name" => "y", "range" => (0.0, 10.0), "bits" => 4),
                    ]
                    encoder = ParameterEncoder(config, ["x", "y"];
                                               code_type=code_type,
                                               grid_alignment=grid_alignment)

                    # All 256 states
                    for state in 0:255
                        decoded = decode(encoder, state)
                        encoded = encode(encoder, decoded)
                        @test encoded == state
                    end
                end
            end
        end

    end

    #==========================================================================#
    # Edge Cases for gray_decode_scalar
    #==========================================================================#

    @testset "gray_decode_scalar edge cases" begin

        @testset "Zero" begin
            @test gray_decode_scalar(0) == 0
        end

        @testset "One" begin
            @test gray_decode_scalar(1) == 1
        end

        @testset "Powers of 2" begin
            for k in 0:62
                val = 1 << k
                g = gray_encode(val)
                @test gray_decode_scalar(g) == val
            end
        end

        @testset "Powers of 2 minus 1" begin
            for k in 1:62
                val = (1 << k) - 1
                g = gray_encode(val)
                @test gray_decode_scalar(g) == val
            end
        end

    end

end
