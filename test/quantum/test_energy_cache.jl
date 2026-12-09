# test/test_energy_cache.jl
# Unit tests for EnergyCache.jl

using Test
using qADV

@testset "EnergyCache.jl" begin

    #==========================================================================#
    # Key Generation Tests
    #==========================================================================#
    @testset "make_fullspace_key" begin
        config = [ParamConfig("x", (-4.0, 4.0), 10)]
        encoder = ParameterEncoder(config, ["x"])

        # Basic format
        key = make_fullspace_key(encoder, "rastrigin")
        @test key == "full_10_rastrigin"

        # Same inputs → same key
        key2 = make_fullspace_key(encoder, "rastrigin")
        @test key == key2

        # Different bits → different key
        config2 = [ParamConfig("x", (-4.0, 4.0), 8)]
        encoder2 = ParameterEncoder(config2, ["x"])
        key3 = make_fullspace_key(encoder2, "rastrigin")
        @test key3 == "full_8_rastrigin"
        @test key != key3

        # Different energy_id → different key
        key4 = make_fullspace_key(encoder, "quadratic")
        @test key4 == "full_10_quadratic"
        @test key != key4
    end

    @testset "make_subspace_key" begin
        # Basic format
        key = make_subspace_key((1, 3), [2.0, 3.1], 8, (-4.0, 4.0), "rastrigin")
        @test contains(key, "sub_")
        @test contains(key, "(1,3)")
        @test contains(key, "8")
        @test contains(key, "-4.0to4.0")
        @test contains(key, "rastrigin")

        # Same inputs → same key
        key2 = make_subspace_key((1, 3), [2.0, 3.1], 8, (-4.0, 4.0), "rastrigin")
        @test key == key2

        # Different var_indices → different key
        key3 = make_subspace_key((2,), [2.0, 3.1], 8, (-4.0, 4.0), "rastrigin")
        @test key != key3

        # Different fixed_gridded → different key
        key4 = make_subspace_key((1, 3), [2.5, 3.1], 8, (-4.0, 4.0), "rastrigin")
        @test key != key4
    end

    @testset "grid_fixed_dims" begin
        # Basic case: 3D, optimize dim 1
        ndim_point = [1.05, 2.0, 3.14]
        var_indices = (1,)
        fixed = grid_fixed_dims(ndim_point, var_indices, 0.1)
        @test length(fixed) == 2  # dims 2 and 3
        @test fixed[1] ≈ 2.0 atol=1e-10
        @test fixed[2] ≈ 3.1 atol=1e-10  # 3.14 → 3.1

        # Optimize 2 dims
        var_indices2 = (1, 3)
        fixed2 = grid_fixed_dims(ndim_point, var_indices2, 0.1)
        @test length(fixed2) == 1  # only dim 2
        @test fixed2[1] ≈ 2.0 atol=1e-10

        # Empty var_indices → all dims fixed
        var_indices3 = ()
        fixed3 = grid_fixed_dims(ndim_point, var_indices3, 0.1)
        @test length(fixed3) == 3

        # Different grid size
        fixed4 = grid_fixed_dims([1.27, 2.0, 3.14], (1,), 0.5)
        @test fixed4[1] ≈ 2.0 atol=1e-10
        @test fixed4[2] ≈ 3.0 atol=1e-10  # 3.14 → 3.0
    end

    #==========================================================================#
    # LRUCache Tests
    #==========================================================================#
    @testset "LRUCache construction" begin
        # Default constructor
        cache = LRUCache()
        @test cache.config.memory_max_mb == 1024
        @test cache.config.disk_cache_dir === nothing
        @test isempty(cache.entries)
        @test cache.current_bytes == 0

        # Custom config
        cache2 = LRUCache(memory_max_mb=512, disk_cache_dir="/tmp/test")
        @test cache2.config.memory_max_mb == 512
        @test cache2.config.disk_cache_dir == "/tmp/test"
    end

    @testset "Memory cache hit/miss" begin
        cache = LRUCache(memory_max_mb=100)
        compute_count = Ref(0)

        key = "test_key"
        Ez = cached_energy_vector(cache, key) do
            compute_count[] += 1
            randn(1024)
        end

        @test compute_count[] == 1
        @test length(Ez) == 1024

        # Second call should hit cache
        Ez2 = cached_energy_vector(cache, key) do
            compute_count[] += 1
            randn(1024)
        end

        @test compute_count[] == 1  # No additional compute
        @test Ez2 == Ez  # Same data returned
    end

    @testset "LRU eviction" begin
        # Small cache: ~16 KB max (2 entries of 8 KB each)
        cache = LRUCache(memory_max_mb=1)  # 1 MB for simplicity
        # Each Vector{Float64} of length 1024 is 8 KB

        # Fill cache
        Ez1 = cached_energy_vector(cache, "key1") do
            fill(1.0, 128 * 1024)  # 1 MB
        end

        Ez2 = cached_energy_vector(cache, "key2") do
            fill(2.0, 128 * 1024)  # 1 MB - should evict key1
        end

        # key1 should be evicted
        @test !haskey(cache.entries, "key1")
        @test haskey(cache.entries, "key2")
    end

    @testset "LRU access order update" begin
        # 测试：访问后 LRU 顺序正确更新
        # 场景：存 A, B, C → 访问 A → 存 D → 应踢 B（不是 A）

        # 每个条目约 320KB，缓存限制 1MB，最多容纳 3 个
        entry_size = 40 * 1024  # 40K elements = 320KB
        cache = LRUCache(memory_max_mb=1)

        # 存入 A, B, C
        cached_energy_vector(cache, "A") do
            fill(1.0, entry_size)
        end
        cached_energy_vector(cache, "B") do
            fill(2.0, entry_size)
        end
        cached_energy_vector(cache, "C") do
            fill(3.0, entry_size)
        end

        @test haskey(cache.entries, "A")
        @test haskey(cache.entries, "B")
        @test haskey(cache.entries, "C")

        # 访问 A，使其变为最新
        cached_energy_vector(cache, "A") do
            error("不应重新计算")
        end

        # access_order 末尾应该是 A
        @test cache.access_order[end] == "A"

        # 存入 D，应该踢掉 B（最老），不是 A
        cached_energy_vector(cache, "D") do
            fill(4.0, entry_size)
        end

        @test !haskey(cache.entries, "B")  # B 被踢
        @test haskey(cache.entries, "A")   # A 还在（因为刚访问过）
        @test haskey(cache.entries, "C")   # C 还在
        @test haskey(cache.entries, "D")   # D 是新的
    end

    @testset "clear! function" begin
        cache = LRUCache()

        cached_energy_vector(cache, "k1") do
            randn(100)
        end
        cached_energy_vector(cache, "k2") do
            randn(100)
        end

        @test length(cache.entries) == 2
        @test cache.current_bytes > 0

        clear!(cache)

        @test isempty(cache.entries)
        @test isempty(cache.access_order)
        @test cache.current_bytes == 0
    end

    #==========================================================================#
    # Disk Cache Tests
    #==========================================================================#
    @testset "Disk cache hit/miss" begin
        test_dir = mktempdir()
        try
            cache = LRUCache(disk_cache_dir=test_dir)
            compute_count = Ref(0)

            key = "disk_test"
            Ez = cached_energy_vector(cache, key) do
                compute_count[] += 1
                collect(1.0:100.0)
            end

            @test compute_count[] == 1

            # Clear memory, should load from disk
            clear!(cache)
            @test !haskey(cache.entries, key)

            Ez2 = cached_energy_vector(cache, key) do
                compute_count[] += 1
                collect(1.0:100.0)
            end

            @test compute_count[] == 1  # Still 1, loaded from disk
            @test Ez2 == Ez
        finally
            rm(test_dir, recursive=true, force=true)
        end
    end

    @testset "clear_disk! function" begin
        test_dir = mktempdir()
        try
            cache = LRUCache(disk_cache_dir=test_dir)

            cached_energy_vector(cache, "k1") do
                randn(100)
            end

            # Check .bin file exists
            bin_files = filter(f -> endswith(f, ".bin"), readdir(test_dir))
            @test length(bin_files) == 1

            clear_disk!(cache)

            bin_files = filter(f -> endswith(f, ".bin"), readdir(test_dir))
            @test isempty(bin_files)

            # Memory should still have the entry
            @test haskey(cache.entries, "k1")
        finally
            rm(test_dir, recursive=true, force=true)
        end
    end

    @testset "Disk data consistency (large vector)" begin
        # 测试：大数据量磁盘往返后数据完全一致
        test_dir = mktempdir()
        try
            cache = LRUCache(disk_cache_dir=test_dir)

            # 创建大向量 (2^20 = 1M 个元素，约 8MB)
            original_data = randn(2^20)

            cached_energy_vector(cache, "large_vector") do
                copy(original_data)
            end

            # 清空内存，强制从磁盘读取
            clear!(cache)

            recovered_data = cached_energy_vector(cache, "large_vector") do
                error("不应重新计算")
            end

            # 验证 bitwise 完全一致
            @test recovered_data == original_data
            @test length(recovered_data) == 2^20
        finally
            rm(test_dir, recursive=true, force=true)
        end
    end

    #==========================================================================#
    # Subspace Helper Tests
    #==========================================================================#
    @testset "create_subspace_encoder" begin
        # Full 3D encoder
        full_encoder = ParameterEncoder([
            ParamConfig("x", (-4.0, 4.0), 8),
            ParamConfig("y", (-4.0, 4.0), 8),
            ParamConfig("z", (-4.0, 4.0), 8),
        ], ["x", "y", "z"]; code_type=:gray, grid_alignment=:center)

        # Subspace: dims 1 and 3
        sub_encoder = create_subspace_encoder(full_encoder, (1, 3), 6)

        @test sub_encoder.total_bits == 12  # 2 dims × 6 bits
        @test sub_encoder.code_type == :gray
        @test sub_encoder.grid_alignment == :center
        @test length(sub_encoder.ordered_configs) == 2

        # Ranges should match original dims 1 and 3
        @test sub_encoder.ordered_configs[1].range == (-4.0, 4.0)
        @test sub_encoder.ordered_configs[2].range == (-4.0, 4.0)
    end

    @testset "create_subspace_energy" begin
        # Simple quadratic function
        quadratic(x) = sum(x.^2)

        # Full point
        ndim_point = [1.0, 2.0, 3.0]
        var_indices = (1, 3)

        sub_energy = create_subspace_energy(quadratic, ndim_point, var_indices)

        # sub_energy([x1, x3]) should equal quadratic([x1, 2.0, x3])
        sub_params = [0.5, 0.5]
        expected = quadratic([0.5, 2.0, 0.5])
        @test sub_energy(sub_params) ≈ expected

        # Different sub_params
        sub_params2 = [1.0, 1.0]
        expected2 = quadratic([1.0, 2.0, 1.0])
        @test sub_energy(sub_params2) ≈ expected2
    end

    #==========================================================================#
    # Integration Tests
    #==========================================================================#
    @testset "Full workflow: QMCMC-style caching" begin
        test_dir = mktempdir()
        try
            config = [ParamConfig("x", (-4.0, 4.0), 8)]
            encoder = ParameterEncoder(config, ["x"]; code_type=:gray)
            energy = ContinuousEnergy(x -> sum(x.^2))

            cache = LRUCache(memory_max_mb=10, disk_cache_dir=test_dir)
            key = make_fullspace_key(encoder, "quadratic")

            # First call
            Ez = cached_energy_vector(cache, key) do
                build_energy_vector(energy, encoder)
            end

            @test length(Ez) == 256  # 2^8

            # Verify energy values
            for i in 0:255
                params = decode(encoder, i)
                expected_energy = sum(params.^2)
                @test Ez[i+1] ≈ expected_energy atol=1e-10
            end

            # Second call from cache
            Ez2 = cached_energy_vector(cache, key) do
                error("Should not compute!")
            end
            @test Ez == Ez2
        finally
            rm(test_dir, recursive=true, force=true)
        end
    end

    @testset "Full workflow: QSGD-style subspace caching" begin
        test_dir = mktempdir()
        try
            # Full 2D encoder
            full_encoder = ParameterEncoder([
                ParamConfig("x", (-4.0, 4.0), 6),
                ParamConfig("y", (-4.0, 4.0), 6),
            ], ["x", "y"]; code_type=:gray)

            quadratic(x) = sum(x.^2)

            cache = LRUCache(disk_cache_dir=test_dir)

            # Current point
            ndim_point = [1.0, 2.0]
            var_indices = (1,)  # Optimize x only
            grid_size = 0.5

            fixed_gridded = grid_fixed_dims(ndim_point, var_indices, grid_size)
            key = make_subspace_key(var_indices, fixed_gridded, 6, (-4.0, 4.0), "quad")

            sub_encoder = create_subspace_encoder(full_encoder, var_indices, 6)
            sub_energy = create_subspace_energy(quadratic, ndim_point, var_indices)

            # Build and cache subspace energy vector
            Ez_sub = cached_energy_vector(cache, key) do
                build_energy_vector(ContinuousEnergy(sub_energy), sub_encoder)
            end

            @test length(Ez_sub) == 64  # 2^6

            # Verify: sub_energy at each grid point
            for i in 0:63
                sub_params = decode(sub_encoder, i)
                expected = quadratic([sub_params[1], 2.0])  # y fixed at 2.0
                @test Ez_sub[i+1] ≈ expected atol=1e-10
            end
        finally
            rm(test_dir, recursive=true, force=true)
        end
    end

    #==========================================================================#
    # QSGD Scenario Tests: ndim_point changes during optimization
    #==========================================================================#
    @testset "QSGD: ndim_point change within same grid cell → cache hit" begin
        # 场景：优化过程中 ndim_point 微小变化，固定维度仍在同一网格
        # 期望：缓存命中，不重新计算

        cache = LRUCache()
        compute_count = Ref(0)

        # 3D 问题，优化维度 1，固定维度 2 和 3
        var_indices = (1,)
        grid_size = 0.1

        # 第一个点
        ndim_point1 = [1.05, 2.03, 3.07]
        fixed_gridded1 = grid_fixed_dims(ndim_point1, var_indices, grid_size)
        key1 = make_subspace_key(var_indices, fixed_gridded1, 8, (-4.0, 4.0), "test")

        cached_energy_vector(cache, key1) do
            compute_count[] += 1
            randn(256)
        end

        @test compute_count[] == 1

        # 第二个点：固定维度微小变化，仍在同一网格
        # 2.03 → 2.04 (都在 2.0 网格，边界在 2.05), 3.07 → 3.08 (都在 3.1 网格)
        ndim_point2 = [1.15, 2.04, 3.08]
        fixed_gridded2 = grid_fixed_dims(ndim_point2, var_indices, grid_size)
        key2 = make_subspace_key(var_indices, fixed_gridded2, 8, (-4.0, 4.0), "test")

        # 验证键相同
        @test key1 == key2
        @test fixed_gridded1 == fixed_gridded2

        # 再次请求，应该命中缓存
        cached_energy_vector(cache, key2) do
            compute_count[] += 1
            randn(256)
        end

        @test compute_count[] == 1  # 没有重新计算
    end

    @testset "QSGD: ndim_point change crosses grid boundary → cache miss" begin
        # 场景：优化过程中 ndim_point 变化超过网格边界
        # 期望：缓存未命中，需要重新计算

        cache = LRUCache()
        compute_count = Ref(0)

        var_indices = (1,)
        grid_size = 0.1

        # 第一个点
        ndim_point1 = [1.05, 2.03, 3.07]
        fixed_gridded1 = grid_fixed_dims(ndim_point1, var_indices, grid_size)
        key1 = make_subspace_key(var_indices, fixed_gridded1, 8, (-4.0, 4.0), "test")

        cached_energy_vector(cache, key1) do
            compute_count[] += 1
            randn(256)
        end

        @test compute_count[] == 1

        # 第二个点：固定维度跨越网格边界
        # 2.03 → 2.15 (2.0 → 2.2), 3.07 → 3.25 (3.1 → 3.2)
        ndim_point2 = [1.05, 2.15, 3.25]
        fixed_gridded2 = grid_fixed_dims(ndim_point2, var_indices, grid_size)
        key2 = make_subspace_key(var_indices, fixed_gridded2, 8, (-4.0, 4.0), "test")

        # 验证键不同
        @test key1 != key2
        @test fixed_gridded1 != fixed_gridded2

        # 再次请求，应该未命中，触发重新计算
        cached_energy_vector(cache, key2) do
            compute_count[] += 1
            randn(256)
        end

        @test compute_count[] == 2  # 重新计算了
    end

    @testset "QSGD: different var_indices → different cache entries" begin
        # 场景：同一个 ndim_point，但优化不同的维度组合
        # 期望：生成不同的缓存条目

        cache = LRUCache()

        ndim_point = [1.0, 2.0, 3.0]
        grid_size = 0.1

        # 优化维度 1
        var_indices_1 = (1,)
        fixed_1 = grid_fixed_dims(ndim_point, var_indices_1, grid_size)
        key_1 = make_subspace_key(var_indices_1, fixed_1, 8, (-4.0, 4.0), "test")

        cached_energy_vector(cache, key_1) do
            fill(1.0, 256)
        end

        # 优化维度 2
        var_indices_2 = (2,)
        fixed_2 = grid_fixed_dims(ndim_point, var_indices_2, grid_size)
        key_2 = make_subspace_key(var_indices_2, fixed_2, 8, (-4.0, 4.0), "test")

        cached_energy_vector(cache, key_2) do
            fill(2.0, 256)
        end

        # 优化维度 1 和 3
        var_indices_13 = (1, 3)
        fixed_13 = grid_fixed_dims(ndim_point, var_indices_13, grid_size)
        key_13 = make_subspace_key(var_indices_13, fixed_13, 8, (-4.0, 4.0), "test")

        cached_energy_vector(cache, key_13) do
            fill(3.0, 256)
        end

        # 验证三个独立的缓存条目
        @test length(cache.entries) == 3
        @test key_1 != key_2
        @test key_1 != key_13
        @test key_2 != key_13

        # 验证数据正确区分
        @test cache.entries[key_1].data[1] == 1.0
        @test cache.entries[key_2].data[1] == 2.0
        @test cache.entries[key_13].data[1] == 3.0
    end

    @testset "QSGD: multiple quantum jumps reuse same cache" begin
        # 场景：模拟 QSGD 多次量子跳跃，固定维度变化小于 grid_size
        # 期望：多次跳跃复用同一个缓存条目

        cache = LRUCache()
        compute_count = Ref(0)

        var_indices = (1,)  # 优化第一维
        grid_size = 0.5    # 较大的网格

        # 模拟 10 次量子跳跃
        for i in 1:10
            # 每次跳跃，第一维变化，固定维度微小扰动 (< grid_size)
            ndim_point = [
                randn(),              # 优化维度，随机变化
                2.0 + 0.1 * randn(),  # 固定维度，小扰动
                3.0 + 0.1 * randn()   # 固定维度，小扰动
            ]

            fixed_gridded = grid_fixed_dims(ndim_point, var_indices, grid_size)
            key = make_subspace_key(var_indices, fixed_gridded, 8, (-4.0, 4.0), "test")

            cached_energy_vector(cache, key) do
                compute_count[] += 1
                randn(256)
            end
        end

        # 所有 10 次跳跃应该只计算 1 次（假设扰动足够小）
        # 注：由于 randn() 可能偶尔跨越边界，允许最多 2 次
        @test compute_count[] <= 2
        @test length(cache.entries) <= 2
    end

end
