# src/qcore/EnergyCache.jl
# Energy vector caching with LRU eviction and disk persistence
# Replaces Python's 753-line subspace_cache.py with ~150 lines

using Serialization
using Printf: @sprintf

#==============================================================================#
# Types
#==============================================================================#

"""
    CacheEntry

Single cache entry storing an energy vector with metadata.

# Fields
- `data::Vector{Float64}`: The cached energy vector
- `created_at::Float64`: Unix timestamp when entry was created
- `size_bytes::Int`: Memory footprint in bytes
"""
struct CacheEntry
    data::Vector{Float64}
    created_at::Float64
    size_bytes::Int
end

"""
    CacheConfig

Configuration for cache behavior.

# Fields
- `memory_max_mb::Int`: Maximum memory usage in MB (default: 1024)
- `disk_cache_dir::Union{String, Nothing}`: Disk cache directory (nothing = disabled)

# Future Extensions (interface reserved)
- `hot_disk_dir`: SSD cache for frequently accessed data
- `cold_disk_dir`: HDD cache for rarely accessed data
"""
struct CacheConfig
    memory_max_mb::Int
    disk_cache_dir::Union{String, Nothing}
    # Reserved for future dual-directory support:
    # hot_disk_dir::Union{String, Nothing}
    # cold_disk_dir::Union{String, Nothing}
end

CacheConfig(; memory_max_mb::Int=1024, disk_cache_dir::Union{String, Nothing}=nothing) =
    CacheConfig(memory_max_mb, disk_cache_dir)

"""
    LRUCache

LRU (Least Recently Used) cache for energy vectors.

Three-layer caching: Memory → Disk → Recomputation.
Cache stores CPU `Vector{Float64}`, GPU conversion done on demand via `cu(Float32.(Ez))`.

# Fields
- `config::CacheConfig`: Cache configuration
- `entries::Dict{String, CacheEntry}`: Key → entry mapping
- `access_order::Vector{String}`: LRU order (most recent at end)
- `current_bytes::Int`: Current memory usage in bytes
"""
mutable struct LRUCache
    config::CacheConfig
    entries::Dict{String, CacheEntry}
    access_order::Vector{String}
    current_bytes::Int
end

function LRUCache(; memory_max_mb::Int=1024, disk_cache_dir::Union{String, Nothing}=nothing)
    config = CacheConfig(memory_max_mb, disk_cache_dir)
    LRUCache(config, Dict{String, CacheEntry}(), String[], 0)
end

#==============================================================================#
# Key Generation
#==============================================================================#

"""
    make_fullspace_key(encoder::ParameterEncoder, energy_id::String) -> String

Generate cache key for QMCMC full-space energy vector.

# Example
```julia
key = make_fullspace_key(encoder, "rastrigin")
# "full_20_rastrigin" for 20-bit encoder
```
"""
make_fullspace_key(encoder, energy_id::String) = "full_$(encoder.total_bits)_$(energy_id)"

"""
    make_subspace_key(var_indices, fixed_gridded, bits, domain, energy_id) -> String

Generate cache key for QSGD subspace energy vector.

# Arguments
- `var_indices`: Tuple of variable dimension indices (1-indexed)
- `fixed_gridded`: Vector of gridded fixed dimension values
- `bits`: Bits per variable dimension
- `domain`: (min, max) tuple for variable dimensions
- `energy_id`: String identifier for the energy function

# Example
```julia
key = make_subspace_key((1, 3), [2.0, 3.1], 8, (-4.0, 4.0), "rastrigin")
# "sub_(1,3)_(2.00,3.10)_8_-4.0to4.0_rastrigin"
```
"""
function make_subspace_key(var_indices, fixed_gridded, bits::Int, domain::Tuple, energy_id::String)
    vi = join(var_indices, ",")
    fv = join([@sprintf("%.2f", v) for v in fixed_gridded], ",")
    "sub_($vi)_($fv)_$(bits)_$(domain[1])to$(domain[2])_$(energy_id)"
end

"""
    grid_fixed_dims(ndim_point, var_indices, grid_size) -> Vector{Float64}

Snap fixed dimensions to grid for cache key consistency.

QSGD optimizes `var_indices` dimensions while others are fixed.
Gridding fixed dimensions allows cache reuse for nearby points.

# Arguments
- `ndim_point`: Current n-dimensional point
- `var_indices`: Indices of variable dimensions (1-indexed)
- `grid_size`: Grid spacing for snapping

# Example
```julia
ndim_point = [1.05, 2.0, 3.14]
var_indices = (1,)  # optimize dimension 1
fixed_gridded = grid_fixed_dims(ndim_point, var_indices, 0.1)
# [2.0, 3.1] - dimensions 2 and 3 snapped to 0.1 grid
```
"""
function grid_fixed_dims(ndim_point, var_indices, grid_size::Real)
    fixed_dims = setdiff(1:length(ndim_point), var_indices)
    [round(ndim_point[d] / grid_size) * grid_size for d in fixed_dims]
end

#==============================================================================#
# Core Cache Functions
#==============================================================================#

"""
    cached_energy_vector(compute::Function, cache::LRUCache, key::String) -> Vector{Float64}

Get energy vector from cache or compute it.

Three-layer lookup:
1. Memory cache hit → return immediately
2. Disk cache hit → load to memory → return
3. Cache miss → compute → save to disk → store in memory → return

# Arguments
- `compute`: Zero-argument function that computes the energy vector
- `cache`: LRUCache instance
- `key`: Cache key (use `make_fullspace_key` or `make_subspace_key`)

# Example
```julia
Ez = cached_energy_vector(cache, key) do
    build_energy_vector(energy, encoder)
end
```

# Note
Function argument is first to support Julia's `do` block syntax.
"""
function cached_energy_vector(compute::Function, cache::LRUCache, key::String)::Vector{Float64}
    # Layer 1: Memory cache
    if haskey(cache.entries, key)
        _touch!(cache, key)
        return cache.entries[key].data
    end

    # Layer 2: Disk cache
    if cache.config.disk_cache_dir !== nothing
        data = _load_from_disk(cache.config.disk_cache_dir, key)
        if data !== nothing
            _put!(cache, key, data)
            return data
        end
    end

    # Layer 3: Compute
    data = compute()

    # Save to disk
    if cache.config.disk_cache_dir !== nothing
        _save_to_disk(cache.config.disk_cache_dir, key, data)
    end

    # Store in memory
    _put!(cache, key, data)
    return data
end

# LRU internal: add entry to cache
function _put!(cache::LRUCache, key::String, data::Vector{Float64})
    size_bytes = sizeof(data)
    max_bytes = cache.config.memory_max_mb * 1024^2

    # Evict if needed
    _evict_if_needed!(cache, size_bytes, max_bytes)

    # Add new entry
    entry = CacheEntry(data, time(), size_bytes)
    cache.entries[key] = entry
    push!(cache.access_order, key)
    cache.current_bytes += size_bytes
end

# LRU internal: mark key as recently used
function _touch!(cache::LRUCache, key::String)
    idx = findfirst(==(key), cache.access_order)
    if idx !== nothing
        deleteat!(cache.access_order, idx)
        push!(cache.access_order, key)
    end
end

# LRU internal: evict oldest entries until space available
function _evict_if_needed!(cache::LRUCache, new_size::Int, max_bytes::Int)
    while cache.current_bytes + new_size > max_bytes && !isempty(cache.access_order)
        oldest_key = popfirst!(cache.access_order)
        if haskey(cache.entries, oldest_key)
            cache.current_bytes -= cache.entries[oldest_key].size_bytes
            delete!(cache.entries, oldest_key)
        end
    end
end

# Disk I/O
function _load_from_disk(dir::String, key::String)::Union{Vector{Float64}, Nothing}
    path = joinpath(dir, _sanitize_key(key) * ".bin")
    isfile(path) || return nothing
    open(path, "r") do io
        deserialize(io)
    end
end

function _save_to_disk(dir::String, key::String, data::Vector{Float64})
    mkpath(dir)
    path = joinpath(dir, _sanitize_key(key) * ".bin")
    open(path, "w") do io
        serialize(io, data)
    end
end

# Sanitize key for filesystem (replace unsafe chars)
_sanitize_key(key::String) = replace(key, r"[^\w\-\.]" => "_")

#==============================================================================#
# Cache Management
#==============================================================================#

"""
    clear!(cache::LRUCache)

Clear all entries from memory cache.
"""
function clear!(cache::LRUCache)
    empty!(cache.entries)
    empty!(cache.access_order)
    cache.current_bytes = 0
end

"""
    clear_disk!(cache::LRUCache)

Delete all files in the disk cache directory.
"""
function clear_disk!(cache::LRUCache)
    dir = cache.config.disk_cache_dir
    dir === nothing && return
    isdir(dir) || return
    for f in readdir(dir)
        endswith(f, ".bin") && rm(joinpath(dir, f))
    end
end

#==============================================================================#
# Subspace Helpers
#==============================================================================#

"""
    create_subspace_encoder(full_encoder, var_indices, bits_per_dim) -> ParameterEncoder

Create encoder for subspace optimization (QSGD).

# Arguments
- `full_encoder`: Original full-dimensional encoder
- `var_indices`: Indices of dimensions to optimize (1-indexed)
- `bits_per_dim`: Bits per dimension for subspace encoder

# Returns
- `ParameterEncoder` for the subspace with same domain as original
"""
function create_subspace_encoder(full_encoder, var_indices, bits_per_dim::Int)
    configs = ParamConfig[]
    names = String[]
    for (i, idx) in enumerate(var_indices)
        orig = full_encoder.ordered_configs[idx]
        push!(configs, ParamConfig("dim_$i", orig.range, bits_per_dim))
        push!(names, "dim_$i")
    end
    ParameterEncoder(configs, names;
        code_type=full_encoder.code_type,
        grid_alignment=full_encoder.grid_alignment)
end

"""
    create_subspace_energy(energy_func, ndim_point, var_indices) -> Function

Create energy function for subspace (closure over fixed dimensions).

# Arguments
- `energy_func`: Original n-dimensional energy function
- `ndim_point`: Current point in full space (provides fixed values)
- `var_indices`: Indices of dimensions to vary (1-indexed)

# Returns
- Function that takes subspace params and returns energy value

# Example
```julia
sub_energy = create_subspace_energy(rastrigin, [1.0, 2.0, 3.0], (1, 3))
# sub_energy([x1, x3]) evaluates rastrigin([x1, 2.0, x3])
```
"""
function create_subspace_energy(energy_func, ndim_point, var_indices)
    fixed_point = copy(ndim_point)
    function subspace_energy(sub_params)
        for (i, idx) in enumerate(var_indices)
            fixed_point[idx] = sub_params[i]
        end
        energy_func(fixed_point)
    end
end
