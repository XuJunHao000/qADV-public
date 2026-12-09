# PauliNoise_GPU.jl
# GPU-accelerated apply_noise! + noisy_{evolve!, grover_search} for
# anisotropic Pauli channels.
#
# Single-qubit Pauli operators on a state vector:
#   X_i: swap amplitudes at addresses j and j ⊕ (1<<i)
#   Z_i: multiply by -1 where bit i of j is set
#   Y_i: ±i·X_i·Z_i (global phase ±i dropped, FEATURE §5.9)
#
# Design choices (FEATURE §5.8 locked):
#   - CPU-side RNG samples per-qubit error events, then launches one kernel
#     per erring qubit. For sparse errors (n·p_eq ≪ 1) only a few launches
#     per step, keeping overhead low.
#   - Each kernel is O(N / thread) memory-bound; no shared memory needed.
#
# This file is included by ext/qADVCUDAExt.jl when CUDA is loaded.

using Random: rand

const PAULI_GPU_BLOCK = 256

#==============================================================================#
# CUDA kernels
#==============================================================================#

"""
X_i gate: swap state[a] <-> state[b] where b = a ⊕ bit.
Launched over half the addresses (each thread handles one pair).
"""
function pauli_x_kernel!(state::CuDeviceVector{Complex{T}}, bit::Int,
                          n_pairs::Int) where {T<:AbstractFloat}
    idx = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    if idx <= n_pairs
        # Map the flat thread idx ∈ [1, N/2] to a state-vector pair.
        # Use the standard "low-half" enumeration:
        #   block = 2·bit;  base = (idx-1) ÷ bit · block;  off = (idx-1) mod bit
        base = ((idx - 1) ÷ bit) * (2 * bit)
        off = (idx - 1) - ((idx - 1) ÷ bit) * bit
        a = base + off + 1           # 1-indexed low address
        b = a + bit                   # 1-indexed high address
        tmp = state[a]
        state[a] = state[b]
        state[b] = tmp
    end
    return nothing
end

"""
Z_i gate: multiply state[j] by -1 where bit i of (j-1) is 1.
"""
function pauli_z_kernel!(state::CuDeviceVector{Complex{T}}, bit::Int,
                          N::Int) where {T<:AbstractFloat}
    idx = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    if idx <= N
        if ((idx - 1) & bit) != 0
            state[idx] = -state[idx]
        end
    end
    return nothing
end

"""
Y_i gate (with global phase ±i dropped):
   (s_a, s_b)  →  (-s_b, s_a)
where a is the low partner (bit i = 0) and b = a ⊕ bit (bit i = 1).
"""
function pauli_y_kernel!(state::CuDeviceVector{Complex{T}}, bit::Int,
                          n_pairs::Int) where {T<:AbstractFloat}
    idx = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    if idx <= n_pairs
        base = ((idx - 1) ÷ bit) * (2 * bit)
        off = (idx - 1) - ((idx - 1) ÷ bit) * bit
        a = base + off + 1
        b = a + bit
        s_a = state[a]
        s_b = state[b]
        state[a] = -s_b
        state[b] = s_a
    end
    return nothing
end

#==============================================================================#
# GPU apply_noise!
#==============================================================================#

"""
    apply_noise!(state::CuVector, channel::PauliNoiseChannel) -> state

GPU MCWF one-step. CPU-side RNG samples per-qubit events; one kernel per
erring qubit. Respects zero-cost fallback at `channel.p_eq == 0.0`.

Memory pattern: each erring qubit launches one O(N/2) kernel that reads and
writes the state vector. With n·p_eq ≪ 1 the expected kernels per call is
≈ 0 (→ 1), ⇒ near-zero overhead.
"""
function qADV.apply_noise!(
    state::CuVector{Complex{T}},
    channel::qADV.PauliNoiseChannel,
) where {T<:AbstractFloat}
    channel.p_eq == 0.0 && return state

    n = channel.n_qubits
    N = length(state)
    N == 1 << n || throw(DimensionMismatch(
        "state length $N != 2^$n = $(1 << n)"))

    p_x, p_y, p_z = channel.p_x, channel.p_y, channel.p_z
    rng = channel.rng

    n_pairs = N ÷ 2
    grid_pair = cld(n_pairs, PAULI_GPU_BLOCK)
    grid_full = cld(N, PAULI_GPU_BLOCK)

    @inbounds for i in 0:n-1
        u = rand(rng)
        if u < p_x
            bit = 1 << i
            @cuda threads=PAULI_GPU_BLOCK blocks=grid_pair pauli_x_kernel!(
                state, bit, n_pairs)
        elseif u < p_x + p_y
            bit = 1 << i
            @cuda threads=PAULI_GPU_BLOCK blocks=grid_pair pauli_y_kernel!(
                state, bit, n_pairs)
        elseif u < p_x + p_y + p_z
            bit = 1 << i
            @cuda threads=PAULI_GPU_BLOCK blocks=grid_full pauli_z_kernel!(
                state, bit, N)
        end
        # else: identity (no kernel launched, no work)
    end
    state
end

#==============================================================================#
# noisy_evolve! for GPUExactTrotterEvolution / GPUThresholdTrotterEvolution
#==============================================================================#

"""
    noisy_evolve!(state::CuVector, te::GPUExactTrotterEvolution, channel;
                  trotter_steps=100) -> state

GPU Trotter + interleaved Pauli channel. Zero-cost when channel.p_eq == 0.
"""
function qADV.noisy_evolve!(
    state::CuVector{Complex{T}},
    te::GPUExactTrotterEvolution{T},
    channel::qADV.PauliNoiseChannel;
    trotter_steps::Int = 100,
) where {T<:AbstractFloat}
    trotter_steps >= 0 || throw(ArgumentError(
        "trotter_steps must be ≥ 0, got $trotter_steps"))
    trotter_steps == 0 && return state

    if channel.p_eq == 0.0
        return qADV.evolve!(state, te; trotter_steps=trotter_steps)
    end
    @inbounds for _ in 1:trotter_steps
        qADV.evolve!(state, te; trotter_steps=1)
        qADV.apply_noise!(state, channel)
    end
    state
end

function qADV.noisy_evolve!(
    state::CuVector{Complex{T}},
    te::GPUThresholdTrotterEvolution{T},
    channel::qADV.PauliNoiseChannel;
    trotter_steps::Int = 100,
) where {T<:AbstractFloat}
    trotter_steps >= 0 || throw(ArgumentError(
        "trotter_steps must be ≥ 0, got $trotter_steps"))
    trotter_steps == 0 && return state
    if channel.p_eq == 0.0
        return qADV.evolve!(state, te; trotter_steps=trotter_steps)
    end
    @inbounds for _ in 1:trotter_steps
        qADV.evolve!(state, te; trotter_steps=1)
        qADV.apply_noise!(state, channel)
    end
    state
end

#==============================================================================#
# noisy_grover_search_gpu — GPU Grover + noise per iteration
#==============================================================================#

"""
    noisy_grover_search_gpu(ge_gpu::GPUGroverEvolution, channel; iterations) -> CuVector

GPU version of `noisy_grover_search`. Uses the GPU Grover kernels defined in
`GroverEvolution_GPU.jl`. Bit-exact to `grover_search_gpu(ge; iterations)` at
channel.p_eq == 0.
"""
function qADV.noisy_grover_search_gpu(
    ge_gpu::GPUGroverEvolution{T},
    channel::qADV.PauliNoiseChannel;
    iterations::Int,
) where {T<:AbstractFloat}
    iterations >= 0 || throw(ArgumentError("iterations must be ≥ 0"))
    if channel.p_eq == 0.0
        return grover_search_gpu(ge_gpu; iterations=iterations)
    end
    state = grover_search_gpu(ge_gpu; iterations=0)  # init |s⟩
    @inbounds for _ in 1:iterations
        grover_iterate_gpu!(state, ge_gpu; iterations=1)
        qADV.apply_noise!(state, channel)
    end
    state
end

#==============================================================================#
# noisy_step_gas_gpu! — GPU mirror of CPU noisy_step_gas! (PauliNoise.jl:371)
#==============================================================================#

"""
    noisy_step_gas_gpu!(gas::GroverAdaptiveSearch, channel::PauliNoiseChannel)

GPU version of `noisy_step_gas!`. Inner Grover round runs on GPU via
`noisy_grover_search_gpu`, then a single measurement is drawn from the
resulting `CuVector` state via the GPU two-stage hierarchical sampler
(`qADV.sample(state::CuVector, 1)`). Classical bookkeeping (BBHT schedule,
threshold update, trajectory) is identical to the CPU path.

At `channel.p_eq == 0.0` falls back to CPU `step_gas!` (uses analytic
sinc² sampler — no state vector needed, GPU offers no benefit on the ideal
path). Bit-exact equivalent to CPU `noisy_step_gas!` at p=0.
"""
function qADV.noisy_step_gas_gpu!(gas::qADV.GroverAdaptiveSearch,
                                      channel::qADV.PauliNoiseChannel)
    if channel.p_eq == 0.0
        return qADV.step_gas!(gas)
    end

    m = gas.schedule.m_current
    j = rand(gas.rng, 0:m-1)

    marked_indices = findall(e -> e < gas.current_threshold, gas.Ez) .- 1
    if isempty(marked_indices)
        round_idx = length(gas.trajectory) + 1
        entry = (round=round_idx, threshold=gas.current_threshold,
                 k_used=0, z_out=gas.best_z, improved=false,
                 cumulative_queries=gas.cumulative_queries)
        push!(gas.trajectory, entry)
        return (improved=false, z_out=gas.best_z, exhausted=true)
    end

    # GPU Grover sample. ge_gpu rebuilt every round because E0 (threshold)
    # changes when GAS finds an improvement; Ez upload is 8B × 2^n e.g. 4 MB
    # at n=19, ~4 μs at 1 TB/s GPU bandwidth — negligible vs Grover iteration cost.
    ge_gpu = GPUGroverEvolution(gas.n_qubits, gas.Ez, gas.current_threshold;
                                 precision = Float64)
    state = qADV.noisy_grover_search_gpu(ge_gpu, channel; iterations = j)
    z_candidate = qADV.sample(state, 1; rng = gas.rng)[1]

    # Same measurement-aware accounting as step_gas!: j Grover iterations +
    # 1 marked-check (per qADV DESIGN §6.5).
    gas.cumulative_queries += j + 1

    candidate_energy = gas.Ez[z_candidate + 1]
    improved = candidate_energy < gas.current_threshold
    if improved
        # Optional threshold floor (attack-enumeration mode), same as step_gas!.
        new_threshold = candidate_energy
        if gas.threshold_floor !== nothing && new_threshold < gas.threshold_floor
            new_threshold = gas.threshold_floor
        end
        gas.current_threshold = new_threshold
        gas.best_z = z_candidate
        gas.best_energy = candidate_energy
        qADV.reset!(gas.schedule)
    else
        qADV.next_m!(gas.schedule)
    end

    round_idx = length(gas.trajectory) + 1
    entry = (round=round_idx, threshold=gas.current_threshold,
             k_used=j, z_out=z_candidate, improved=improved,
             cumulative_queries=gas.cumulative_queries)
    push!(gas.trajectory, entry)

    (improved=improved, z_out=z_candidate, exhausted=false)
end
