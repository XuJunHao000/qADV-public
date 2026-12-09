# qADVCUDAExt.jl
# GPU extension for qADV. Auto-loaded when `using CUDA; using qADV`.
#
# Provides the GPU implementation of `run_quantum_mh_chain_gpu` declared in
# src/samplers/resonance_sampler.jl. Keeping CUDA behind a package extension
# means loading qADV in a CPU-only context does NOT require CUDA.

module qADVCUDAExt

using CUDA
using Random: AbstractRNG, default_rng, MersenneTwister
using qADV
using Printf

# Quantum CUDA methods share this single package extension.
# Keep FWHT before evolution kernels and noise methods after evolution.
include(joinpath(@__DIR__, "..", "src", "quantum_core_algorithms", "Energy_GPU.jl"))
include(joinpath(@__DIR__, "..", "src", "quantum_core_algorithms", "FWHT_GPU.jl"))
include(joinpath(@__DIR__, "..", "src", "quantum_core_algorithms", "ExactTrotter_GPU.jl"))
include(joinpath(@__DIR__, "..", "src", "quantum_state_diagnostic_tools", "HyperCubeProbability_GPU.jl"))
include(joinpath(@__DIR__, "..", "src", "quantum_core_algorithms", "AverageMHAcceptance_GPU.jl"))
include(joinpath(@__DIR__, "..", "src", "quantum_state_diagnostic_tools", "HyperparameterSweepByAverageMHAcceptance_GPU.jl"))
include(joinpath(@__DIR__, "..", "src", "quantum_state_diagnostic_tools", "HammingShellProbability_GPU.jl"))
include(joinpath(@__DIR__, "..", "src", "quantum_core_algorithms", "GroverEvolution_GPU.jl"))
include(joinpath(@__DIR__, "..", "src", "quantum_core_algorithms", "AmplitudeAmplification_GPU.jl"))
include(joinpath(@__DIR__, "..", "src", "quantum_core_algorithms", "PauliNoise_GPU.jl"))
# Bring the stub declarations into scope so we can add methods to them.
import qADV: run_quantum_mh_chain_gpu,
             run_quench_bh_chain_gpu, run_quench_t_bh_chain_gpu,
             QuenchBHSampler, QuenchTBHSampler,
             ProposalInfo, SamplerResult


# Mirror the ParamSpec / _draw helpers from resonance_sampler.jl so we don't
# leak private API across the extension boundary. These are tiny utilities.
const ParamSpec = Union{Float64, Tuple{Float64, Float64}}
_draw(x::Float64, ::AbstractRNG) = x
_draw(x::Tuple{Float64, Float64}, rng::AbstractRNG) = x[1] + rand(rng) * (x[2] - x[1])


"""
    run_quantum_mh_chain_gpu(n_qubits, Ez, initial_state, n_steps;
                             gamma, t, dt=0.01, beta=1.0,
                             solution_set=nothing, rng=default_rng(),
                             precision=Float32)

GPU implementation of `run_quantum_mh_chain`. Produces a `SamplerResult`
identical in structure to the CPU version.

# GPU specifics
- `Ez` is uploaded to the GPU once as a `CuVector{precision}`.
- When `gamma isa Float64` the `GPUExactTrotterEvolution` is built once and
  reused every step (phase_z_half depends on gamma + dt only).
- `t` controls the Trotter step count (`round(Int, t/dt)`); no rebuild required.
- A single reusable `CuVector{Complex{T}}` state buffer is reset every step
  via `CUDA.fill!` + `CUDA.@allowscalar` for the basis-state spike.

# Precision
Default `Float32` is 5× faster than Float64 on consumer GPUs and halves memory;
sufficient for phase accumulation at γ≲0.5, t≲50. Pass `precision=Float64`
for validation runs.
"""
function qADV.run_quantum_mh_chain_gpu(
    n_qubits::Integer,
    Ez::Vector{Float64},
    initial_state::Integer,
    n_steps::Integer;
    gamma::ParamSpec,
    t::ParamSpec,
    dt::Float64 = 0.01,
    beta::Float64 = 1.0,
    solution_set::Union{Set{Int}, Nothing} = nothing,
    rng::AbstractRNG = default_rng(),
    precision::Type = Float32
)::SamplerResult
    N = 1 << n_qubits
    length(Ez) == N || throw(DimensionMismatch(
        "Ez length $(length(Ez)) != 2^$n_qubits = $N"))

    T = precision
    GPUTrotter = GPUExactTrotterEvolution

    # Upload energy landscape to GPU once
    Ez_gpu = CuArray(T.(Ez))

    # Reusable state buffer
    state_buf = CUDA.zeros(Complex{T}, N)

    samples = Vector{Int}(undef, Int(n_steps))
    proposals = ProposalInfo[]
    sizehint!(proposals, Int(n_steps))

    current_z = Int(initial_state)
    current_E = Ez[current_z + 1]
    accept_count = 0
    first_hit_index = nothing

    gamma_fixed = gamma isa Float64
    t_fixed = t isa Float64

    # Pre-cache te when gamma is fixed
    te_cached = gamma_fixed ? GPUTrotter(Int(n_qubits), Ez_gpu; gamma=gamma, dt=dt) : nothing
    steps_cached = t_fixed ? max(1, round(Int, t / dt)) : 0

    for step in 1:Int(n_steps)
        local te
        if gamma_fixed
            te = te_cached
        else
            γ_val = _draw(gamma, rng)
            te = GPUTrotter(Int(n_qubits), Ez_gpu; gamma=γ_val, dt=dt)
        end

        trotter_steps = t_fixed ? steps_cached : max(1, round(Int, _draw(t, rng) / dt))

        # Basis-state spike: |current_z⟩
        CUDA.fill!(state_buf, zero(Complex{T}))
        CUDA.@allowscalar state_buf[current_z + 1] = one(Complex{T})

        # Evolve in-place
        qADV.evolve!(state_buf, te; trotter_steps=trotter_steps)

        # Single sample via two-stage hierarchical sampler
        proposed_z = qADV.sample(state_buf, 1; rng=rng)[1]
        proposed_E = Ez[proposed_z + 1]

        push!(proposals, ProposalInfo(current_z, proposed_z, current_E, proposed_E))

        # Symmetric MH accept/reject for fixed (γ, t) since H is real symmetric
        ΔE = proposed_E - current_E
        if ΔE <= 0.0 || rand(rng) < exp(-beta * ΔE)
            current_z = proposed_z
            current_E = proposed_E
            accept_count += 1
        end

        samples[step] = current_z

        if solution_set !== nothing && first_hit_index === nothing && current_z in solution_set
            first_hit_index = step
        end
    end

    accept_rate = accept_count / Int(n_steps)

    # Reclaim GPU memory promptly
    CUDA.unsafe_free!(state_buf)
    CUDA.unsafe_free!(Ez_gpu)

    return SamplerResult(samples, accept_rate, proposals, first_hit_index)
end

# =============================================================================
# Quench-BH / Quench-T-BH GPU implementations
# =============================================================================
# CPU implementations live in src/samplers/quench_bh_sampler.jl /
# quench_t_bh_sampler.jl. GPU paths mirror the CPU code 1:1: only the
# inner Trotter `evolve!` and the |amp|² accumulation move to GPU. The
# Stage A hill-climb (n bit-flips × 1 Ez lookup) and the multinomial
# sampling on the time-averaged P_avg stay on CPU — they are O(N) classical
# work that does not amortise GPU launch overhead.
#
# Lifted from `run_quench_bh_chain!` / `run_quench_t_bh_chain!`. Any change
# to the CPU control flow MUST be mirrored here (and vice versa).

"""
    _quench_evolve_p_avg_gpu!(state_buf, P_total_gpu, P_avg_cpu,
                              te_gpu, t_grid, dt, z_pre)

Perform one quench batch on GPU and copy the time-averaged probability vector
back to `P_avg_cpu` (Float64 host-side). Pure helper — no oracle accounting,
no MH accept/reject.

Steps (mirror CPU `run_quench_bh_chain!` Stage B inner loop):
1. Reset `state_buf` to |z_pre⟩ (GPU basis-state spike via @allowscalar).
2. Reset `P_total_gpu` to zero (GPU broadcast).
3. For each τ in `t_grid`: evolve incrementally `(τ - prev_t)/dt` Trotter
   steps, then accumulate `|amplitude|²` element-wise onto `P_total_gpu`.
4. Copy GPU accumulator back to CPU and divide by `length(t_grid)` to get
   the time-averaged probability vector consumed by classical sampling.
"""
function _quench_evolve_p_avg_gpu!(
    state_buf::CuVector{Complex{T}},
    P_total_gpu::CuVector{T},
    P_avg_cpu::Vector{Float64},
    te_gpu,
    t_grid::Vector{Float64},
    dt::Float64,
    z_pre::Int,
) where T<:AbstractFloat
    N = length(state_buf)
    # |z_pre⟩ basis-state spike
    CUDA.fill!(state_buf, zero(Complex{T}))
    CUDA.@allowscalar state_buf[z_pre + 1] = one(Complex{T})
    # |amp|² accumulator
    CUDA.fill!(P_total_gpu, zero(T))
    prev_t = 0.0
    for τ in t_grid
        incr_steps = max(1, round(Int, (τ - prev_t) / dt))
        qADV.evolve!(state_buf, te_gpu; trotter_steps = incr_steps)
        # P_total_gpu .+= |state_buf|² (broadcast → fused kernel)
        P_total_gpu .+= abs2.(state_buf)
        prev_t = τ
    end
    # Copy GPU accumulator → CPU, scale by 1/|t_grid|
    inv_grid_len = 1.0 / length(t_grid)
    P_total_cpu = Vector(P_total_gpu)
    @inbounds for k in 1:N
        P_avg_cpu[k] = Float64(P_total_cpu[k]) * inv_grid_len
    end
    return nothing
end


"""
    run_quench_bh_chain_gpu(sampler::QuenchBHSampler, initial_state, T_budget;
                            solution_set=nothing, threshold=0.0,
                            io=nothing, seed_for_csv=0,
                            cum_oracle_out=nothing, is_solution_out=nothing,
                            precision=Float32) -> SamplerResult

GPU-accelerated Quench-BH. Mirrors `run_quench_bh_chain!` (CPU) with these
per-batch GPU offloads:
- `GPUExactTrotterEvolution(n, Ez_gpu; gamma=γ_local, dt)` per γ-escalation
- `evolve!` Trotter steps on `CuVector{Complex{T}}` state buffer
- `abs2.` accumulation onto `CuVector{T}` P_total

Stage A hill-climb stays on CPU (n bit-flips, dominated by Ez Vector lookup,
not Trotter cost). Multinomial K-sampling on `P_avg` stays on CPU.

Oracle accounting (per DESIGN §6.5, written via `cum_oracle_out` /
`is_solution_out`) is bit-identical to the CPU path: same QAE bootstrap
charge, same `per_sample_oracle` Grover billing, same hill-climb classical
counter.
"""
function qADV.run_quench_bh_chain_gpu(
    sampler::QuenchBHSampler,
    initial_state::Integer,
    T_budget::Integer;
    solution_set::Union{Set{Int}, Nothing} = nothing,
    threshold::Float64 = 0.0,
    io::Union{IO, Nothing} = nothing,
    seed_for_csv::Int = 0,
    cum_oracle_out::Union{Vector{Int}, Nothing} = nothing,
    is_solution_out::Union{Vector{Bool}, Nothing} = nothing,
    precision::Type{T} = Float32,
    # Resume kwargs (lock 2026-04-30, parity with CPU run_quench_bh_chain!).
    # Defaults give legacy fresh-chain behaviour. See CPU runner for spec.
    start_cum_counting::Int = -1,
    start_cum_grover::Int = 0,
    start_cum_classical::Int = 0,
    start_step_idx::Int = 0,
    start_first_hit_index::Union{Int, Nothing} = nothing,
)::SamplerResult where T<:AbstractFloat

    n  = sampler.n_qubits
    Ez = sampler.Ez
    rng = sampler.rng
    dt  = sampler.dt
    t_grid = sampler.t_grid
    K   = sampler.n_quench_samples
    β   = sampler.beta
    γ_init = sampler.gamma_init
    γ_step = sampler.gamma_step
    γ_max  = sampler.gamma_max
    per_sample_oracle = sampler.per_sample_oracle
    N = 1 << n

    T_budget_int = Int(T_budget)
    samples = Int[]
    proposals = ProposalInfo[]
    first_hit_index = start_first_hit_index

    # Resume protocol (parity with CPU runner): start_cum_counting < 0 sentinel
    # = fresh chain, charge n_qae bootstrap. Else (resume), bootstrap is already
    # accumulated in start_cum_counting from the previous run.
    cum_counting  = start_cum_counting < 0 ? sampler.n_qae : start_cum_counting
    cum_grover    = start_cum_grover
    cum_classical = start_cum_classical
    total() = cum_counting + cum_grover + cum_classical

    empty!(sampler.gamma_history)

    if total() ≥ T_budget_int
        return SamplerResult(samples, 0.0, proposals, first_hit_index)
    end

    current_z = Int(initial_state)
    current_E = Ez[current_z + 1]

    n_climb_explores = 0
    n_climb_accepts  = 0
    step_idx = start_step_idx

    # GPU buffers (reused across all quench batches in this chain)
    GPUTrotter = GPUExactTrotterEvolution
    Ez_gpu       = CuArray(T.(Ez))
    state_buf    = CUDA.zeros(Complex{T}, N)
    P_total_gpu  = CUDA.zeros(T, N)
    P_avg        = Vector{Float64}(undef, N)   # CPU-side, fed to multinomial sampler

    function record_step!(z::Int, E_z::Float64, is_sol::Bool)
        step_idx += 1
        push!(samples, z)
        if is_sol && first_hit_index === nothing
            first_hit_index = step_idx
        end
        cum_total_now = cum_counting + cum_grover + cum_classical
        if io !== nothing
            println(io, seed_for_csv, ",", step_idx, ",", z, ",", E_z, ",",
                    is_sol, ",", cum_counting, ",", cum_grover, ",",
                    cum_classical, ",", cum_total_now)
            flush(io)
        end
        cum_oracle_out !== nothing && push!(cum_oracle_out, cum_total_now)
        is_solution_out !== nothing && push!(is_solution_out, is_sol)
        return nothing
    end

    while total() < T_budget_int
        # Stage A — classical hill-climb (CPU; same as CPU path)
        if current_E ≥ threshold
            local exhausted_in_climb = false
            while total() < T_budget_int
                best_z = current_z
                best_E = current_E
                ring_done = true
                for bit_i in 0:(n - 1)
                    if total() ≥ T_budget_int
                        ring_done = false
                        exhausted_in_climb = true
                        break
                    end
                    nb_z = current_z ⊻ (1 << bit_i)
                    nb_E = Ez[nb_z + 1]
                    cum_classical += 1
                    n_climb_explores += 1
                    push!(proposals, ProposalInfo(current_z, nb_z, current_E, nb_E))
                    is_sol = nb_E < threshold
                    record_step!(nb_z, nb_E, is_sol)
                    if solution_set !== nothing &&
                       first_hit_index === nothing && nb_z in solution_set
                        first_hit_index = step_idx
                    end
                    if nb_E < best_E
                        best_E = nb_E
                        best_z = nb_z
                    end
                end
                if !ring_done
                    break
                end
                if best_E < current_E
                    current_z = best_z
                    current_E = best_E
                    n_climb_accepts += 1
                    if current_E < threshold
                        break
                    end
                else
                    break
                end
            end
            if exhausted_in_climb
                break
            end
        end

        if total() ≥ T_budget_int
            break
        end

        # Stage B — GPU quench batch + γ escalation
        γ_local = γ_init
        z_pre   = current_z
        E_pre   = current_E
        accepted = false

        while !accepted && total() < T_budget_int
            push!(sampler.gamma_history, γ_local)
            te_gpu = GPUTrotter(n, Ez_gpu;
                gamma = γ_local, dt = dt)
            _quench_evolve_p_avg_gpu!(state_buf, P_total_gpu, P_avg,
                                      te_gpu, t_grid, dt, z_pre)

            z_samples = qADV._sample_from_probabilities(P_avg, K; rng = rng)

            for i in 1:K
                if total() ≥ T_budget_int
                    break
                end
                z_i = z_samples[i]
                E_i = Ez[z_i + 1]
                ΔE  = E_i - E_pre
                cum_grover += per_sample_oracle           # hack billing, same as CPU
                push!(proposals, ProposalInfo(z_pre, z_i, E_pre, E_i))
                is_sol = E_i < threshold
                record_step!(z_i, E_i, is_sol)
                if solution_set !== nothing &&
                   first_hit_index === nothing && z_i in solution_set
                    first_hit_index = step_idx
                end
                if ΔE ≤ 0.0 || rand(rng) < exp(-β * ΔE)
                    current_z = z_i
                    current_E = E_i
                    accepted = true
                    break
                end
            end

            if !accepted
                new_γ = γ_local + γ_step
                γ_local = new_γ > γ_max ? γ_max : new_γ
            end
        end
    end

    accept_rate = n_climb_explores > 0 ?
        (n_climb_accepts / n_climb_explores) : 0.0

    # Reclaim GPU memory promptly
    CUDA.unsafe_free!(state_buf)
    CUDA.unsafe_free!(P_total_gpu)
    CUDA.unsafe_free!(Ez_gpu)

    return SamplerResult(samples, accept_rate, proposals, first_hit_index)
end


"""
    run_quench_t_bh_chain_gpu(sampler::QuenchTBHSampler, initial_state, T_budget;
                              solution_set=nothing, threshold=0.0,
                              io=nothing, seed_for_csv=0,
                              cum_oracle_out=nothing, is_solution_out=nothing,
                              precision=Float32) -> SamplerResult

GPU-accelerated Quench-T-BH (direct-field threshold mode). Mirrors
`run_quench_t_bh_chain!` (CPU). Trotter Hamiltonian uses Ez_thr ∈ {-1, 0}
with `gamma = B_perp = c/√n`, `alpha = 1/(1 - B_perp)` per paper2 §sec:engine.

Stage A hill-climb runs on CPU against the continuous `Ez` (not `Ez_thr`).
"""
function qADV.run_quench_t_bh_chain_gpu(
    sampler::QuenchTBHSampler,
    initial_state::Integer,
    T_budget::Integer;
    solution_set::Union{Set{Int}, Nothing} = nothing,
    threshold::Float64 = 0.0,
    io::Union{IO, Nothing} = nothing,
    seed_for_csv::Int = 0,
    cum_oracle_out::Union{Vector{Int}, Nothing} = nothing,
    is_solution_out::Union{Vector{Bool}, Nothing} = nothing,
    precision::Type{T} = Float32,
    # Resume kwargs (lock 2026-04-30, parity with CPU run_quench_t_bh_chain!).
    start_cum_counting::Int = -1,
    start_cum_grover::Int = 0,
    start_cum_classical::Int = 0,
    start_step_idx::Int = 0,
    start_first_hit_index::Union{Int, Nothing} = nothing,
)::SamplerResult where T<:AbstractFloat

    n  = sampler.n_qubits
    Ez = sampler.Ez
    Ez_thr = sampler.Ez_thr
    rng = sampler.rng
    dt  = sampler.dt
    t_grid = sampler.t_grid
    K   = sampler.n_quench_samples
    β   = sampler.beta
    c_init = sampler.c_init
    c_step = sampler.c_step
    c_max  = sampler.c_max
    per_sample_oracle = sampler.per_sample_oracle
    sqrt_n = sqrt(Float64(n))
    N = 1 << n

    T_budget_int = Int(T_budget)
    samples = Int[]
    proposals = ProposalInfo[]
    first_hit_index = start_first_hit_index

    # Quench-T-BH has no QAE bootstrap; cum_counting always 0.
    cum_counting  = 0
    cum_grover    = start_cum_grover
    cum_classical = start_cum_classical
    total() = cum_counting + cum_grover + cum_classical

    empty!(sampler.c_history)

    if total() ≥ T_budget_int
        return SamplerResult(samples, 0.0, proposals, first_hit_index)
    end

    current_z = Int(initial_state)
    current_E = Ez[current_z + 1]

    n_climb_explores = 0
    n_climb_accepts  = 0
    step_idx = start_step_idx

    # GPU buffers (Ez_thr drives Trotter; Ez stays CPU for hill-climb)
    GPUTrotter = GPUExactTrotterEvolution
    Ez_thr_gpu   = CuArray(T.(Ez_thr))
    state_buf    = CUDA.zeros(Complex{T}, N)
    P_total_gpu  = CUDA.zeros(T, N)
    P_avg        = Vector{Float64}(undef, N)

    function record_step!(z::Int, E_z::Float64, is_sol::Bool)
        step_idx += 1
        push!(samples, z)
        if is_sol && first_hit_index === nothing
            first_hit_index = step_idx
        end
        cum_total_now = cum_counting + cum_grover + cum_classical
        if io !== nothing
            println(io, seed_for_csv, ",", step_idx, ",", z, ",", E_z, ",",
                    is_sol, ",", cum_counting, ",", cum_grover, ",",
                    cum_classical, ",", cum_total_now)
            flush(io)
        end
        cum_oracle_out !== nothing && push!(cum_oracle_out, cum_total_now)
        is_solution_out !== nothing && push!(is_solution_out, is_sol)
        return nothing
    end

    while total() < T_budget_int
        # Stage A — classical hill-climb (CPU)
        if current_E ≥ threshold
            local exhausted_in_climb = false
            while total() < T_budget_int
                best_z = current_z
                best_E = current_E
                ring_done = true
                for bit_i in 0:(n - 1)
                    if total() ≥ T_budget_int
                        ring_done = false
                        exhausted_in_climb = true
                        break
                    end
                    nb_z = current_z ⊻ (1 << bit_i)
                    nb_E = Ez[nb_z + 1]
                    cum_classical += 1
                    n_climb_explores += 1
                    push!(proposals, ProposalInfo(current_z, nb_z, current_E, nb_E))
                    is_sol = nb_E < threshold
                    record_step!(nb_z, nb_E, is_sol)
                    if solution_set !== nothing &&
                       first_hit_index === nothing && nb_z in solution_set
                        first_hit_index = step_idx
                    end
                    if nb_E < best_E
                        best_E = nb_E
                        best_z = nb_z
                    end
                end
                if !ring_done
                    break
                end
                if best_E < current_E
                    current_z = best_z
                    current_E = best_E
                    n_climb_accepts += 1
                    if current_E < threshold
                        break
                    end
                else
                    break
                end
            end
            if exhausted_in_climb
                break
            end
        end

        if total() ≥ T_budget_int
            break
        end

        # Stage B — GPU quench batch + c escalation
        c_local = c_init
        z_pre   = current_z
        E_pre   = current_E
        accepted = false

        while !accepted && total() < T_budget_int
            push!(sampler.c_history, c_local)
            B_perp = c_local / sqrt_n
            α_direct = 1.0 / (1.0 - B_perp)
            te_gpu = GPUTrotter(n, Ez_thr_gpu;
                gamma = B_perp, alpha = α_direct, dt = dt)
            _quench_evolve_p_avg_gpu!(state_buf, P_total_gpu, P_avg,
                                      te_gpu, t_grid, dt, z_pre)

            z_samples = qADV._sample_from_probabilities(P_avg, K; rng = rng)

            for i in 1:K
                if total() ≥ T_budget_int
                    break
                end
                z_i = z_samples[i]
                E_i = Ez[z_i + 1]              # continuous energy for MH
                ΔE  = E_i - E_pre
                cum_grover += per_sample_oracle           # hack billing
                push!(proposals, ProposalInfo(z_pre, z_i, E_pre, E_i))
                is_sol = E_i < threshold
                record_step!(z_i, E_i, is_sol)
                if solution_set !== nothing &&
                   first_hit_index === nothing && z_i in solution_set
                    first_hit_index = step_idx
                end
                if ΔE ≤ 0.0 || rand(rng) < exp(-β * ΔE)
                    current_z = z_i
                    current_E = E_i
                    accepted = true
                    break
                end
            end

            if !accepted
                new_c = c_local + c_step
                c_local = new_c > c_max ? c_max : new_c
            end
        end
    end

    accept_rate = n_climb_explores > 0 ?
        (n_climb_accepts / n_climb_explores) : 0.0

    CUDA.unsafe_free!(state_buf)
    CUDA.unsafe_free!(P_total_gpu)
    CUDA.unsafe_free!(Ez_thr_gpu)

    return SamplerResult(samples, accept_rate, proposals, first_hit_index)
end

end  # module qADVCUDAExt
