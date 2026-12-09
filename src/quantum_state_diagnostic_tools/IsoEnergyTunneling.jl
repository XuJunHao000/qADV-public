# IsoEnergyTunneling.jl
# Iso-energy surface tunneling analysis for quantum evolution.
#
# Measures how well quantum evolution spreads probability across
# iso-energy surfaces while escaping the initial state.
#
# Core metrics for initial state z0 with energy E0 = Ez[z0]:
#   P_iso    = Probability on iso-energy surface S_eps = {z : |Ez[z] - E0| <= eps}
#   P_escape = Probability on iso-energy surface excluding z0
#   N_eff    = Effective number of states (inverse participation ratio)
#   Score    = P_escape * log(N_eff) / |S_eps|   (normalized tunneling quality)
#
# Batch averaging: for K initial states, output mean metrics across all.
#
# API:
#   iso_set = build_iso_energy_set(Ez, E0, epsilon)
#   metrics = iso_energy_metrics(state, iso_set, z0)
#   filepath = iso_energy_phase_diagram(Ez, z0_list; gamma_range, t_range, ...)
#   z0_list = random_initial_states(Ez, K)

using Printf
using Random: Random, default_rng

#==============================================================================#
# Iso-Energy Set Construction
#==============================================================================#

"""
    build_iso_energy_set(Ez::AbstractVector{<:Real}, E0::Real, epsilon::Real) -> Vector{Int}

Return all state indices (0-indexed) within energy tolerance of E0.

# Arguments
- `Ez`: Energy vector (1-indexed Julia array)
- `E0`: Reference energy
- `epsilon`: Energy tolerance

# Returns
- Vector of 0-indexed state indices z where |Ez[z+1] - E0| <= epsilon
"""
function build_iso_energy_set(Ez::AbstractVector{<:Real}, E0::Real, epsilon::Real)::Vector{Int}
    iso_set = Int[]
    for z in 0:(length(Ez)-1)
        if abs(Ez[z+1] - E0) <= epsilon
            push!(iso_set, z)
        end
    end
    return iso_set
end

#==============================================================================#
# Single-State Metrics Computation
#==============================================================================#

"""
    iso_energy_metrics(state::AbstractVector{<:Complex}, iso_set::Vector{Int}, z0::Int) -> NamedTuple

Compute tunneling metrics for a quantum state on an iso-energy surface.

# Arguments
- `state`: Quantum state vector (1-indexed), supports CuArray
- `iso_set`: 0-indexed state indices in the iso-energy surface (must contain z0)
- `z0`: 0-indexed initial state

# Returns
NamedTuple with fields:
- `P_iso`: Total probability on iso-energy surface
- `P_escape`: Probability on surface excluding initial state
- `N_eff`: Effective number of occupied states (inverse participation ratio)
- `S_size`: Size of iso-energy surface
- `Score`: Normalized tunneling quality = P_escape * log(N_eff) / S_size

# Edge Cases
- S_size = 0: returns all zeros
- P_iso ≈ 0: N_eff = 0, Score = 0
"""
function iso_energy_metrics(
    state::AbstractVector{<:Complex},
    iso_set::Vector{Int},
    z0::Int
)
    S_size = length(iso_set)
    if S_size == 0
        return (P_iso=0.0, P_escape=0.0, N_eff=0.0, S_size=0.0, Score=0.0)
    end

    # P_iso = sum_{z in S_eps} |psi_z|^2
    # Also track P_z0 during iteration to verify z0 membership
    P_iso = 0.0
    P_z0 = 0.0
    sum_p_squared = 0.0  # for inverse participation ratio
    z0_found = false

    for z in iso_set
        p_z = abs2(state[z + 1])  # Julia 1-indexed
        P_iso += p_z
        sum_p_squared += p_z * p_z
        if z == z0
            P_z0 = p_z
            z0_found = true
        end
    end

    z0_found || error("z0=$z0 not in iso_set")

    # P_escape = P_iso - P_z0
    P_escape = P_iso - P_z0

    # N_eff = P_iso^2 / sum(p_z^2) = inverse participation ratio on iso-surface
    if P_iso < 1e-15
        N_eff = 0.0
        Score = 0.0
    else
        N_eff = P_iso * P_iso / sum_p_squared
        # Score = P_escape * log(N_eff) / S_size
        # N_eff >= 1 mathematically (equality when all prob on one state)
        Score = P_escape * log(N_eff) / S_size
    end

    return (P_iso=P_iso, P_escape=P_escape, N_eff=N_eff, S_size=Float64(S_size), Score=Score)
end

#==============================================================================#
# Automatic Epsilon Selection
#==============================================================================#

"""
    auto_epsilon(Ez::AbstractVector{<:Real}) -> Float64

Compute default energy tolerance as 5% of energy range.
"""
function auto_epsilon(Ez::AbstractVector{<:Real})::Float64
    return 0.05 * (maximum(Ez) - minimum(Ez))
end

#==============================================================================#
# Random Initial State Selection
#==============================================================================#

"""
    random_initial_states(Ez::AbstractVector, K::Int; rng=default_rng()) -> Vector{Int}

Randomly select K initial states (0-indexed).

# Arguments
- `Ez`: Energy vector (determines state space size)
- `K`: Number of initial states to select
- `rng`: Random number generator

# Returns
- Vector of K random 0-indexed state indices
"""
function random_initial_states(Ez::AbstractVector, K::Int; rng=Random.default_rng())::Vector{Int}
    N = length(Ez)
    return rand(rng, 0:(N-1), K)
end

#==============================================================================#
# Phase Diagram Generation (Main Entry Point)
#==============================================================================#

"""
    iso_energy_phase_diagram(Ez, z0_list; kwargs...) -> String

Generate (gamma, t) phase diagram of iso-energy tunneling metrics.

Sweeps over gamma and t values, computing batch-averaged metrics for
multiple initial states. Results are written incrementally to CSV.

# Arguments
- `Ez::Vector{Float64}`: Energy vector defining the problem
- `z0_list::Vector{Int}`: Initial states (0-indexed) to average over

# Keyword Arguments
- `epsilon::Union{Float64, Symbol}`: Energy tolerance, :auto for 5% of range (default: :auto)
- `gamma_range`: Range of gamma values (default: 0.0:0.05:1.0)
- `t_range`: Range of evolution times (default: 0.5:0.5:30.0)
- `dt::Float64`: Trotter time step (default: 0.05)
- `num_threads::Int`: OpenMP threads for Trotter (default: 1)
- `output_dir::String`: Output directory (default: ".")
- `filename_prefix::String`: CSV filename prefix (default: "iso_tunnel")

# Returns
- Path to generated CSV file

# CSV Output Format
```
gamma,t,P_iso_avg,P_escape_avg,N_eff_avg,S_size_avg,Score_avg,n_initials
0.00,0.5,0.95,0.02,1.5,4.00,0.001,100
...
```

# Notes
- Data is appended incrementally (safe for interruption)
- Memory is explicitly released after each gamma sweep
- No try-catch: errors propagate immediately
"""
function iso_energy_phase_diagram(
    Ez::Vector{Float64},
    z0_list::Vector{Int};
    epsilon::Union{Float64, Symbol} = :auto,
    gamma_range = 0.0:0.05:1.0,
    t_range = 0.5:0.5:30.0,
    dt::Float64 = 0.05,
    num_threads::Int = 1,
    output_dir::String = ".",
    filename_prefix::String = "iso_tunnel",
    mode::Symbol = :gamma
)::String
    n_qubits = Int(log2(length(Ez)))
    K = length(z0_list)
    N = length(Ez)

    # Validate inputs
    2^n_qubits == N || error("Ez length must be power of 2, got $N")
    K > 0 || error("z0_list must not be empty")
    all(0 <= z < N for z in z0_list) || error("z0_list contains out-of-range indices")
    dt > 0 || error("dt must be positive, got $dt")
    t_min = first(t_range)
    dt <= t_min || error("dt=$dt exceeds first t_range value $t_min; would overshoot target time")
    issorted(t_range) || error("t_range must be monotonically increasing")

    # Epsilon: auto or explicit
    energy_tol = (epsilon === :auto) ? auto_epsilon(Ez) : epsilon

    # Precompute iso-energy sets for each initial state
    iso_sets = [build_iso_energy_set(Ez, Ez[z0+1], energy_tol) for z0 in z0_list]

    # Generate filename with parameters
    g1, g2 = first(gamma_range), last(gamma_range)
    t1, t2 = first(t_range), last(t_range)
    filename = @sprintf("%s_n%d_K%d_eps%.4f_gamma%.2f-%.2f_t%.1f-%.1f.csv",
                        filename_prefix, n_qubits, K, energy_tol, g1, g2, t1, t2)
    filepath = joinpath(output_dir, filename)

    # Write CSV header
    open(filepath, "w") do f
        println(f, "gamma,t,P_iso_avg,P_escape_avg,N_eff_avg,S_size_avg,Score_avg,n_initials")
    end

    # Main sweep over field parameter
    mode in (:gamma, :B_perp, :c) || error("mode must be :gamma, :B_perp, or :c, got :$mode")
    for gamma in gamma_range
        # Create Trotter evolution operator based on mode
        te = if mode == :gamma
            ExactTrotterEvolution(n_qubits, Ez; gamma=gamma, dt=dt, num_threads=num_threads)
        elseif mode == :B_perp
            ExactTrotterEvolution(n_qubits, Ez; B_perp=gamma, dt=dt, num_threads=num_threads)
        else  # :c
            ExactTrotterEvolution(n_qubits, Ez; c=gamma, dt=dt, num_threads=num_threads)
        end

        # Initialize K states as delta functions at z0
        states = [zeros(ComplexF64, N) for _ in 1:K]
        for (k, z0) in enumerate(z0_list)
            states[k][z0 + 1] = 1.0 + 0.0im
        end

        # Open file once per gamma, flush after each t point
        open(filepath, "a") do f
            t_current = 0.0
            for t_target in t_range
                # Incremental evolution to t_target
                delta_t = t_target - t_current
                if delta_t > 1e-9
                    steps = max(1, ceil(Int, delta_t / dt))
                    for k in 1:K
                        evolve!(states[k], te; steps=steps)
                    end
                    t_current += steps * dt
                end

                # Compute metrics and average
                sum_P_iso = 0.0
                sum_P_escape = 0.0
                sum_N_eff = 0.0
                sum_S_size = 0.0
                sum_Score = 0.0

                for (k, z0) in enumerate(z0_list)
                    m = iso_energy_metrics(states[k], iso_sets[k], z0)
                    sum_P_iso += m.P_iso
                    sum_P_escape += m.P_escape
                    sum_N_eff += m.N_eff
                    sum_S_size += m.S_size
                    sum_Score += m.Score
                end

                # Write and flush (t_current is actual evolution time)
                @printf(f, "%.4f,%.6f,%.6f,%.6f,%.4f,%.2f,%.6f,%d\n",
                    gamma, t_current,
                    sum_P_iso/K, sum_P_escape/K, sum_N_eff/K, sum_S_size/K, sum_Score/K, K)
                flush(f)
            end
        end

        # Explicit memory release after each gamma
        states = nothing
        GC.gc()
    end

    println("Output: $filepath")
    return filepath
end
