# test_fp32_vs_fp64_precision_analysis.jl
#
# FP32 vs FP64 precision analysis for GPU ExactTrotter evolution.
# Core question: Is FP32 sufficient for region probability measurements,
# or is FP64 required?
#
# User's real use case (DoubleWellScaling/double_hyper_pyramid):
# - Output: Region probability p1, p2 (not full state vector)
# - Evolution time: t = 0.5 to 30.0 (target up to t=50)
# - dt: 0.05 (Trotter step size)
# - gamma: 0.0 to 1.0
# - Current scale: d=1-5 dim, b=4 bits/dim -> n=4-20 qubits
# - Target scale: n=30-32 qubits
#
# Run on Colab GPU:
#   julia -e 'using CUDA; using qADV; include("test/quantum/test_fp32_vs_fp64_precision_analysis.jl"); main()'

using CUDA
using LinearAlgebra
using Printf
using JSON
using Random
using Statistics

using qADV

# Get GPU extension
const CUDAExt = Base.get_extension(qADV, :qADVCUDAExt)
const GPUExactTrotterEvolution = CUDAExt.GPUExactTrotterEvolution

#==============================================================================#
# Result Types
#==============================================================================#

struct ExperimentResult
    experiment::String
    n_qubits::Int
    precision::String
    t_total::Float64
    trotter_steps::Int
    gamma::Float64
    unitarity_error::Float64
    tvd_vs_reference::Union{Float64, Nothing}
    region_prob_error::Union{Float64, Nothing}
    runtime_seconds::Float64
end

function result_to_dict(r::ExperimentResult)
    Dict(
        "experiment" => r.experiment,
        "n_qubits" => r.n_qubits,
        "precision" => r.precision,
        "t_total" => r.t_total,
        "trotter_steps" => r.trotter_steps,
        "gamma" => r.gamma,
        "unitarity_error" => r.unitarity_error,
        "tvd_vs_reference" => r.tvd_vs_reference,
        "region_prob_error" => r.region_prob_error,
        "runtime_seconds" => r.runtime_seconds
    )
end

#==============================================================================#
# Utility Functions
#==============================================================================#

"""
Total Variation Distance between two probability distributions.
"""
function tvd(p1::AbstractVector, p2::AbstractVector)
    sum(abs.(p1 .- p2)) / 2
end

"""
Unitarity error: |sum(|psi|^2) - 1|
"""
function unitarity_error(state::AbstractVector)
    abs(sum(abs2, state) - 1.0)
end

"""
Generate random energy vector Ez for testing.
Uses double-well-like structure for realism.
"""
function generate_test_Ez(n_qubits::Int; seed::Int=42)
    Random.seed!(seed)
    N = 1 << n_qubits
    Ez = randn(Float64, N)
    # Add structure similar to physical problems
    for i in 0:N-1
        hw = count_ones(i)
        Ez[i+1] += 0.5 * (hw - n_qubits/2)^2  # Quadratic in Hamming weight
    end
    return Ez
end

"""
Compute region probability (sum of probabilities for states in a region).
Region defined as states with Ez in [Ez_min, Ez_max].
"""
function region_probability(probs::AbstractVector, Ez::AbstractVector, Ez_min::Real, Ez_max::Real)
    mask = (Ez .>= Ez_min) .& (Ez .<= Ez_max)
    sum(probs[mask])
end

"""
Build full Hamiltonian matrix for exact reference (small n only).
H = (1-gamma) * alpha * H_prob + gamma * H_mix
"""
function build_full_hamiltonian(n_qubits::Int, Ez::AbstractVector, gamma::Float64)
    N = 1 << n_qubits

    # Compute alpha
    norm_prob = sqrt(sum(abs2, Ez))
    norm_mix = sqrt(n_qubits * N)
    alpha = norm_prob > 1e-9 ? norm_mix / norm_prob : 1.0

    # H_prob = diag(Ez) * alpha * (1-gamma)
    H_prob = Diagonal((1 - gamma) * alpha * Ez)

    # H_mix eigenvalues in X-basis: n - 2*hamming_weight(x)
    D_mix = zeros(Float64, N)
    for i in 0:N-1
        D_mix[i+1] = gamma * (n_qubits - 2 * count_ones(i))
    end

    # Walsh-Hadamard matrix (normalized)
    H_wh = zeros(Float64, N, N)
    norm = 1.0 / sqrt(N)
    for i in 0:N-1
        for j in 0:N-1
            H_wh[i+1, j+1] = norm * (count_ones(i & j) % 2 == 0 ? 1.0 : -1.0)
        end
    end

    # H_mix in Z-basis: H_wh * Diagonal(D_mix) * H_wh
    H_mix = H_wh * Diagonal(D_mix) * H_wh

    return Matrix(H_prob) + H_mix
end

"""
Exact evolution using matrix exponential (reference, small n only).
"""
function evolve_exact(n_qubits::Int, Ez::AbstractVector, initial_state::Int,
                      gamma::Float64, t_total::Float64)
    H = build_full_hamiltonian(n_qubits, Ez, gamma)
    U = exp(-im * H * t_total)
    state = zeros(ComplexF64, 1 << n_qubits)
    state[initial_state + 1] = 1.0
    return U * state
end

#==============================================================================#
# Experiment 1: Ground Truth Comparison (n <= 12)
#==============================================================================#

"""
Experiment 1: Compare GPU FP32/FP64 against CPU matrix exponential.
Memory-efficient: state vector -> CPU, release GPU, then next precision.
"""
function experiment_1_ground_truth(; n_list=[8, 10, 12], t_list=[10.0, 20.0, 30.0],
                                    gamma=0.5, dt=0.05)
    println("\n" * "="^60)
    println("Experiment 1: Ground Truth Comparison (n <= 12)")
    println("="^60)

    results = ExperimentResult[]

    for n in n_list
        Ez = generate_test_Ez(n)

        for t_total in t_list
            trotter_steps = round(Int, t_total / dt)

            # Exact reference (CPU FP64 matrix exponential)
            println("\nn=$n, t=$t_total: Computing exact reference...")
            t_exact = @elapsed begin
                state_exact = evolve_exact(n, Ez, 0, gamma, t_total)
            end
            probs_exact = abs2.(state_exact)

            # GPU FP32 -> CPU -> release GPU
            println("  FP32...")
            te32 = GPUExactTrotterEvolution(n, Ez; gamma=gamma, dt=dt, precision=Float32)
            local state32
            t_fp32 = CUDA.@elapsed begin
                state32 = qADV.evolve(te32, 0; trotter_steps=trotter_steps)
            end
            state32_cpu = Array(state32)
            state32 = nothing; te32 = nothing; GC.gc(); CUDA.reclaim()
            probs32 = abs2.(state32_cpu)
            ue32 = unitarity_error(state32_cpu)
            tvd32 = tvd(probs32, probs_exact)

            push!(results, ExperimentResult(
                "ground_truth", n, "FP32", t_total, trotter_steps, gamma,
                ue32, tvd32, nothing, t_fp32
            ))

            # GPU FP64 -> CPU -> release GPU
            println("  FP64...")
            te64 = GPUExactTrotterEvolution(n, Ez; gamma=gamma, dt=dt, precision=Float64)
            local state64
            t_fp64 = CUDA.@elapsed begin
                state64 = qADV.evolve(te64, 0; trotter_steps=trotter_steps)
            end
            state64_cpu = Array(state64)
            state64 = nothing; te64 = nothing; GC.gc(); CUDA.reclaim()
            probs64 = abs2.(state64_cpu)
            ue64 = unitarity_error(state64_cpu)
            tvd64 = tvd(probs64, probs_exact)

            push!(results, ExperimentResult(
                "ground_truth", n, "FP64", t_total, trotter_steps, gamma,
                ue64, tvd64, nothing, t_fp64
            ))

            @printf("  n=%2d, t=%5.1f: FP32 TVD=%.2e (UE=%.2e), FP64 TVD=%.2e (UE=%.2e)\n",
                    n, t_total, tvd32, ue32, tvd64, ue64)
            @printf("                 exact=%.2fs, FP32=%.3fs, FP64=%.3fs\n",
                    t_exact, t_fp32, t_fp64)
        end
    end

    return results
end

#==============================================================================#
# Experiment 2: Unitarity Error Scaling
#==============================================================================#

"""
Experiment 2: Measure unitarity error across system sizes.
Uses incremental evolution: t=10 -> t=20 -> t=30 to save time.
Results are saved incrementally to avoid data loss on crash.
"""
function experiment_2_unitarity_scaling(; n_list_fp32=[16, 18, 20, 22, 24, 26, 28],
                                         n_list_fp64=[16, 18, 20, 22, 24, 26],
                                         t_list=[10.0, 20.0, 30.0],
                                         gamma=0.5, dt=0.05,
                                         output_file="unitarity_scaling_results.json")
    println("\n" * "="^60)
    println("Experiment 2: Unitarity Error Scaling (incremental evolution)")
    println("="^60)

    results = ExperimentResult[]
    sorted_t_list = sort(t_list)
    output_path = joinpath(@__DIR__, "..", "docs", output_file)

    # Helper to save results incrementally
    function save_results()
        json_results = [result_to_dict(r) for r in results]
        open(output_path, "w") do f
            JSON.print(f, json_results, 2)
        end
        println("  [Results saved to $output_path]")
    end

    # FP32 tests
    println("\nFP32 tests:")
    for n in n_list_fp32
        Ez = generate_test_Ez(n)
        te = GPUExactTrotterEvolution(n, Ez; gamma=gamma, dt=dt, precision=Float32)

        # Initialize state at t=0
        state = qADV.evolve(te, 0; trotter_steps=0)
        t_prev = 0.0
        t_cumulative = 0.0

        for t_total in sorted_t_list
            delta_steps = round(Int, (t_total - t_prev) / dt)

            t_run = CUDA.@elapsed begin
                qADV.evolve!(state, te; trotter_steps=delta_steps)
            end
            t_cumulative += t_run
            ue = unitarity_error(Array(state))

            total_steps = round(Int, t_total / dt)
            push!(results, ExperimentResult(
                "unitarity_scaling", n, "FP32", t_total, total_steps, gamma,
                ue, nothing, nothing, t_cumulative
            ))

            @printf("  FP32 n=%2d, t=%5.1f: UE=%.2e, time=%.3fs (delta=%.3fs)\n",
                    n, t_total, ue, t_cumulative, t_run)
            t_prev = t_total
        end

        # Save after each n and release GPU memory
        save_results()
        state = nothing
        te = nothing
        GC.gc()
        CUDA.reclaim()
    end

    println("\n  [FP32 complete, GPU memory released]")

    # FP64 tests
    println("\nFP64 tests:")
    for n in n_list_fp64
        Ez = generate_test_Ez(n)
        te = GPUExactTrotterEvolution(n, Ez; gamma=gamma, dt=dt, precision=Float64)

        # Initialize state at t=0
        state = qADV.evolve(te, 0; trotter_steps=0)
        t_prev = 0.0
        t_cumulative = 0.0

        for t_total in sorted_t_list
            delta_steps = round(Int, (t_total - t_prev) / dt)

            t_run = CUDA.@elapsed begin
                qADV.evolve!(state, te; trotter_steps=delta_steps)
            end
            t_cumulative += t_run
            ue = unitarity_error(Array(state))

            total_steps = round(Int, t_total / dt)
            push!(results, ExperimentResult(
                "unitarity_scaling", n, "FP64", t_total, total_steps, gamma,
                ue, nothing, nothing, t_cumulative
            ))

            @printf("  FP64 n=%2d, t=%5.1f: UE=%.2e, time=%.3fs (delta=%.3fs)\n",
                    n, t_total, ue, t_cumulative, t_run)
            t_prev = t_total
        end

        # Save after each n and release GPU memory
        save_results()
        state = nothing
        te = nothing
        GC.gc()
        CUDA.reclaim()
    end

    return results
end

#==============================================================================#
# Experiment 3: Trotter U-Curve
#==============================================================================#

"""
Experiment 3: Trotter error U-curve analysis.
Memory-efficient: state vector -> CPU, release GPU, then next precision.
"""
function experiment_3_trotter_ucurve(; n=20, t_total=20.0, gamma=0.5,
                                      steps_list=[20, 50, 100, 200, 500, 1000, 2000, 5000, 10000],
                                      ref_steps=20000)
    println("\n" * "="^60)
    println("Experiment 3: Trotter U-Curve (n=$n, t=$t_total)")
    println("="^60)

    results = ExperimentResult[]
    Ez = generate_test_Ez(n)

    # Reference: FP64 with many steps -> CPU, then release GPU
    println("Computing reference (FP64, $ref_steps steps)...")
    dt_ref = t_total / ref_steps
    te_ref = GPUExactTrotterEvolution(n, Ez; gamma=gamma, dt=dt_ref, precision=Float64)
    state_ref = qADV.evolve(te_ref, 0; trotter_steps=ref_steps)
    CUDA.synchronize()
    state_ref_cpu = Array(state_ref)
    state_ref = nothing; te_ref = nothing; GC.gc(); CUDA.reclaim()
    probs_ref = abs2.(state_ref_cpu)

    println("\nTrotter steps vs error:")
    println("  steps     FP32_TVD    FP32_UE     FP64_TVD    FP64_UE")

    for steps in steps_list
        dt = t_total / steps

        # FP32 -> CPU -> release GPU
        te32 = GPUExactTrotterEvolution(n, Ez; gamma=gamma, dt=dt, precision=Float32)
        local state32
        t32 = CUDA.@elapsed begin
            state32 = qADV.evolve(te32, 0; trotter_steps=steps)
        end
        state32_cpu = Array(state32)
        state32 = nothing; te32 = nothing; GC.gc(); CUDA.reclaim()
        probs32 = abs2.(state32_cpu)
        ue32 = unitarity_error(state32_cpu)
        tvd32 = tvd(probs32, probs_ref)

        push!(results, ExperimentResult(
            "trotter_ucurve", n, "FP32", t_total, steps, gamma,
            ue32, tvd32, nothing, t32
        ))

        # FP64 -> CPU -> release GPU
        te64 = GPUExactTrotterEvolution(n, Ez; gamma=gamma, dt=dt, precision=Float64)
        local state64
        t64 = CUDA.@elapsed begin
            state64 = qADV.evolve(te64, 0; trotter_steps=steps)
        end
        state64_cpu = Array(state64)
        state64 = nothing; te64 = nothing; GC.gc(); CUDA.reclaim()
        probs64 = abs2.(state64_cpu)
        ue64 = unitarity_error(state64_cpu)
        tvd64 = tvd(probs64, probs_ref)

        push!(results, ExperimentResult(
            "trotter_ucurve", n, "FP64", t_total, steps, gamma,
            ue64, tvd64, nothing, t64
        ))

        @printf("  %5d    %.2e   %.2e    %.2e   %.2e\n", steps, tvd32, ue32, tvd64, ue64)
    end

    return results
end

#==============================================================================#
# Experiment 4: Long-Time Evolution
#==============================================================================#

"""
Experiment 4: Error accumulation at long evolution times.
Memory-efficient: state vector -> CPU, release GPU, then next precision.
"""
function experiment_4_long_time(; n=20, t_list=[10.0, 20.0, 30.0, 40.0, 50.0],
                                 gamma=0.5, dt=0.05)
    println("\n" * "="^60)
    println("Experiment 4: Long-Time Evolution (n=$n)")
    println("="^60)

    results = ExperimentResult[]
    Ez = generate_test_Ez(n)

    # Reference: FP64 with fine dt
    dt_ref = 0.01
    println("Reference: FP64 with dt=$dt_ref")

    println("\nTime vs error (user's dt=$dt):")
    println("  t       FP32_UE     FP64_UE     FP32_TVD    FP64_TVD")

    for t_total in t_list
        trotter_steps = round(Int, t_total / dt)
        ref_steps = round(Int, t_total / dt_ref)

        # Reference -> CPU -> release GPU
        te_ref = GPUExactTrotterEvolution(n, Ez; gamma=gamma, dt=dt_ref, precision=Float64)
        state_ref = qADV.evolve(te_ref, 0; trotter_steps=ref_steps)
        CUDA.synchronize()
        state_ref_cpu = Array(state_ref)
        state_ref = nothing; te_ref = nothing; GC.gc(); CUDA.reclaim()
        probs_ref = abs2.(state_ref_cpu)

        # FP32 -> CPU -> release GPU
        te32 = GPUExactTrotterEvolution(n, Ez; gamma=gamma, dt=dt, precision=Float32)
        local state32
        t32 = CUDA.@elapsed begin
            state32 = qADV.evolve(te32, 0; trotter_steps=trotter_steps)
        end
        state32_cpu = Array(state32)
        state32 = nothing; te32 = nothing; GC.gc(); CUDA.reclaim()
        probs32 = abs2.(state32_cpu)
        ue32 = unitarity_error(state32_cpu)
        tvd32 = tvd(probs32, probs_ref)

        push!(results, ExperimentResult(
            "long_time", n, "FP32", t_total, trotter_steps, gamma,
            ue32, tvd32, nothing, t32
        ))

        # FP64 -> CPU -> release GPU
        te64 = GPUExactTrotterEvolution(n, Ez; gamma=gamma, dt=dt, precision=Float64)
        local state64
        t64 = CUDA.@elapsed begin
            state64 = qADV.evolve(te64, 0; trotter_steps=trotter_steps)
        end
        state64_cpu = Array(state64)
        state64 = nothing; te64 = nothing; GC.gc(); CUDA.reclaim()
        probs64 = abs2.(state64_cpu)
        ue64 = unitarity_error(state64_cpu)
        tvd64 = tvd(probs64, probs_ref)

        push!(results, ExperimentResult(
            "long_time", n, "FP64", t_total, trotter_steps, gamma,
            ue64, tvd64, nothing, t64
        ))

        @printf("  %4.0f    %.2e   %.2e    %.2e   %.2e\n", t_total, ue32, ue64, tvd32, tvd64)

        # Release CPU memory for ref
        state_ref_cpu = nothing; probs_ref = nothing
    end

    return results
end

#==============================================================================#
# Experiment 5: Region Probability Accuracy
#==============================================================================#

"""
Experiment 5: Test if FP32 affects region probability accuracy.
Memory-efficient: state vector -> CPU, release GPU, then next precision.
"""
function experiment_5_region_probability(; n=14, t_total=20.0, gamma=0.5, dt=0.05)
    println("\n" * "="^60)
    println("Experiment 5: Region Probability Accuracy (n=$n)")
    println("="^60)

    results = ExperimentResult[]
    Ez = generate_test_Ez(n)
    trotter_steps = round(Int, t_total / dt)

    # Define regions based on Ez quantiles
    Ez_sorted = sort(Ez)
    N = length(Ez)

    # Region 1: bottom 5% of Ez (low energy states)
    region1_max = Ez_sorted[round(Int, 0.05 * N)]
    region1_min = minimum(Ez)

    # Region 2: top 5% of Ez (high energy states)
    region2_min = Ez_sorted[round(Int, 0.95 * N)]
    region2_max = maximum(Ez)

    println("Region 1: Ez in [$(round(region1_min, digits=2)), $(round(region1_max, digits=2))] (bottom 5%)")
    println("Region 2: Ez in [$(round(region2_min, digits=2)), $(round(region2_max, digits=2))] (top 5%)")

    # Reference: FP64 with fine dt -> CPU -> release GPU
    dt_ref = 0.01
    ref_steps = round(Int, t_total / dt_ref)
    te_ref = GPUExactTrotterEvolution(n, Ez; gamma=gamma, dt=dt_ref, precision=Float64)
    state_ref = qADV.evolve(te_ref, 0; trotter_steps=ref_steps)
    CUDA.synchronize()
    state_ref_cpu = Array(state_ref)
    state_ref = nothing; te_ref = nothing; GC.gc(); CUDA.reclaim()
    probs_ref = abs2.(state_ref_cpu)
    p1_ref = region_probability(probs_ref, Ez, region1_min, region1_max)
    p2_ref = region_probability(probs_ref, Ez, region2_min, region2_max)
    println("\nReference (FP64, dt=$dt_ref): p1=$(@sprintf("%.6f", p1_ref)), p2=$(@sprintf("%.6f", p2_ref))")

    # FP32 -> CPU -> release GPU
    te32 = GPUExactTrotterEvolution(n, Ez; gamma=gamma, dt=dt, precision=Float32)
    local state32
    t32 = CUDA.@elapsed begin
        state32 = qADV.evolve(te32, 0; trotter_steps=trotter_steps)
    end
    state32_cpu = Array(state32)
    state32 = nothing; te32 = nothing; GC.gc(); CUDA.reclaim()
    probs32 = abs2.(state32_cpu)
    ue32 = unitarity_error(state32_cpu)
    p1_32 = region_probability(probs32, Ez, region1_min, region1_max)
    p2_32 = region_probability(probs32, Ez, region2_min, region2_max)

    # Relative error
    err1_32 = abs(p1_32 - p1_ref) / max(p1_ref, 1e-10)
    err2_32 = abs(p2_32 - p2_ref) / max(p2_ref, 1e-10)
    avg_err_32 = (err1_32 + err2_32) / 2

    push!(results, ExperimentResult(
        "region_probability", n, "FP32", t_total, trotter_steps, gamma,
        ue32, nothing, avg_err_32, t32
    ))

    # FP64 -> CPU -> release GPU
    te64 = GPUExactTrotterEvolution(n, Ez; gamma=gamma, dt=dt, precision=Float64)
    local state64
    t64 = CUDA.@elapsed begin
        state64 = qADV.evolve(te64, 0; trotter_steps=trotter_steps)
    end
    state64_cpu = Array(state64)
    state64 = nothing; te64 = nothing; GC.gc(); CUDA.reclaim()
    probs64 = abs2.(state64_cpu)
    ue64 = unitarity_error(state64_cpu)
    p1_64 = region_probability(probs64, Ez, region1_min, region1_max)
    p2_64 = region_probability(probs64, Ez, region2_min, region2_max)

    err1_64 = abs(p1_64 - p1_ref) / max(p1_ref, 1e-10)
    err2_64 = abs(p2_64 - p2_ref) / max(p2_ref, 1e-10)
    avg_err_64 = (err1_64 + err2_64) / 2

    push!(results, ExperimentResult(
        "region_probability", n, "FP64", t_total, trotter_steps, gamma,
        ue64, nothing, avg_err_64, t64
    ))

    println("\nResults:")
    @printf("  FP32: p1=%.6f (err=%.2e), p2=%.6f (err=%.2e), avg_err=%.2e\n",
            p1_32, err1_32, p2_32, err2_32, avg_err_32)
    @printf("  FP64: p1=%.6f (err=%.2e), p2=%.6f (err=%.2e), avg_err=%.2e\n",
            p1_64, err1_64, p2_64, err2_64, avg_err_64)

    return results
end

#==============================================================================#
# Experiment 6: Large-Scale Test
#==============================================================================#

"""
Experiment 6: Large-scale test at n=28 (FP32) and n=26 (FP64).
Memory-efficient: state vector -> CPU, release GPU, then next precision.
"""
function experiment_6_large_scale(; n_fp32=28, n_fp64=26, t_total=20.0, gamma=0.5, dt=0.05)
    println("\n" * "="^60)
    println("Experiment 6: Large-Scale Test")
    println("="^60)

    results = ExperimentResult[]
    trotter_steps = round(Int, t_total / dt)

    # FP32 -> CPU -> release GPU
    println("\nFP32 at n=$n_fp32 (state: $(2^n_fp32 * 8 / 1e9) GB ComplexF32)...")
    Ez32 = generate_test_Ez(n_fp32)
    te32 = GPUExactTrotterEvolution(n_fp32, Ez32; gamma=gamma, dt=dt, precision=Float32)

    local state32
    t32 = CUDA.@elapsed begin
        state32 = qADV.evolve(te32, 0; trotter_steps=trotter_steps)
    end
    state32_cpu = Array(state32)
    state32 = nothing; te32 = nothing; Ez32 = nothing; GC.gc(); CUDA.reclaim()
    ue32 = unitarity_error(state32_cpu)

    push!(results, ExperimentResult(
        "large_scale", n_fp32, "FP32", t_total, trotter_steps, gamma,
        ue32, nothing, nothing, t32
    ))

    @printf("  FP32 n=%2d: UE=%.2e, time=%.2fs\n", n_fp32, ue32, t32)

    # FP64 -> CPU -> release GPU
    println("\nFP64 at n=$n_fp64 (state: $(2^n_fp64 * 16 / 1e9) GB ComplexF64)...")
    Ez64 = generate_test_Ez(n_fp64)
    te64 = GPUExactTrotterEvolution(n_fp64, Ez64; gamma=gamma, dt=dt, precision=Float64)

    local state64
    t64 = CUDA.@elapsed begin
        state64 = qADV.evolve(te64, 0; trotter_steps=trotter_steps)
    end
    state64_cpu = Array(state64)
    state64 = nothing; te64 = nothing; Ez64 = nothing; GC.gc(); CUDA.reclaim()
    ue64 = unitarity_error(state64_cpu)

    push!(results, ExperimentResult(
        "large_scale", n_fp64, "FP64", t_total, trotter_steps, gamma,
        ue64, nothing, nothing, t64
    ))

    @printf("  FP64 n=%2d: UE=%.2e, time=%.2fs\n", n_fp64, ue64, t64)

    return results
end

#==============================================================================#
# Main
#==============================================================================#

"""
Run all experiments and save results.
"""
function main(; output_file="fp32_vs_fp64_results.json", skip_large=false)
    println("="^60)
    println("FP32 vs FP64 Precision Analysis for GPU ExactTrotter")
    println("="^60)
    println()

    # GPU info
    println("GPU: ", CUDA.name(CUDA.device()))
    println("Memory: ", round(CUDA.totalmem(CUDA.device()) / 1e9, digits=1), " GB")
    println()

    all_results = Dict{String, Vector{ExperimentResult}}()

    # Run experiments
    println("Running Experiment 1: Ground Truth Comparison...")
    all_results["ground_truth"] = experiment_1_ground_truth()

    println("\nRunning Experiment 2: Unitarity Scaling...")
    all_results["unitarity_scaling"] = experiment_2_unitarity_scaling()

    println("\nRunning Experiment 3: Trotter U-Curve...")
    all_results["trotter_ucurve"] = experiment_3_trotter_ucurve()

    println("\nRunning Experiment 4: Long-Time Evolution...")
    all_results["long_time"] = experiment_4_long_time()

    println("\nRunning Experiment 5: Region Probability...")
    all_results["region_probability"] = experiment_5_region_probability()

    if !skip_large
        println("\nRunning Experiment 6: Large-Scale Test...")
        all_results["large_scale"] = experiment_6_large_scale()
    end

    # Convert to JSON-serializable format
    json_results = Dict{String, Any}()
    for (name, results) in all_results
        json_results[name] = [result_to_dict(r) for r in results]
    end

    # Save results
    output_path = joinpath(@__DIR__, "..", "docs", output_file)
    open(output_path, "w") do f
        JSON.print(f, json_results, 2)
    end
    println("\n" * "="^60)
    println("Results saved to: $output_path")

    # Print summary
    print_summary(all_results)

    return all_results
end

"""
Print summary of results with conclusions.
"""
function print_summary(all_results)
    println("\n" * "="^60)
    println("SUMMARY")
    println("="^60)

    # Ground truth summary
    if haskey(all_results, "ground_truth")
        println("\n1. Ground Truth (vs exact matrix exp):")
        for r in all_results["ground_truth"]
            if r.precision == "FP32" && r.n_qubits == 12 && r.t_total == 30.0
                @printf("   FP32 at n=12, t=30: TVD=%.2e\n", r.tvd_vs_reference)
            elseif r.precision == "FP64" && r.n_qubits == 12 && r.t_total == 30.0
                @printf("   FP64 at n=12, t=30: TVD=%.2e\n", r.tvd_vs_reference)
            end
        end
    end

    # Unitarity summary
    if haskey(all_results, "unitarity_scaling")
        println("\n2. Unitarity Error at t=30:")
        max_ue_32, max_ue_64 = 0.0, 0.0
        max_n_32, max_n_64 = 0, 0
        for r in all_results["unitarity_scaling"]
            if r.t_total == 30.0
                if r.precision == "FP32" && r.unitarity_error > max_ue_32
                    max_ue_32 = r.unitarity_error
                    max_n_32 = r.n_qubits
                elseif r.precision == "FP64" && r.unitarity_error > max_ue_64
                    max_ue_64 = r.unitarity_error
                    max_n_64 = r.n_qubits
                end
            end
        end
        @printf("   FP32 max UE: %.2e at n=%d\n", max_ue_32, max_n_32)
        @printf("   FP64 max UE: %.2e at n=%d\n", max_ue_64, max_n_64)
    end

    # U-curve summary
    if haskey(all_results, "trotter_ucurve")
        println("\n3. Trotter U-Curve Minimum:")
        min_tvd_32, min_tvd_64 = Inf, Inf
        for r in all_results["trotter_ucurve"]
            if r.precision == "FP32" && r.tvd_vs_reference !== nothing
                min_tvd_32 = min(min_tvd_32, r.tvd_vs_reference)
            elseif r.precision == "FP64" && r.tvd_vs_reference !== nothing
                min_tvd_64 = min(min_tvd_64, r.tvd_vs_reference)
            end
        end
        @printf("   FP32 min TVD: %.2e\n", min_tvd_32)
        @printf("   FP64 min TVD: %.2e\n", min_tvd_64)
    end

    # Region probability summary
    if haskey(all_results, "region_probability")
        println("\n4. Region Probability Error:")
        for r in all_results["region_probability"]
            @printf("   %s: avg error = %.2e\n", r.precision, r.region_prob_error)
        end
    end

    # Conclusions
    println("\n" * "="^60)
    println("CONCLUSIONS")
    println("="^60)
    println("(Fill in after running experiments)")
    println()
end
