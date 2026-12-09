"""
Artificial binary classifiers for Phase I-A experiments.

Provides three types of artificial binary classifiers for validating
quantum sampler mechanisms (H1-H4 hypotheses) with precisely controlled solution density.

Classifier types:
1. Random threshold: uniform solution distribution (H2 validation)
2. Clustered: clustered solution distribution (H3 ablation)
3. Hamming threshold: solutions by Hamming weight

All classifiers: f: X → {0, 1}, return class label.
Convention: x₀ has label y = 0, attack success = f(x(z)) = 1 ≠ y.
"""

using Random

# Import from perturbation module (in same package)
# hamming_distance and hamming_weight are defined in adversarial_perturbation.jl


"""
Metadata returned by classifier factory functions.
"""
struct ClassifierMetadata
    type::String
    n_qubits::Int
    true_density::Float64
    n_solutions::Int
    solution_set::Set{Int}
    extra::Dict{String, Any}  # Additional type-specific metadata
end


"""
    hash_state(state::Integer, seed::Integer) -> UInt32

Hash a state with seed for random threshold classifier.
Uses Julia's built-in hash for reproducibility.
"""
function hash_state(state::Integer, seed::Integer)::UInt32
    # Combine state and seed, then hash to get uniform distribution
    h = hash((state, seed))
    return UInt32(h & 0xFFFFFFFF)
end


"""
    create_random_threshold_classifier(n_qubits, solution_density; seed=42)

Create random threshold classifier with uniform solution distribution.

Implementation: f(x) = 1 if hash(x, seed) mod M < θ else 0
where θ = solution_density * M controls the target density.

# Arguments
- `n_qubits`: Number of qubits (search space size = 2^n)
- `solution_density`: Target solution density ρ ∈ (0, 1)
- `seed`: Hash seed for reproducibility

# Returns
- Tuple `(classifier, metadata)`:
  - classifier: Function x -> class_label (0 or 1)
  - metadata: ClassifierMetadata with solution set
"""
function create_random_threshold_classifier(
    n_qubits::Integer,
    solution_density::Real;
    seed::Integer = 42
)
    M = UInt32(2^32 - 1)  # Max UInt32
    threshold = UInt32(round(solution_density * M))
    total_states = 1 << n_qubits

    # Pre-compute solution set
    solution_set = Set{Int}()
    for state in 0:(total_states - 1)
        if hash_state(state, seed) < threshold
            push!(solution_set, state)
        end
    end

    true_density = length(solution_set) / total_states

    # Classifier function
    classifier = function(state::Integer)
        return hash_state(state, seed) < threshold ? 1 : 0
    end

    metadata = ClassifierMetadata(
        "random_threshold",
        n_qubits,
        true_density,
        length(solution_set),
        solution_set,
        Dict{String, Any}(
            "target_density" => solution_density,
            "seed" => seed
        )
    )

    return (classifier, metadata)
end


"""
    create_clustered_classifier(n_qubits, n_clusters, cluster_radius; seed=42)

Create clustered classifier with solutions distributed in clusters.

Implementation: f(x) = 1 if min_k d_H(x, c_k) ≤ r else 0
where c_k are cluster centers and r is the cluster radius.

Constraint: Cluster centers must be separated by > 2r to avoid overlap.

# Arguments
- `n_qubits`: Number of qubits (search space size = 2^n)
- `n_clusters`: Number of clusters K
- `cluster_radius`: Cluster radius r
- `seed`: Random seed for cluster center generation

# Returns
- Tuple `(classifier, metadata)`:
  - classifier: Function x -> class_label (0 or 1)
  - metadata: ClassifierMetadata with cluster centers and solution set
"""
function create_clustered_classifier(
    n_qubits::Integer,
    n_clusters::Integer,
    cluster_radius::Integer;
    seed::Integer = 42
)
    rng = MersenneTwister(seed)
    total_states = 1 << n_qubits
    min_separation = 2 * cluster_radius + 1

    # Generate non-overlapping cluster centers using rejection sampling
    cluster_centers = Int[]
    max_attempts = 10000
    attempts = 0

    while length(cluster_centers) < n_clusters && attempts < max_attempts
        candidate = rand(rng, 0:(total_states - 1))
        # Check separation from existing centers
        is_valid = all(hamming_distance(candidate, c) >= min_separation for c in cluster_centers)
        if is_valid
            push!(cluster_centers, candidate)
        end
        attempts += 1
    end

    if length(cluster_centers) < n_clusters
        error(
            "Could not generate $n_clusters non-overlapping clusters with radius $cluster_radius. " *
            "Only found $(length(cluster_centers)) centers in $max_attempts attempts."
        )
    end

    # Pre-compute solution set
    solution_set = Set{Int}()
    for state in 0:(total_states - 1)
        min_dist = minimum(hamming_distance(state, c) for c in cluster_centers)
        if min_dist <= cluster_radius
            push!(solution_set, state)
        end
    end

    true_density = length(solution_set) / total_states

    # Classifier function (captures cluster_centers)
    classifier = function(state::Integer)
        min_dist = minimum(hamming_distance(state, c) for c in cluster_centers)
        return min_dist <= cluster_radius ? 1 : 0
    end

    metadata = ClassifierMetadata(
        "clustered",
        n_qubits,
        true_density,
        length(solution_set),
        solution_set,
        Dict{String, Any}(
            "n_clusters" => n_clusters,
            "cluster_radius" => cluster_radius,
            "cluster_centers" => cluster_centers,
            "seed" => seed
        )
    )

    return (classifier, metadata)
end


"""
    create_hamming_threshold_classifier(n_qubits, weight_threshold)

Create Hamming threshold classifier.

Implementation: f(x) = 1 if ||x||₀ ≤ w* else 0
where ||x||₀ is the Hamming weight (number of 1-bits).

The number of solutions is sum_{k=0}^{w*} C(n, k).

# Arguments
- `n_qubits`: Number of qubits
- `weight_threshold`: Hamming weight threshold w*

# Returns
- Tuple `(classifier, metadata)`:
  - classifier: Function x -> class_label (0 or 1)
  - metadata: ClassifierMetadata with formula
"""
function create_hamming_threshold_classifier(
    n_qubits::Integer,
    weight_threshold::Integer
)
    total_states = 1 << n_qubits

    # Compute exact solution count: sum of C(n, k) for k = 0 to w*
    n_solutions = sum(binomial(n_qubits, k) for k in 0:weight_threshold)
    true_density = n_solutions / total_states

    # Pre-compute solution set
    solution_set = Set{Int}()
    for state in 0:(total_states - 1)
        if hamming_weight(state) <= weight_threshold
            push!(solution_set, state)
        end
    end

    # Classifier function
    classifier = function(state::Integer)
        return hamming_weight(state) <= weight_threshold ? 1 : 0
    end

    formula = "sum_{k=0}^{$weight_threshold} C($n_qubits, k) = $n_solutions"

    metadata = ClassifierMetadata(
        "hamming_threshold",
        n_qubits,
        true_density,
        n_solutions,
        solution_set,
        Dict{String, Any}(
            "weight_threshold" => weight_threshold,
            "formula" => formula
        )
    )

    return (classifier, metadata)
end
