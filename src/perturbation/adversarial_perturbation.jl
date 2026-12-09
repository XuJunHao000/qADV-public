"""
Adversarial perturbation functions and attack success judgment.

Implements the perturbation model for adversarial attack experiments:
- Sample space: X = {0,1}^n
- Original sample: x₀ ∈ X, label y = 0
- Perturbation vector: z ∈ {0,1}^n
- Apply function: x(z) = x₀ ⊕ z (XOR)
- Classifier: f: X → {0, 1}
- Attack success: f(x(z)) ≠ y (classification result changed)

Key insight: When x₀ = 0, x(z) = z, simplifying computation.
"""

"""
    apply_perturbation(x0::Integer, z::Integer) -> Integer

Apply perturbation to original sample: x(z) = x₀ ⊻ z (bitwise XOR)

# Arguments
- `x0`: Original sample (integer representation of bit string)
- `z`: Perturbation vector (integer representation of bit string)

# Returns
- Perturbed sample x(z)
"""
apply_perturbation(x0::Integer, z::Integer) = x0 ⊻ z


"""
    is_attack_successful(classifier_func, x0, z; original_label=0) -> Bool

Check if attack is successful: f(x(z)) ≠ y

# Arguments
- `classifier_func`: Classifier f: Integer -> Integer (returns class label)
- `x0`: Original sample
- `z`: Perturbation vector
- `original_label`: Original label y (default 0)

# Returns
- `true` if f(x(z)) ≠ y (attack successful)
"""
function is_attack_successful(
    classifier_func,
    x0::Integer,
    z::Integer;
    original_label::Integer = 0
)::Bool
    x_perturbed = apply_perturbation(x0, z)
    predicted_label = classifier_func(x_perturbed)
    return predicted_label != original_label
end


"""
    enumerate_solutions(classifier_func, n_qubits; x0=0, original_label=0) -> (n_solutions, solution_set)

Enumerate all successful perturbations (solution set).

When x0 = 0, x(z) = z, simplifying computation.

# Arguments
- `classifier_func`: Classifier f: Integer -> Integer
- `n_qubits`: Number of qubits (search space size = 2^n)
- `x0`: Original sample (default 0)
- `original_label`: Original label y (default 0)

# Returns
- Tuple `(n_solutions, solution_set)`:
  - `n_solutions`: Number of solutions |S|
  - `solution_set`: Set of all z where attack succeeds
"""
function enumerate_solutions(
    classifier_func,
    n_qubits::Integer;
    x0::Integer = 0,
    original_label::Integer = 0
)::Tuple{Int, Set{Int}}
    solution_set = Set{Int}()
    total_states = 1 << n_qubits  # 2^n_qubits

    for z in 0:(total_states - 1)
        if is_attack_successful(classifier_func, x0, z; original_label=original_label)
            push!(solution_set, z)
        end
    end

    return (length(solution_set), solution_set)
end


"""
    compute_solution_density(classifier_func, n_qubits; x0=0, original_label=0) -> Float64

Compute solution density ρ = |S| / 2^n.

# Arguments
- `classifier_func`: Classifier f: Integer -> Integer
- `n_qubits`: Number of qubits
- `x0`: Original sample (default 0)
- `original_label`: Original label y (default 0)

# Returns
- Solution density ρ ∈ (0, 1)
"""
function compute_solution_density(
    classifier_func,
    n_qubits::Integer;
    x0::Integer = 0,
    original_label::Integer = 0
)::Float64
    n_solutions, _ = enumerate_solutions(classifier_func, n_qubits; x0=x0, original_label=original_label)
    total_states = 1 << n_qubits
    return n_solutions / total_states
end


"""
    hamming_distance(z1::Integer, z2::Integer) -> Int

Compute Hamming distance between two states.

d_H(z1, z2) = number of differing bits = popcount(z1 ⊻ z2)

# Arguments
- `z1`: First state (integer)
- `z2`: Second state (integer)

# Returns
- Hamming distance (number of differing bits)
"""
hamming_distance(z1::Integer, z2::Integer)::Int = count_ones(z1 ⊻ z2)


"""
    hamming_weight(z::Integer) -> Int

Compute Hamming weight (popcount) of a state.

||z||_0 = number of 1-bits in z

# Arguments
- `z`: State (integer)

# Returns
- Hamming weight (number of 1-bits)
"""
hamming_weight(z::Integer)::Int = count_ones(z)
