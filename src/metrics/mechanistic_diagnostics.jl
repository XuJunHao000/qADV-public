"""
Mechanistic diagnostics for H1 validation.

Metrics defined in Part III §III.3.2:
- P_G(d₀, ε): Good proposal rate = Pr[d_H ≥ d₀ ∧ |ΔE| ≤ ε]
- Hamming distance distribution of proposals
- Energy difference distribution of proposals

These metrics explain WHY quantum methods may be better (mechanism).
"""

# Import hamming_distance from perturbation module (defined in parent package)


"""
    compute_good_proposal_rate(proposals, d_min, epsilon) -> Float64

Compute Good Proposal Rate P_G(d₀, ε).

P_G(d₀, ε) = Pr[d_H(z,z') ≥ d₀ ∧ |E(z')-E(z)| ≤ ε]

Definition (Part III §III.2, H1):
The probability that a proposal is both:
- "far" (Hamming distance ≥ d₀)
- "energy-matched" (|ΔE| ≤ ε)

This is the key mechanistic metric: if qADV has higher P_G than classical,
it supports H1 (energy-aware far jumps).

# Arguments
- `proposals`: Vector of ProposalInfo (from classical_mh_samplers)
- `d_min`: Minimum Hamming distance threshold d₀
- `epsilon`: Maximum energy difference threshold ε

# Returns
- P_G ∈ [0, 1]
"""
function compute_good_proposal_rate(
    proposals::AbstractVector{ProposalInfo},
    d_min::Integer,
    epsilon::Real
)::Float64
    if isempty(proposals)
        return 0.0
    end

    good_count = 0
    for p in proposals
        d_h = hamming_distance(p.current_state, p.proposed_state)
        delta_e = abs(p.proposed_energy - p.current_energy)
        if d_h >= d_min && delta_e <= epsilon
            good_count += 1
        end
    end

    return good_count / length(proposals)
end


"""
    compute_hamming_distance_distribution(proposals) -> Vector{Int}

Compute distribution of Hamming distances in proposals.

Used for visualizing H1 diagnostics: quantum should show
higher distances than local MH (which is always 1).

# Arguments
- `proposals`: Vector of ProposalInfo

# Returns
- Vector of Hamming distances
"""
function compute_hamming_distance_distribution(
    proposals::AbstractVector{ProposalInfo}
)::Vector{Int}
    if isempty(proposals)
        return Int[]
    end
    return [hamming_distance(p.current_state, p.proposed_state) for p in proposals]
end


"""
    compute_energy_difference_distribution(proposals) -> Vector{Float64}

Compute distribution of |ΔE| in proposals.

Used for visualizing H1 diagnostics: quantum should show
smaller |ΔE| for large jumps (energy matching).

# Arguments
- `proposals`: Vector of ProposalInfo

# Returns
- Vector of |ΔE| values
"""
function compute_energy_difference_distribution(
    proposals::AbstractVector{ProposalInfo}
)::Vector{Float64}
    if isempty(proposals)
        return Float64[]
    end
    return [abs(p.proposed_energy - p.current_energy) for p in proposals]
end
