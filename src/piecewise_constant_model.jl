"""
Piecewise constant function model for QADV experiments.
"""


"""
    PiecewiseConstantModel

Piecewise constant function defined by breakpoints and values.

The function is defined on [domain[1], domain[2]] with n regions
separated by n-1 breakpoints. Each region has a constant value.

# Fields
- `breakpoints::Vector{Float64}`: Sorted breakpoints (n-1 for n regions)
- `values::Vector{Float64}`: Values for each region (n values)
- `domain::Tuple{Float64, Float64}`: Domain (min, max)

# Example
```julia
# 3 regions: [-2, -1), [-1, 1), [1, 2]
model = PiecewiseConstantModel(
    [-1.0, 1.0],     # 2 breakpoints
    [0.0, 1.0, 2.0], # 3 values
    (-2.0, 2.0)
)
evaluate(model, 0.5)  # Returns 1.0 (middle region)
```
"""
struct PiecewiseConstantModel
    breakpoints::Vector{Float64}
    values::Vector{Float64}
    domain::Tuple{Float64, Float64}

    function PiecewiseConstantModel(
        breakpoints::AbstractVector{<:Real},
        values::AbstractVector{<:Real},
        domain::Tuple{<:Real, <:Real}
    )
        bp = sort(Float64.(breakpoints))
        v = Float64.(values)
        d = (Float64(domain[1]), Float64(domain[2]))

        length(v) == length(bp) + 1 || throw(ArgumentError(
            "values length $(length(v)) must equal breakpoints length + 1 = $(length(bp) + 1)"
        ))

        new(bp, v, d)
    end
end


"""
    evaluate(model::PiecewiseConstantModel, x::Real) -> Float64

Evaluate the piecewise constant function at point x.

# Arguments
- `model`: PiecewiseConstantModel instance
- `x`: Point to evaluate

# Returns
- Function value at x
"""
function evaluate(model::PiecewiseConstantModel, x::Real)::Float64
    # Clamp to domain
    x_clamped = clamp(x, model.domain[1], model.domain[2])

    # Find which region x falls into
    for (i, bp) in enumerate(model.breakpoints)
        if x_clamped < bp
            return model.values[i]
        end
    end
    return model.values[end]
end


"""
    evaluate(model::PiecewiseConstantModel, coords::AbstractVector{<:Real}) -> Float64

Evaluate with vector input (for compatibility with multi-dimensional interfaces).
Takes first coordinate.
"""
function evaluate(model::PiecewiseConstantModel, coords::AbstractVector{<:Real})::Float64
    return evaluate(model, coords[1])
end


"""
    dimension(model::PiecewiseConstantModel) -> Int

Return parameter space dimension (always 1 for now).
"""
dimension(model::PiecewiseConstantModel)::Int = 1


"""
    get_global_minimum(model::PiecewiseConstantModel) -> (position, value)

Return global minimum position and value.

For compatibility with optimization interfaces.
Returns center of domain and minimum value.
"""
function get_global_minimum(model::PiecewiseConstantModel)::Tuple{Vector{Float64}, Float64}
    min_value = minimum(model.values)
    center = (model.domain[1] + model.domain[2]) / 2
    return ([center], min_value)
end
