# KrylovExactEvolution.jl
# Exact time evolution via Lanczos-based matrix exponential.
#
# Computes exp(-i H t) |psi0> for real symmetric H using the Lanczos algorithm
# to build a k-dimensional Krylov subspace, then exponentiates the small
# tridiagonal projection.
#
# This gives machine-precision accuracy (Float64 ~1e-15) for moderate k (~30-50),
# and serves as ground truth for validating Trotter-based evolution.
#
# Algorithm: Saad, "Analysis of some Krylov subspace approximations to the
# matrix exponential operator", SIAM J. Numer. Anal. 29 (1992), pp. 209-228.
#
# For symmetric H, the Arnoldi iteration reduces to the three-term Lanczos
# recurrence, producing a real symmetric tridiagonal T_k. The approximation is:
#
#   exp(-i H t) |v> ≈ ||v|| * V_k * exp(-i T_k t) * e_1
#
# where V_k is the N x k matrix of orthonormal Lanczos vectors.

using LinearAlgebra
using SparseArrays

export krylov_expm_evolution, build_threshold_hamiltonian_sparse

"""
    build_threshold_hamiltonian_sparse(n, Ez, B_perp) -> SparseMatrixCSC{Float64}

Build the threshold oracle Hamiltonian as a sparse matrix.

H = diag(Ez) - B_perp * sum_k sigma_x^k

where sigma_x^k flips bit k, connecting |z> to |z XOR 2^k> with coefficient -B_perp.

The matrix is real symmetric with at most (n+1) nonzeros per row:
- 1 diagonal entry from Ez[z+1]
- n off-diagonal entries from sigma_x bit flips

# Arguments
- `n::Int`: number of qubits
- `Ez::Vector{Float64}`: energy vector of length 2^n (computational basis)
- `B_perp::Float64`: transverse field strength

# Returns
Sparse CSC matrix of size 2^n x 2^n.
"""
function build_threshold_hamiltonian_sparse(n::Int, Ez::Vector{Float64}, B_perp::Float64)
    N = 1 << n
    length(Ez) == N || error("Ez must have length 2^n = $N, got $(length(Ez))")

    # Estimate nnz: N diagonal + N*n off-diagonal
    nnz_est = N * (n + 1)
    I_idx = Vector{Int}(undef, nnz_est)
    J_idx = Vector{Int}(undef, nnz_est)
    V_val = Vector{Float64}(undef, nnz_est)

    pos = 0
    for z in 0:N-1
        row = z + 1

        # Diagonal: Ez[z+1]
        if Ez[row] != 0.0
            pos += 1
            I_idx[pos] = row
            J_idx[pos] = row
            V_val[pos] = Ez[row]
        end

        # Off-diagonal: -B_perp for each bit flip
        for k in 0:n-1
            z_flip = z ⊻ (1 << k)
            col = z_flip + 1
            pos += 1
            I_idx[pos] = row
            J_idx[pos] = col
            V_val[pos] = -B_perp
        end
    end

    resize!(I_idx, pos)
    resize!(J_idx, pos)
    resize!(V_val, pos)

    return sparse(I_idx, J_idx, V_val, N, N)
end


"""
    lanczos_basis(H, v, k; tol=1e-15) -> (alphas, betas, V)

Run k steps of Lanczos iteration on symmetric matrix H with starting vector v.

Returns:
- `alphas::Vector{Float64}`: diagonal of tridiagonal T (length k)
- `betas::Vector{Float64}`: sub/super-diagonal of T (length k-1)
- `V::Matrix{ComplexF64}`: N x k matrix of orthonormal Lanczos vectors

Uses full reorthogonalization (Gram-Schmidt against all previous vectors)
to maintain numerical orthogonality. This costs O(k^2 N) but guarantees
accuracy to machine precision.

If a "happy breakdown" occurs (beta ≈ 0), the iteration terminates early
and returns fewer than k vectors. This means the Krylov subspace is invariant
and the approximation is exact.
"""
function lanczos_basis(H, v::Vector{ComplexF64}, k::Int; tol::Float64=1e-15)
    N = length(v)
    norm_v = norm(v)
    norm_v > 0 || error("Starting vector must be nonzero")

    alphas = Float64[]
    betas = Float64[]
    V = zeros(ComplexF64, N, k)

    # q1 = v / ||v||
    V[:, 1] = v / norm_v
    q_prev = zeros(ComplexF64, N)  # q_{j-1}
    beta_j = 0.0

    for j in 1:k
        q_j = @view V[:, j]

        # w = H * q_j - beta_j * q_{j-1}
        w = H * q_j - beta_j * q_prev

        # alpha_j = real(q_j' * w)  (H is real symmetric, so this is real)
        alpha_j = real(dot(q_j, w))
        push!(alphas, alpha_j)

        # w = w - alpha_j * q_j
        w .-= alpha_j .* q_j

        # Full reorthogonalization: remove components along all previous q_i
        for i in 1:j
            q_i = @view V[:, i]
            coeff = dot(q_i, w)
            w .-= coeff .* q_i
        end

        # beta_{j+1} = ||w||
        beta_next = norm(w)

        # Happy breakdown: Krylov subspace is invariant
        if beta_next < tol * norm_v
            V_out = V[:, 1:j]
            return alphas, betas, V_out
        end

        if j < k
            push!(betas, beta_next)
            V[:, j+1] = w / beta_next
            q_prev = Vector(q_j)  # copy for next iteration
            beta_j = beta_next
        end
    end

    return alphas, betas, V
end


"""
    krylov_expm_evolution(H, psi0, t_values; krylov_dim=50, tol=1e-15)
        -> Vector{Vector{ComplexF64}}

Compute exp(-i H t) |psi0> at multiple time values using a single Lanczos
factorization.

The Lanczos iteration is run once to produce the tridiagonal T_k and basis V_k.
Then for each t in t_values, the small matrix exponential exp(-i T_k t) is
computed (k x k dense matrix, negligible cost), and the result is
||psi0|| * V_k * exp(-i T_k t) * e_1.

# Arguments
- `H`: Hamiltonian (real symmetric matrix or sparse matrix, supports H * v)
- `psi0::Vector{ComplexF64}`: initial state
- `t_values`: iterable of time values at which to evaluate
- `krylov_dim::Int=50`: Lanczos iteration count (k)
- `tol::Float64=1e-15`: tolerance for happy breakdown detection

# Returns
Vector of state vectors, one per time value.

# Accuracy
For well-conditioned problems with ||H|| * max(t) / k << 1, the error is
bounded by 2 * (e * ||H|| * t / (2k))^k / k!, which for typical parameters
(||H|| * t ~ 100, k = 50) gives error ~ 10^{-15}.
"""
function krylov_expm_evolution(
    H, psi0::Vector{ComplexF64}, t_values;
    krylov_dim::Int = 50, tol::Float64 = 1e-15
)
    norm_psi0 = norm(psi0)
    norm_psi0 > 0 || error("Initial state must be nonzero")

    # Step 1: Lanczos iteration (done once)
    alphas, betas, V = lanczos_basis(H, psi0, krylov_dim; tol=tol)
    k_actual = length(alphas)

    # Build tridiagonal T_k (real symmetric, k x k)
    T = SymTridiagonal(alphas, betas)

    # Step 2: For each t, compute exp(-i T t) * e1, then V * result
    e1 = zeros(ComplexF64, k_actual)
    e1[1] = 1.0

    results = Vector{Vector{ComplexF64}}()

    for t in t_values
        # exp(-i T t) is a k x k dense matrix
        # For k ~ 50, this is instant
        expT = exp(-im * t * Matrix(T))
        coeff = expT * e1

        # psi(t) = ||psi0|| * V * coeff
        psi_t = V * (norm_psi0 * coeff)
        push!(results, psi_t)
    end

    return results
end


"""
    krylov_expm_observables(H, psi0, t_values, z0, z_target;
                            krylov_dim=50, tol=1e-15)
        -> (t_out, P_survive, P_target, P_marked, norms)

Compute time evolution and extract observables at each time point.

This is the convenience function for the dt precision experiment:
runs Krylov evolution once, then extracts P_survive, P_target, etc.
at each time point.

# Returns
Tuple of vectors, each of length(t_values):
- `t_out`: copy of t_values
- `P_survive`: |<z0|psi(t)>|^2
- `P_target`: |<z_target|psi(t)>|^2
- `P_marked`: P_survive + P_target
- `norms`: ||psi(t)||^2 (should be 1.0 to machine precision)
"""
function krylov_expm_observables(
    H, psi0::Vector{ComplexF64}, t_values,
    z0::Int, z_target::Int;
    krylov_dim::Int = 50, tol::Float64 = 1e-15
)
    norm_psi0 = norm(psi0)

    # Lanczos iteration
    alphas, betas, V = lanczos_basis(H, psi0, krylov_dim; tol=tol)
    k_actual = length(alphas)
    T = SymTridiagonal(alphas, betas)

    e1 = zeros(ComplexF64, k_actual)
    e1[1] = 1.0

    # Pre-extract relevant rows of V for fast observable computation
    # V[z0+1, :] and V[z_target+1, :] are the rows we need
    v_row_z0 = V[z0 + 1, :]           # 1 x k vector
    v_row_zt = V[z_target + 1, :]     # 1 x k vector

    t_out = Float64[]
    P_survive_out = Float64[]
    P_target_out = Float64[]
    P_marked_out = Float64[]
    norms_out = Float64[]

    for t in t_values
        expT = exp(-im * t * Matrix(T))
        coeff = expT * e1  # k-vector

        # <z0|psi(t)> = norm_psi0 * v_row_z0 . coeff
        amp_z0 = norm_psi0 * dot(v_row_z0, coeff)
        amp_zt = norm_psi0 * dot(v_row_zt, coeff)

        ps = abs2(amp_z0)
        pt = abs2(amp_zt)

        # Norm: ||psi(t)||^2 = norm_psi0^2 * ||coeff||^2
        # (since V is orthonormal, ||V*coeff|| = ||coeff||)
        nm = norm_psi0^2 * sum(abs2, coeff)

        push!(t_out, Float64(t))
        push!(P_survive_out, ps)
        push!(P_target_out, pt)
        push!(P_marked_out, ps + pt)
        push!(norms_out, nm)
    end

    return t_out, P_survive_out, P_target_out, P_marked_out, norms_out
end
