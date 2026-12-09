using Test
using LinearAlgebra
using SparseArrays
using qADV

@testset "KrylovExactEvolution" begin

    # ================================================================== #
    # Helper: dense ED ground truth for small systems
    # ================================================================== #

    """Dense exact diagonalization: exp(-i H t) |psi0>"""
    function dense_ed_evolve(H_dense::Matrix{Float64}, psi0::Vector{ComplexF64}, t::Float64)
        evals, evecs = eigen(Symmetric(H_dense))
        coeffs = evecs' * psi0  # projection onto eigenbasis
        # psi(t) = sum_k c_k exp(-i E_k t) |k>
        phases = exp.(-im .* evals .* t)
        return evecs * (coeffs .* phases)
    end

    # ================================================================== #
    # Test 1: build_threshold_hamiltonian_sparse
    # ================================================================== #
    @testset "sparse Hamiltonian construction" begin
        n = 4
        N = 1 << n
        B_perp = 0.5

        Ez = zeros(Float64, N)
        Ez[1] = -1.0   # z=0 marked
        Ez[4] = -1.0   # z=3 marked

        H_sparse = build_threshold_hamiltonian_sparse(n, Ez, B_perp)

        # Check dimensions
        @test size(H_sparse) == (N, N)

        # Check symmetry
        @test norm(H_sparse - H_sparse') < 1e-14

        # Check diagonal
        @test H_sparse[1, 1] ≈ -1.0
        @test H_sparse[4, 4] ≈ -1.0
        @test H_sparse[2, 2] ≈ 0.0

        # Check off-diagonal: |0000> connects to |0001>, |0010>, |0100>, |1000>
        # which are z=1,2,4,8 -> indices 2,3,5,9
        @test H_sparse[1, 2] ≈ -B_perp
        @test H_sparse[1, 3] ≈ -B_perp
        @test H_sparse[1, 5] ≈ -B_perp
        @test H_sparse[1, 9] ≈ -B_perp
        # Non-neighbor should be zero
        @test H_sparse[1, 4] ≈ 0.0  # z=0 to z=3 is Hamming distance 2

        # Compare with dense construction
        H_dense = zeros(Float64, N, N)
        for z in 0:N-1
            H_dense[z+1, z+1] = Ez[z+1]
            for k in 0:n-1
                zf = z ⊻ (1 << k)
                H_dense[z+1, zf+1] -= B_perp
            end
        end
        @test norm(Matrix(H_sparse) - H_dense) < 1e-14
    end

    # ================================================================== #
    # Test 2: Lanczos vs dense ED — single time point
    # ================================================================== #
    @testset "Krylov vs dense ED — n=6 single time" begin
        n = 6
        N = 1 << n
        c = 2.0
        B_perp = c / sqrt(n)

        Ez = zeros(Float64, N)
        Ez[1] = -1.0   # z0=0
        Ez[2] = -1.0   # z_target=1 (d_H=1)

        H_sparse = build_threshold_hamiltonian_sparse(n, Ez, B_perp)
        H_dense = Matrix(H_sparse)

        psi0 = zeros(ComplexF64, N)
        psi0[1] = 1.0

        t = 10.0
        psi_ed = dense_ed_evolve(H_dense, psi0, t)
        psi_krylov = krylov_expm_evolution(H_sparse, psi0, [t]; krylov_dim=40)[1]

        # Should agree to machine precision
        @test norm(psi_krylov - psi_ed) < 1e-12
        @test abs(abs2(psi_krylov[1]) - abs2(psi_ed[1])) < 1e-12
        @test abs(abs2(psi_krylov[2]) - abs2(psi_ed[2])) < 1e-12
    end

    # ================================================================== #
    # Test 3: Krylov vs dense ED — multiple time points, n=8
    # ================================================================== #
    @testset "Krylov vs dense ED — n=8 time series" begin
        n = 8
        N = 1 << n
        c = 4.3
        B_perp = c / sqrt(n)

        Ez = zeros(Float64, N)
        Ez[1] = -1.0   # z0=0
        Ez[4] = -1.0   # z_target=3 (d_H=2)

        H_sparse = build_threshold_hamiltonian_sparse(n, Ez, B_perp)
        H_dense = Matrix(H_sparse)

        psi0 = zeros(ComplexF64, N)
        psi0[1] = 1.0

        t_values = [0.0, 1.0, 5.0, 10.0, 20.0, 50.0]

        for t in t_values
            psi_ed = dense_ed_evolve(H_dense, psi0, t)
            psi_krylov = krylov_expm_evolution(H_sparse, psi0, [t]; krylov_dim=50)[1]

            err = norm(psi_krylov - psi_ed)
            @test err < 1e-11
        end
    end

    # ================================================================== #
    # Test 4: Unitarity preservation
    # ================================================================== #
    @testset "unitarity" begin
        n = 8
        N = 1 << n
        c = 4.3
        B_perp = c / sqrt(n)

        Ez = zeros(Float64, N)
        Ez[1] = -1.0
        Ez[2] = -1.0

        H_sparse = build_threshold_hamiltonian_sparse(n, Ez, B_perp)
        psi0 = zeros(ComplexF64, N)
        psi0[1] = 1.0

        t_values = [0.0, 1.0, 10.0, 100.0]
        states = krylov_expm_evolution(H_sparse, psi0, t_values; krylov_dim=50)

        for (i, t) in enumerate(t_values)
            nm = sum(abs2, states[i])
            @test abs(nm - 1.0) < 1e-12
        end
    end

    # ================================================================== #
    # Test 5: krylov_expm_observables convenience function
    # ================================================================== #
    @testset "observables function" begin
        n = 6
        N = 1 << n
        c = 2.0
        B_perp = c / sqrt(n)
        z0 = 0
        z_target = 1

        Ez = zeros(Float64, N)
        Ez[z0 + 1] = -1.0
        Ez[z_target + 1] = -1.0

        H_sparse = build_threshold_hamiltonian_sparse(n, Ez, B_perp)
        H_dense = Matrix(H_sparse)

        psi0 = zeros(ComplexF64, N)
        psi0[z0 + 1] = 1.0

        t_values = collect(range(0.0, 30.0, length=100))

        t_out, ps, pt, pm, norms = krylov_expm_observables(
            H_sparse, psi0, t_values, z0, z_target; krylov_dim=50
        )

        # Check against dense ED at a few points
        for idx in [1, 25, 50, 75, 100]
            t = t_values[idx]
            psi_ed = dense_ed_evolve(H_dense, psi0, t)
            @test abs(ps[idx] - abs2(psi_ed[z0 + 1])) < 1e-11
            @test abs(pt[idx] - abs2(psi_ed[z_target + 1])) < 1e-11
        end

        # Normalization
        for i in 1:length(t_values)
            @test abs(norms[i] - 1.0) < 1e-12
        end

        # P_marked = P_survive + P_target
        for i in 1:length(t_values)
            @test abs(pm[i] - ps[i] - pt[i]) < 1e-14
        end

        # At t=0: P_survive=1, P_target=0
        @test abs(ps[1] - 1.0) < 1e-14
        @test abs(pt[1]) < 1e-14
    end

    # ================================================================== #
    # Test 6: Krylov dimension convergence
    # ================================================================== #
    @testset "Krylov dimension convergence" begin
        n = 8
        N = 1 << n
        c = 4.3
        B_perp = c / sqrt(n)

        Ez = zeros(Float64, N)
        Ez[1] = -1.0
        Ez[2] = -1.0

        H_sparse = build_threshold_hamiltonian_sparse(n, Ez, B_perp)
        H_dense = Matrix(H_sparse)

        psi0 = zeros(ComplexF64, N)
        psi0[1] = 1.0
        t = 30.0

        psi_ed = dense_ed_evolve(H_dense, psi0, t)

        # Error should decrease with increasing k
        prev_err = Inf
        for k in [10, 20, 30, 40, 50]
            psi_k = krylov_expm_evolution(H_sparse, psi0, [t]; krylov_dim=k)[1]
            err = norm(psi_k - psi_ed)
            @test err <= prev_err
            prev_err = err
        end

        # k=50 should be machine precision for n=8
        psi_50 = krylov_expm_evolution(H_sparse, psi0, [t]; krylov_dim=50)[1]
        @test norm(psi_50 - psi_ed) < 1e-11

        # Final error should be near machine epsilon
        @test prev_err < 1e-11
    end

    # ================================================================== #
    # Test 7: Large t (d_H=3 regime)
    # ================================================================== #
    @testset "large t evolution (d_H=3)" begin
        n = 8
        N = 1 << n
        c = 4.3
        B_perp = c / sqrt(n)

        Ez = zeros(Float64, N)
        Ez[1] = -1.0       # z0=0
        Ez[8] = -1.0       # z_target=7 (d_H=3, flip bits 0,1,2)

        H_sparse = build_threshold_hamiltonian_sparse(n, Ez, B_perp)
        H_dense = Matrix(H_sparse)

        psi0 = zeros(ComplexF64, N)
        psi0[1] = 1.0

        # d_H=3: t_peak ~ n^{3/2} ~ 22, test up to 100
        t = 100.0
        psi_ed = dense_ed_evolve(H_dense, psi0, t)
        psi_krylov = krylov_expm_evolution(H_sparse, psi0, [t]; krylov_dim=60)[1]

        @test norm(psi_krylov - psi_ed) < 1e-10
    end

    # ================================================================== #
    # Test 8: Sparse vs dense H give same result
    # ================================================================== #
    @testset "sparse vs dense H" begin
        n = 6
        N = 1 << n
        c = 2.0
        B_perp = c / sqrt(n)

        Ez = zeros(Float64, N)
        Ez[1] = -1.0
        Ez[2] = -1.0

        H_sparse = build_threshold_hamiltonian_sparse(n, Ez, B_perp)
        H_dense = Matrix(H_sparse)

        psi0 = zeros(ComplexF64, N)
        psi0[1] = 1.0
        t = 15.0

        psi_sparse = krylov_expm_evolution(H_sparse, psi0, [t]; krylov_dim=40)[1]
        psi_dense = krylov_expm_evolution(H_dense, psi0, [t]; krylov_dim=40)[1]

        @test norm(psi_sparse - psi_dense) < 1e-13
    end

    # ================================================================== #
    # Test 9: Happy breakdown (trivial case)
    # ================================================================== #
    @testset "happy breakdown — eigenstate" begin
        n = 4
        N = 1 << n
        B_perp = 0.5

        Ez = zeros(Float64, N)
        Ez[1] = -1.0

        H_sparse = build_threshold_hamiltonian_sparse(n, Ez, B_perp)
        H_dense = Matrix(H_sparse)

        # Start from an eigenstate: should get happy breakdown or perfect result
        evals, evecs = eigen(Symmetric(H_dense))
        psi0 = ComplexF64.(evecs[:, 1])  # ground state

        t = 10.0
        psi_krylov = krylov_expm_evolution(H_sparse, psi0, [t]; krylov_dim=20)[1]
        psi_exact = exp(-im * evals[1] * t) .* psi0

        @test norm(psi_krylov - psi_exact) < 1e-12
    end

    # ================================================================== #
    # Test 10: Error handling
    # ================================================================== #
    @testset "error handling" begin
        n = 4
        N = 1 << n

        Ez_bad = zeros(Float64, 5)  # wrong length
        @test_throws ErrorException build_threshold_hamiltonian_sparse(n, Ez_bad, 0.5)

        H = build_threshold_hamiltonian_sparse(n, zeros(Float64, N), 0.5)
        psi_zero = zeros(ComplexF64, N)
        @test_throws ErrorException krylov_expm_evolution(H, psi_zero, [1.0])
    end

end
