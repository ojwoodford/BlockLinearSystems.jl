using Test, LinearAlgebra, SparseArrays, StaticArrays, Static, BlockLinearSystems

@testset "zero! functionality across systems" begin
    # --------------------------------------------------------------------------
    # 1. DenseBlockLinearSystem zero!
    # --------------------------------------------------------------------------
    @testset "DenseBlockLinearSystem zero!" begin
        bdm = DenseBlockLinearSystem{Float64}([2, 3])
        fill!(bdm.data, 42.0)
        @test any(!iszero, bdm.data)
        BlockLinearSystems.zero!(bdm)
        @test all(iszero, bdm.data)
    end

    # --------------------------------------------------------------------------
    # 2. SparseBlockLinearSystem zero!
    # --------------------------------------------------------------------------
    @testset "SparseBlockLinearSystem zero!" begin
        pattern = sparse([true false true; false true false; true false true])
        sbls = SparseBlockLinearSystem{Float64}(pattern, [2, 2, 2], [2, 2, 2])
        fill!(sbls.data, 99.0)
        @test any(!iszero, sbls.data)
        BlockLinearSystems.zero!(sbls)
        @test all(iszero, sbls.data)
    end

    # --------------------------------------------------------------------------
    # 3. SchurBlockHessian zero! (Dense & Sparse R)
    # --------------------------------------------------------------------------
    @testset "SchurBlockHessian zero!" begin
        r_dims = [3, 3]
        e_dims = [2, 2]
        obs = [[1, 2], [1, 2]]
        struct_schur = SchurStructure(r_dims, e_dims, obs)

        # Dense R
        B_dense = fill(5.0, 6, 6)
        E_data_d = fill(3.0, 8)
        C_data_d = fill(2.0, 24)
        H_dense = SchurBlockHessian(B_dense, E_data_d, C_data_d, struct_schur)
        BlockLinearSystems.zero!(H_dense)
        @test all(iszero, H_dense.R)
        @test all(iszero, H_dense.E_data)
        @test all(iszero, H_dense.C_data)

        # Sparse R
        pattern = sparse([true false; false true])
        B_sbls = SparseBlockLinearSystem{Float64}(pattern, [3, 3], [3, 3])
        fill!(B_sbls.data, 7.0)
        E_data_s = fill(4.0, 8)
        C_data_s = fill(1.0, 24)
        H_sparse = SchurBlockHessian(B_sbls, E_data_s, C_data_s, struct_schur)
        BlockLinearSystems.zero!(H_sparse)
        @test all(iszero, H_sparse.R.data)
        @test all(iszero, H_sparse.E_data)
        @test all(iszero, H_sparse.C_data)
    end
end
