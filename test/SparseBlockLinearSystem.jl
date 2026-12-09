using Test, LinearAlgebra, SparseArrays, StaticArrays, Static, HybridArrays
using BlockLinearSystems
using BlockLinearSystems: blockdata, eachstoredblock, symmetrifysparse, validblock   # internal names
# Helper to verify zero allocations in inner block accumulation
function test_block_alloc(b)
    val = @SMatrix [1.0 2.0; 3.0 4.0; 5.0 6.0]
    block(b, 2, 1, static(3), static(2)) .+= val
    return nothing
end

@testset "SparseBlockLinearSystem" begin
    # Construct a test matrix
    out = [0. 0  0  0  0  10;
           0  0  0  0  0  11;
           0  0  0  0  0  12;
           1  4  0  0  0  0 ;
           2  5  0  0  0  0 ;
           3  6  0  0  0  0 ;
           0  0  7  8  9  13;
           0  0  0  0  0  0 ]

    # 1. Construct using TransposedPattern
    pattern_t = sparse([0 0 1; 1 0 0; 0 1 1; 0 0 0]' .> 0)
    b = SparseBlockLinearSystem{Float64}(TransposedPattern(pattern_t), [3, 3, 1, 1], [2, 3, 1])
    block(b, 2, 1) .= reshape(1.:6., (3, 2))
    block(b, 3, 2, 1, 3) .= SMatrix{1, 3, Float64, 3}(7:9)
    block(b, 1, 3, static(3), static(1)) .= [10.; 11; 12]
    block(b, 3, 3) .= 13.

    # A pattern of the wrong size: the message states the size the check requires, in the orientation given (AB6)
    @test_throws DimensionMismatch("Size of sparsity pattern must match block dimensions: expected (3, 4), got (4, 3)") SparseBlockLinearSystem{Float64}(TransposedPattern(sparse(pattern_t')), [3, 3, 1, 1], [2, 3, 1])
    @test_throws DimensionMismatch("Size of sparsity pattern must match block dimensions: expected (3, 4), got (4, 3)") SparseBlockLinearSystem{Float64}(sparse(pattern_t'), [3, 3, 1, 1], [2, 3, 1]; transposed=true)
    @test_throws DimensionMismatch("Size of sparsity pattern must match block dimensions: expected (4, 3), got (3, 4)") SparseBlockLinearSystem{Float64}(pattern_t, [3, 3, 1, 1], [2, 3, 1])

    # 2. Construct using standard (natural orientation) pattern
    pattern_natural = sparse(pattern_t')
    b_nat = SparseBlockLinearSystem{Float64}(pattern_natural, [3, 3, 1, 1], [2, 3, 1])
    block(b_nat, 2, 1) .= reshape(1.:6., (3, 2))
    block(b_nat, 3, 2, 1, 3) .= SMatrix{1, 3, Float64, 3}(7:9)
    block(b_nat, 1, 3, static(3), static(1)) .= [10.; 11; 12]
    block(b_nat, 3, 3) .= 13.
    @test Matrix(b_nat) == out

    # 3. Construct using block coordinates [(row, col), ...]
    coords = [(2, 1), (3, 2), (1, 3), (3, 3)]
    b_coords = SparseBlockLinearSystem{Float64}(coords, [3, 3, 1, 1], [2, 3, 1])
    block(b_coords, 2, 1) .= reshape(1.:6., (3, 2))
    block(b_coords, 3, 2, 1, 3) .= SMatrix{1, 3, Float64, 3}(7:9)
    block(b_coords, 1, 3, static(3), static(1)) .= [10.; 11; 12]
    block(b_coords, 3, 3) .= 13.
    @test Matrix(b_coords) == out

    # HybridArray block views (StaticInt row / Integer col and Integer row / StaticInt col)
    hb1 = block(b, 2, 1, static(3), 2)
    @test hb1 isa HybridArray
    @test hb1 == reshape(1.:6., (3, 2))
    hb2 = block(b, 2, 1, 3, static(2))
    @test hb2 isa HybridArray
    @test hb2 == reshape(1.:6., (3, 2))

    # Interface checks
    @test eltype(b) == Float64
    @test size(b) == (8, 6)
    @test size(b, 1) == 8
    @test size(b, 2) == 6
    @test size(b, 3) == 1
    @test length(b) == 48
    @test nnz(b) == 13
    @test validblock(b, 2, 1)
    @test !validblock(b, 1, 2)
    @test !validblock(b, 10, 10)

    # Accessors
    @test blocksizes(b, 1) == [3, 3, 1, 1]
    @test blocksizes(b, 2) == [2, 3, 1]
    @test blocksizes(b) == ([3, 3, 1, 1], [2, 3, 1])
    @test nblocks(b, 1) == 4
    @test nblocks(b, 2) == 3
    @test nblocks(b) == (4, 3)
    @test blockdata(b) === b.data

    # eachstoredblock iterator
    stored_coords = [(r, c) for (r, c, B) in eachstoredblock(b)]
    @test (2, 1) in stored_coords
    @test (3, 2) in stored_coords
    @test (1, 3) in stored_coords
    @test (3, 3) in stored_coords
    @test length(stored_coords) == 4

    m = Matrix(b)
    @test typeof(m) == Matrix{Float64}
    @test size(m) == (8, 6)
    @test m == out

    s = sparse(b)
    @test issparse(s)
    @test typeof(s) == SparseMatrixCSC{Float64, Int64}
    @test size(s) == (8, 6)
    @test nnz(s) == 13
    @test Matrix(s) == out

    # Internal eager index checks
    @test all(b.indices.nzval .!= 0)
    @test b.indices == b.indicestransposed'

    # copy_structure and zero!
    b_copy = copy_structure(b)
    @test size(b_copy) == size(b)
    @test all(iszero, b_copy.data)
    block(b_copy, 2, 1) .= 1.0
    zero!(b_copy)
    @test all(iszero, b_copy.data)

    # Direct data constructor
    b_direct = SparseBlockLinearSystem{Float64}(copy(b.data), b.indices, b.indicestransposed, b.rowblocksizes, b.columnblocksizes, b.m, b.n)
    @test Matrix(b_direct) == out
    # A5: m and n must be the sums of the row and column block sizes, in both forms of the data constructor
    for (m, n) in ((b.m + 1, b.n), (b.m, b.n - 1))
        err = try SparseBlockLinearSystem{Float64}(copy(b.data), b.indices, b.indicestransposed, b.rowblocksizes, b.columnblocksizes, m, n); nothing catch e e end
        @test err isa DimensionMismatch && occursin("block sizes", err.msg)
        err = try SparseBlockLinearSystem{Float64}(copy(b.data), b.indices, b.indicestransposed, collect(b.rowblocksizes), collect(b.columnblocksizes), m, n); nothing catch e e end
        @test err isa DimensionMismatch && occursin("block sizes", err.msg)
    end

    # Bounds & dimension checks
    @test_throws BoundsError block(b, 10, 1)
    @test_throws BoundsError block(b, 1, 10)
    @test_throws ArgumentError block(b, 1, 2) # structurally zero
    @test_throws DimensionMismatch block(b, 2, 1, static(2), static(2)) # expected 3x2
    @test_throws DimensionMismatch block(b, 2, 1, 3, 3) # expected 3x2

    # Allocation test: @inbounds block accumulation should have zero allocations
    test_block_alloc(b) # warmup
    @test (@allocated test_block_alloc(b)) == 0

    # Block dimensions limit (> 65535)
    @test_throws ArgumentError SparseBlockLinearSystem{Float64}(sparse([true;;]), [65536], [65536])

    # Symmetric lower-triangular BSM tests
    out2 = [0  0  0   0   0   0 ;
            0  0  0   0   0   0 ;
            1  4  7   8   9   0 ;
            2  5  8   10  11  0 ;
            3  6  9   11  12  0 ;
            0  0  13  14  15  16]
    outsym = max.(out2, out2')

    bs = SparseBlockLinearSystem{Int64}(TransposedPattern(sparse([0 0 0; 1 1 0; 0 1 1]' .> 0)), [2, 3, 1], [2, 3, 1])
    block(bs, 2, 1) .= reshape(1:6, (3, 2))
    block(bs, 3, 2, 1, 3) .= SVector{3, Int64}(13:15)'
    block(bs, 2, 2, 3, 3) .= [7 8 9; 8 10 11; 9 11 12]
    block(bs, 3, 3) .= 16

    @test eltype(bs) == Int64
    @test size(bs) == (6, 6)
    @test length(bs) == 36
    @test nnz(bs) == 19

    m2 = Matrix(bs)
    @test typeof(m2) == Matrix{Int64}
    @test size(m2) == (6, 6)
    @test m2 == out2

    s2 = sparse(bs)
    @test issparse(s2)
    @test typeof(s2) == SparseMatrixCSC{Int64, Int64}
    @test size(s2) == (6, 6)
    @test nnz(s2) == 19
    @test Matrix(s2) == out2

    m3 = symmetrifyfull(bs)
    @test typeof(m3) == Matrix{Int64}
    @test size(m3) == (6, 6)
    @test m3 == outsym

    # symmetrifyfull! with subset of blocks
    sub_mat = zeros(Int64, 4, 4)
    symmetrifyfull!(sub_mat, bs, [2, 3])
    @test sub_mat == outsym[3:6, 3:6]
    sub_mat1 = zeros(Int64, 2, 2)
    symmetrifyfull!(sub_mat1, bs, [1])
    @test sub_mat1 == outsym[1:2, 1:2]
    # symmetrifyfull! with AbstractMatrix target (e.g. SubArray)
    full_dest = zeros(Int64, 8, 8)
    dest_view = view(full_dest, 1:6, 1:6)
    @test dest_view isa AbstractMatrix
    symmetrifyfull!(dest_view, bs)
    @test dest_view == outsym
    # BitVector mask for blocks
    sub_mat_bv = zeros(Int64, 4, 4)
    symmetrifyfull!(sub_mat_bv, bs, BitVector([false, true, true]))
    @test sub_mat_bv == outsym[3:6, 3:6]
    # Empty blocks subset
    empty_mat = zeros(Int64, 0, 0)
    symmetrifyfull!(empty_mat, bs, Int[])
    @test isempty(empty_mat)
    @test_throws DimensionMismatch symmetrifyfull!(zeros(Int64, 3, 3), bs, [2, 3])
    @test_throws BoundsError symmetrifyfull!(zeros(Int64, 2, 2), bs, [10])
    # A repeated block is an error that names it; a list in any order gives the permuted principal submatrix (AB9)
    @test_throws ArgumentError("Block 2 is listed more than once") symmetrifyfull!(zeros(Int64, 7, 7), bs, [2, 3, 2])
    @test_throws ArgumentError("Block 1 is listed more than once") symmetrifyfull!(zeros(Int64, 4, 4), bs, [1, 1])
    scalar = (1:2, 3:5, 6:6)   # the scalar indices of blocks 1, 2 and 3
    for order in ([3, 1], [2, 1], [3, 2, 1], [2, 3, 1], [1, 3])
        idx = reduce(vcat, collect.(scalar[order]))
        sub = zeros(Int64, length(idx), length(idx))
        symmetrifyfull!(sub, bs, order)
        @test sub == outsym[idx, idx]
    end

    # Val static sizing
    @test block(bs, 2, 2, Val(3), Val(3)) isa SizedMatrix{3, 3}
    @test block(bs, 2, 1, Val(3), 2) isa HybridArray
    @test block(bs, 2, 1, 3, Val(2)) isa HybridArray

    s3 = symmetrifysparse(bs)
    @test issparse(s3)
    @test typeof(s3) == SparseMatrixCSC{Int64, Int64}
    @test size(s3) == (6, 6)
    @test nnz(s3) == 28
    @test Matrix(s3) == outsym

    # sparse_with_map & zero-allocation copyto! (symmetric)
    csc_sym, map_sym = sparse_with_map(bs; symmetric=true)
    @test csc_sym == s3
    @test length(map_sym) == nnz(s3)
    # Test in-place update after modifying bs
    block(bs, 2, 1) .+= 5
    copyto!(csc_sym, bs, map_sym)
    @test csc_sym == symmetrifysparse(bs)
    # Verify 0 allocations on copyto!
    copyto!(csc_sym, bs, map_sym) # warmup
    @test (@allocated copyto!(csc_sym, bs, map_sym)) == 0

    # sparse_with_map & zero-allocation copyto! (non-symmetric)
    csc_asym, map_asym = sparse_with_map(b; symmetric=false)
    @test csc_asym == sparse(b)
    copyto!(csc_asym, b, map_asym) # warmup
    @test (@allocated copyto!(csc_asym, b, map_asym)) == 0

    # uniformscaling! on symmetric BSM with full diagonal blocks
    bs_diag = SparseBlockLinearSystem{Float64}(TransposedPattern(sparse([1 0; 1 1]' .> 0)), [2, 2])
    block(bs_diag, 1, 1) .= [1.0 0.0; 0.0 2.0]
    block(bs_diag, 2, 1) .= [0.5 0.0; 0.0 0.5]
    block(bs_diag, 2, 2) .= [3.0 0.0; 0.0 4.0]
    uniformscaling!(bs_diag, 10.0)
    @test diag(Matrix(bs_diag)) == [11.0, 12.0, 13.0, 14.0]

    # uniformscaling! error on non-square or missing diagonal
    bs_rect = SparseBlockLinearSystem{Float64}(TransposedPattern(sparse([true;;])), [2], [3])
    @test_throws ArgumentError uniformscaling!(bs_rect, 1.0)
    bs_nodiag = SparseBlockLinearSystem{Float64}(TransposedPattern(sparse([false true; true false])), [2, 2])
    @test_throws ArgumentError uniformscaling!(bs_nodiag, 1.0)

    # Constructors with vector block sizes and direct low-level constructors
    sp_mat = sparse([1 0; 0 1])
    sbls_vec_sq = SparseBlockLinearSystem{Float64}(4, sp_mat, [2, 2])
    @test sbls_vec_sq.rowblocksizes isa BlockRLE
    @test sbls_vec_sq.columnblocksizes isa BlockRLE
    sbls_vec_rect = SparseBlockLinearSystem{Float64}(5, sp_mat, [2, 2], [3, 1])
    @test sbls_vec_rect.rowblocksizes !== sbls_vec_rect.columnblocksizes

    rbs_sq = [2, 2]
    sbls_raw_sq = SparseBlockLinearSystem{Float64}(bs_diag.data, bs_diag.indices, bs_diag.indicestransposed, rbs_sq, rbs_sq, 4, 4)
    @test sbls_raw_sq.rowblocksizes === sbls_raw_sq.columnblocksizes
    sbls_raw_rect = SparseBlockLinearSystem{Float64}(bs_diag.data, bs_diag.indices, bs_diag.indicestransposed, [2, 2], [3, 1], 4, 4)
    @test sbls_raw_rect.rowblocksizes !== sbls_raw_rect.columnblocksizes
end

@testset "Threading keywords and the product plan (block products S1)" begin
    rs, cs = [2, 3, 1], [3, 1]
    coords = [(1, 1), (2, 1), (2, 2), (3, 2)]
    S = SparseBlockLinearSystem{Float64}(coords, rs, cs)
    sparsity = sparse([c[1] for c in coords], [c[2] for c in coords], true, 3, 2)
    # Every constructor takes the keywords, and stores them (each its own plan)
    makes = (
        kw -> SparseBlockLinearSystem{Float64}(sparsity, rs, cs; kw...),
        kw -> SparseBlockLinearSystem{Float64}(sparse(sparsity'), rs, cs; transposed=true, kw...),
        kw -> SparseBlockLinearSystem{Float64}(TransposedPattern(sparse(sparsity')), rs, cs; kw...),
        kw -> SparseBlockLinearSystem{Float64}(coords, rs, cs; kw...),
        kw -> SparseBlockLinearSystem{Float64}(length(S.data), S.indicestransposed, rs, cs; kw...),
        kw -> SparseBlockLinearSystem{Float64}(length(S.data), S.indicestransposed, BlockRLE(rs), BlockRLE(cs); kw...),
        kw -> SparseBlockLinearSystem{Float64}(copy(S.data), S.indices, S.indicestransposed, rs, cs, 6, 4; kw...),
        kw -> SparseBlockLinearSystem{Float64}(copy(S.data), S.indices, S.indicestransposed, BlockRLE(rs), BlockRLE(cs), 6, 4; kw...),
    )
    plans = Any[]
    for make in makes
        A = make((;))
        @test A.nchunks == 1 && A.min_work == BlockLinearSystems.PRODUCT_MIN_WORK == 3600
        @test A.plan isa BlockLinearSystems.ProductPlan
        @test A.indicestransposed == S.indicestransposed && length(A.data) == length(S.data)
        B = make((nchunks=3, min_work=0))
        @test B.nchunks === 3 && B.min_work === 0
        B = make((nchunks=Int32(2), min_work=UInt(7)))
        @test B.nchunks === 2 && B.min_work === 7
        @test_throws ArgumentError("nchunks must be at least 1, got 0") make((nchunks=0,))
        @test_throws ArgumentError("min_work must be non-negative, got -1") make((min_work=-1,))
        push!(plans, A.plan)
    end
    @test allunique(map(objectid, plans))
    # copy_structure shares the plan (===) and keeps the keywords; a copy of a copy too
    A = SparseBlockLinearSystem{Float32}(coords, rs, cs; nchunks=4, min_work=10)
    A.data .= 1
    C = copy_structure(A)
    @test C isa SparseBlockLinearSystem{Float32}
    @test C.plan === A.plan && copy_structure(C).plan === A.plan
    @test C.nchunks == 4 && C.min_work == 10
    @test C.indices === A.indices && C.indicestransposed === A.indicestransposed
    @test C.data !== A.data && all(iszero, C.data)
end
