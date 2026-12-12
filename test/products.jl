using Test, Random, LinearAlgebra, SparseArrays, Krylov
using BlockLinearSystems
using BlockLinearSystems: mulblocks!, multrsp!, gram_diagonal_blocks!, factor_diagonal_blocks!, solve_diagonal_blocks!, TransposedBlockSystem, ProductPlan, PRODUCT_SHORT_RUN, PRODUCT_STATIC_MAX   # internal names
include("fixtures/load.jl")
using Main.ProductFixtures, Main.AllocFixtures

# The block products y = α A x + β y and y = α Aᵀ u + β y of a SparseBlockLinearSystem, through mul!, against the
# dense reference Matrix(A), on 1 thread (the threaded paths are in products_threaded.jl).

const ALPHA_BETA = ((2.5, 0), (-1, 1), (0.5, -2), (0, 3))

@testset "Products of the stored blocks: $name" for (name, rs, cs, coords) in product_patterns()
    rng = Xoshiro(11)
    A = random_system(rng, coords, rs, cs)
    M = Matrix(A)
    m, n = size(A)
    x, u = randn(rng, n), randn(rng, m)
    @test rel_ok(mul!(zeros(m), A, x), M * x, Float64)
    @test rel_ok(mul!(zeros(n), A', u), M' * u, Float64)
    for (α, β) in ALPHA_BETA
        y0, z0 = randn(rng, m), randn(rng, n)
        @test rel_ok(mul!(copy(y0), A, x, α, β), α * M * x + β * y0, Float64)
        @test rel_ok(mul!(copy(z0), A', u, α, β), α * M' * u + β * z0, Float64)
    end
    # β = 0: y is not read, so a NaN in it is overwritten
    @test rel_ok(mul!(fill(NaN, m), A, x, 2.5, 0), 2.5 * M * x, Float64)
    @test rel_ok(mul!(fill(NaN, n), transpose(A), u, 2.5, 0), 2.5 * M' * u, Float64)
    @test rel_ok(mul!(fill(NaN, m), A, x), M * x, Float64)
    # α = 0: y = β y, A not read
    z0 = randn(rng, n)
    @test mul!(copy(z0), A', u, 0, 2) == 2 * z0 && mul!(fill(NaN, n), A', u, 0, 0) == zeros(n)
    # The returned vector is y, and the internal kernels compute the same
    y = zeros(m)
    @test mul!(y, A, x) === y
    @test mulblocks!(zeros(m), A, x, true, false) == y
    @test multrsp!(zeros(n), A, u, true, false) == mul!(zeros(n), A', u)
    # The block diagonal of AᵀA: each block exactly symmetric
    D = gram_diagonal_blocks!(fill(NaN, sum(abs2, cs)), A)
    @test rel_ok(D, gram_reference(A), Float64)
    o = 0
    for d in cs
        B = reshape(D[o + 1:o + d^2], d, d)
        @test B == B'
        o += d^2
    end
    # With a mask: the selected blocks as without, the others left as they were
    for mask in (rand(rng, Bool, length(cs)), fill(false, length(cs)), fill(true, length(cs)))
        Dm = gram_diagonal_blocks!(fill(NaN, length(D)), A, mask)
        @test masked_ok(Dm, D, cs, mask)
    end
    # Warm products allocate nothing
    @test warm_allocs(alloc_gram, D, A) == 0
    @test warm_allocs(alloc_mul, zeros(m), A, x) == 0
    @test warm_allocs(alloc_mul5, zeros(m), A, x, 0.5, -2) == 0
    @test warm_allocs(alloc_mul, zeros(n), A', u) == 0
    @test warm_allocs(alloc_mul5, zeros(n), A', u, 0.5, -2) == 0
end

# The items of a built side: (number of per-run pairs, blocks covered by run-time items)
side_items(side) = (sum(c -> length(c.pairs), side.chunks), sum(c -> sum(length, c.loops; init=0), side.chunks))

@testset "Products: the plan serves each segment per run or by the run-time loop" begin
    rng = Xoshiro(16)
    pats = Dict(p[1] => p for p in product_patterns())
    sides(name) = (A = random_system(rng, pats[name][4], pats[name][2], pats[name][3]);
                   mul!(zeros(size(A, 1)), A, randn(size(A, 2))); gram_diagonal_blocks!(zeros(sum(abs2, pats[name][3])), A);
                   (A.plan.rows, A.plan.cols))
    # Long runs of sizes up to 32: per run only, static loops included
    for name in ("two sizes in long runs", "Jacobian", "sizes 9 to 32", "columns crossing several row runs")
        for side in sides(name)
            np, nl = side_items(side)
            @test np > 0 && nl == 0
        end
    end
    # Shuffled sizes: runs of about one block, so the run-time loop serves (nearly) everything
    for side in sides("shuffled sizes")
        np, nl = side_items(side)
        @test nl > length(side.starts) ÷ 2
    end
    # A size above 32: every segment has a pair with a size above 32 (row sizes 3, 40; column sizes 33, 2), which
    # sends the whole segment to the run-time loop
    rows, cols = sides("a size above 32")
    @test side_items(rows) == (0, 11) && side_items(cols) == (0, 11)
    @test PRODUCT_STATIC_MAX == 32
    # Exactly PRODUCT_SHORT_RUN stored blocks per pair: per run; one fewer: the run-time loop
    for nb in (PRODUCT_SHORT_RUN, PRODUCT_SHORT_RUN - 1)
        # A run of nb row blocks of 2, each storing one block of a run of column blocks of 3; then a row run of 4
        # with nothing stored (no pairs: per run, with no work)
        rs, cs = [fill(2, nb); fill(4, 2)], fill(3, 6)
        A = random_system(rng, [(i, mod1(i, 6)) for i in 1:nb], rs, cs)
        M = Matrix(A)
        x, u = randn(rng, size(A, 2)), randn(rng, size(A, 1))
        @test rel_ok(mul!(zeros(size(A, 1)), A, x), M * x, Float64)
        @test rel_ok(mul!(zeros(size(A, 2)), A', u), M' * u, Float64)
        np, nl = side_items(A.plan.rows)
        @test (np, nl) == (nb == PRODUCT_SHORT_RUN ? (1, 0) : (0, nb))
        @test A.plan.rows.chunks[1].blocks == 1:nb + 2
    end
end

@testset "Products: a system with no row blocks" begin
    # Aᵀu has no chunk to run (it loops over row blocks): y = β y all the same
    A = SparseBlockLinearSystem{Float64}(Tuple{Int, Int}[], Int[], [2, 3])
    @test size(A) == (0, 5)
    @test mul!(fill(NaN, 5), A', Float64[]) == zeros(5)
    @test mul!(ones(5), A', Float64[], 1, 2) == fill(2.0, 5)
    @test mul!(Float64[], A, randn(5)) == Float64[]
end

@testset "Products: element types and views" begin
    rng = Xoshiro(12)
    _, rs, cs, coords = product_patterns()[2]
    for TA in (Float64, Float32), TV in (Float64, Float32)
        A = random_system(rng, coords, rs, cs; T=TA)
        M = Matrix{promote_type(TA, TV)}(Matrix(A))
        m, n = size(A)
        x, u = randn(rng, TV, n), randn(rng, TV, m)
        Tc = promote_type(TA, TV)
        y, z = mul!(zeros(TV, m), A, x), mul!(zeros(TV, n), A', u)
        @test eltype(y) == TV && eltype(z) == TV
        @test rel_ok(y, M * x, TV) && rel_ok(z, M' * u, TV)
        # Computed in the promoted type: a Float32 system with Float64 vectors is exact to Float64 rounding
        @test rel_ok(mul!(zeros(Float64, m), A, x), M * x, Tc)
        y0 = randn(rng, TV, m)
        @test rel_ok(mul!(copy(y0), A, x, 0.5, -2), 0.5 * M * x - 2 * y0, TV)
        # Contiguous views in and out
        xb, ub, yb, zb = randn(rng, TV, n + 5), randn(rng, TV, m + 5), zeros(TV, m + 7), zeros(TV, n + 7)
        xv, uv, yv, zv = view(xb, 3:n + 2), view(ub, 2:m + 1), view(yb, 4:m + 3), view(zb, 5:n + 4)
        @test mul!(yv, A, xv) === yv && rel_ok(yv, M * xv, TV)
        @test mul!(zv, A', uv) === zv && rel_ok(zv, M' * uv, TV)
        @test all(iszero, yb[[1:3; m + 4:m + 7]]) && all(iszero, zb[[1:4; n + 5:n + 7]])
        @test warm_allocs(alloc_mul, yv, A, xv) == 0
        @test warm_allocs(alloc_mul5, zv, A', uv, 2, 1) == 0
        # Strided views (not contiguous): passed to the kernels as they are, the same values
        xs, us = view(randn(rng, TV, 2n), 1:2:2n), view(randn(rng, TV, 2m), 2:2:2m)
        ys, zs = view(zeros(TV, 2m), 1:2:2m), view(zeros(TV, 2n), 2:2:2n)
        @test mul!(ys, A, xs) === ys && rel_ok(ys, M * xs, TV)
        @test mul!(zs, A', us) === zs && rel_ok(zs, M' * us, TV)
    end
end

@testset "Products: the transpose wrapper" begin
    rng = Xoshiro(13)
    _, rs, cs, coords = product_patterns()[4]
    A = random_system(rng, coords, rs, cs; T=Float32)
    W = A'
    @test W isa TransposedBlockSystem{Float32, typeof(A)}
    @test transpose(A) isa TransposedBlockSystem
    @test (A')' === A && transpose(transpose(A)) === A && transpose(A)' === A && transpose(A')=== A
    @test size(W) == reverse(size(A)) && size(W, 1) == size(A, 2) && size(W, 2) == size(A, 1) && size(W, 3) == 1
    @test eltype(W) == Float32
    u = randn(rng, Float32, size(A, 1))
    @test mul!(zeros(Float32, size(A, 2)), A', u) == mul!(zeros(Float32, size(A, 2)), transpose(A), u)
    # Nothing else: no `*`, no indexing, not an AbstractMatrix
    @test !(A isa AbstractMatrix) && !(W isa AbstractMatrix)
    @test_throws MethodError A * randn(size(A, 2))
    @test_throws MethodError W * u
    @test_throws MethodError W[1, 1]
end

@testset "Products: errors" begin
    A = SparseBlockLinearSystem{Float64}([(1, 1), (2, 2)], [2, 3], [1, 4])
    @test_throws DimensionMismatch("y has length 4, expected 5") mul!(zeros(4), A, zeros(5))
    @test_throws DimensionMismatch("x has length 4, expected 5") mul!(zeros(5), A, zeros(4))
    @test_throws DimensionMismatch("y has length 6, expected 5") mul!(zeros(6), A, zeros(5), 1, 1)
    @test_throws DimensionMismatch("y has length 4, expected 5") mul!(zeros(4), A', zeros(5))
    @test_throws DimensionMismatch("u has length 4, expected 5") mul!(zeros(5), A', zeros(4))
    @test_throws DimensionMismatch("u has length 6, expected 5") mul!(zeros(5), A', zeros(6), 1, 0)
end

@testset "The block diagonal of AᵀA" begin
    rng = Xoshiro(17)
    pats = Dict(p[1] => p for p in product_patterns())
    # A column block with no stored block gives a zero block
    _, rs, cs, coords = pats["a row block and a column block with no stored block"]
    A = random_system(rng, coords, rs, cs)
    D = gram_diagonal_blocks!(fill(NaN, 28), A)
    @test all(iszero, D[13:16]) && all(!iszero, D[1:12]) && rel_ok(D, gram_reference(A), Float64)
    # A Float32 system into a Float64 D: each contribution in Float64, so as accurate as from Float64 data
    _, rs, cs, coords = pats["two sizes in long runs"]
    A32 = random_system(rng, coords, rs, cs; T=Float32)
    D = gram_diagonal_blocks!(zeros(sum(abs2, cs)), A32)
    @test rel_ok(D, gram_reference(A32), Float64)
    @test rel_ok(gram_diagonal_blocks!(zeros(Float32, sum(abs2, cs)), A32), gram_reference(A32), Float32)
    # A contiguous view as D
    Db = fill(-1.0, sum(abs2, cs) + 4)
    Dv = view(Db, 3:length(Db) - 2)
    @test gram_diagonal_blocks!(Dv, A32) === Dv && Dv == D && Db[[1, 2, end - 1, end]] == fill(-1.0, 4)
    @test warm_allocs(alloc_gram, Dv, A32) == 0
    # The block-Jacobi preconditioner: factor_diagonal_blocks! then solve_diagonal_blocks! agree with a dense Cholesky
    # solve of the block diagonal (the Jacobian shape: every block positive definite)
    _, rs, cs, coords = pats["Jacobian"]
    A = random_system(rng, coords, rs, cs)
    D = gram_diagonal_blocks!(zeros(sum(abs2, cs)), A)
    G = Matrix(A)' * Matrix(A)
    Bd = zeros(size(G))
    o = 0
    for d in cs
        Bd[o + 1:o + d, o + 1:o + d] = G[o + 1:o + d, o + 1:o + d]
        o += d
    end
    @test factor_diagonal_blocks!(D, cs)
    v = randn(rng, size(A, 2))
    @test rel_ok(solve_diagonal_blocks!(similar(v), D, cs, v), cholesky(Symmetric(Bd)) \ v, Float64)
    # Errors
    @test_throws DimensionMismatch("D has length 3, expected $(sum(abs2, cs))") gram_diagonal_blocks!(zeros(3), A)
    @test_throws DimensionMismatch("D has length 3, expected $(sum(abs2, cs))") gram_diagonal_blocks!(zeros(3), A, trues(length(cs)))
    @test_throws DimensionMismatch("mask has length 1, expected $(length(cs))") gram_diagonal_blocks!(zeros(sum(abs2, cs)), A, [true])
    # A masked call allocates nothing, and the selected blocks are overwritten, not added to
    mask = isodd.(eachindex(cs))
    Dm = fill(7.0, sum(abs2, cs))
    @test masked_ok(gram_diagonal_blocks!(Dm, A, mask), gram_diagonal_blocks!(zeros(length(Dm)), A), cs, mask, 7.0)
    @test warm_allocs(alloc_gram_mask, Dm, A, mask) == 0
end

@testset "Products: the plan is built once and shared by copies" begin
    rng = Xoshiro(14)
    _, rs, cs, coords = product_patterns()[2]
    # Compile everything on another system of the same type first, so that only the plan allocates
    W = random_system(rng, coords, rs, cs)
    warm_allocs(alloc_mul, zeros(size(W, 1)), W, randn(size(W, 2)))
    warm_allocs(alloc_mul, zeros(size(W, 2)), W', randn(size(W, 1)))
    A = random_system(rng, coords, rs, cs)
    before = copy_structure(A)
    @test A.plan.rows === nothing && A.plan.cols === nothing
    m, n = size(A)
    x, u = randn(rng, n), randn(rng, m)
    @test alloc_mul(zeros(m), A, x) > 0
    @test A.plan.rows !== nothing && A.plan.cols === nothing
    @test alloc_mul(zeros(m), A, x) == 0
    @test alloc_mul(zeros(n), A', u) > 0
    @test A.plan.cols === nothing   # Aᵀu runs on the rows side too; the cols side is the block diagonal's
    @test alloc_mul(zeros(n), A', u) == 0
    after = copy_structure(A)
    for C in (before, after)
        @test C.plan === A.plan
        C.data .= A.data
        @test alloc_mul(zeros(m), C, x) == 0
        @test alloc_mul(zeros(n), C', u) == 0
        @test mul!(zeros(m), C, x) == mul!(zeros(m), A, x)
    end
end

@testset "Products: Krylov's LSMR runs on the system" begin
    rng = Xoshiro(15)
    _, rs, cs, coords = product_patterns()[4]   # the Jacobian shape: tall, full column rank
    A = random_system(rng, coords, rs, cs)
    M = Matrix(A)
    @test rank(M) == size(A, 2)
    b = randn(rng, size(A, 1))
    x, stats = Krylov.lsmr(A, b; atol=1e-14, btol=1e-14)
    @test stats.solved
    # Compared on cost (rules.md 31); the solution to LSMR's own stopping rule, which leaves a relative error of about
    # 6e-7 here whether it runs on A or on Matrix(A)
    xs = M \ b
    @test isapprox(norm(M * x - b)^2, norm(M * xs - b)^2; rtol=1e-12)
    @test isapprox(x, xs; rtol=1e-5)
end
