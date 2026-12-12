using Test, Random, LinearAlgebra
using BlockLinearSystems
using BlockLinearSystems: use_threads, gram_diagonal_blocks!   # internal names
using Polyester   # the products thread only with Polyester loaded
include("fixtures/load.jl")
using Main.ProductFixtures, Main.AllocFixtures

# The block products of a SparseBlockLinearSystem built with one chunk per thread and `min_work = 0`, so that on 4
# threads they thread. Run on 1 and on 4 threads.

# The same system with other threading keywords, on the same data
rethread(A; kw...) = SparseBlockLinearSystem{eltype(A)}(copy(A.data), A.indices, A.indicestransposed, A.rowblocksizes, A.columnblocksizes, A.m, A.n; kw...)

@testset "Threaded products: $name, $(Threads.nthreads()) threads" for (name, rs, cs, coords) in
        [product_patterns(); [shared_variable_pattern()]]
    nt = Threads.nthreads()
    rng = Xoshiro(21)
    S = random_system(rng, coords, rs, cs)                  # serial: one chunk
    A = rethread(S; nchunks=nt, min_work=0)
    M = Matrix(A)
    m, n = size(A)
    x, u = randn(rng, n), randn(rng, m)
    y0, z0 = randn(rng, m), randn(rng, n)
    for (α, β) in ((true, false), (2.5, 0), (-1, 1), (0.5, -2))
        y, z = mul!(copy(y0), A, x, α, β), mul!(copy(z0), A', u, α, β)
        @test rel_ok(y, α * M * x + β * y0, Float64) && rel_ok(z, α * M' * u + β * z0, Float64)
        @test rel_ok(y, mul!(copy(y0), S, x, α, β), Float64) && rel_ok(z, mul!(copy(z0), S', u, α, β), Float64)
    end
    D = gram_diagonal_blocks!(zeros(sum(abs2, cs)), A)
    @test rel_ok(D, gram_reference(A), Float64) && rel_ok(D, gram_diagonal_blocks!(zeros(length(D)), S), Float64)
    @test threaded_allocs_ok(warm_allocs(alloc_gram, D, A))
    mask = rand(rng, Bool, length(cs))
    @test masked_ok(gram_diagonal_blocks!(fill(NaN, length(D)), A, mask), D, cs, mask)
    @test threaded_allocs_ok(warm_allocs(alloc_gram_mask, D, A, mask))
    for side in (A.plan.rows, A.plan.cols)
        k = length(side.chunks)
        @test 1 <= k <= nt
        # The chunks cover the side's blocks, in order, with no empty chunk
        @test reduce(vcat, [collect(c.blocks) for c in side.chunks]) == 1:length(side.starts) - 1
        # Threaded exactly when there is more than one thread and more than one chunk (min_work = 0)
        @test use_threads(k, length(A.data), A.min_work) == (nt > 1 && k > 1)
        @test !use_threads(k, length(A.data), typemax(Int))
    end
    nt > 1 && length(rs) >= nt && @test length(A.plan.rows.chunks) > 1
    # Warm calls allocate nothing, apart from Julia 1.10's bounded allocation of a threaded call
    @test threaded_allocs_ok(warm_allocs(alloc_mul, zeros(m), A, x))
    @test threaded_allocs_ok(warm_allocs(alloc_mul5, zeros(n), A', u, 0.5, -2))
    # A huge min_work takes the serial path, and agrees
    H = rethread(A; nchunks=nt, min_work=typemax(Int))
    @test rel_ok(mul!(zeros(m), H, x), M * x, Float64)
    @test warm_allocs(alloc_mul, zeros(m), H, x) == 0
    # Aᵀu on the serial path with several chunks: chunk 1 into y, the others into their accumulators, then added
    z0 = randn(rng, n)
    @test rel_ok(mul!(copy(z0), H', u, 0.5, -2), 0.5 * M' * u - 2 * z0, Float64)
    @test warm_allocs(alloc_mul5, zeros(n), H', u, 0.5, -2) == 0
    @test rel_ok(gram_diagonal_blocks!(zeros(length(D)), H), D, Float64)
    @test warm_allocs(alloc_gram, D, H) == 0
end

@testset "Threaded products: more chunks than blocks, $(Threads.nthreads()) threads" begin
    rng = Xoshiro(22)
    A = random_system(rng, [(1, 1), (2, 2), (3, 1), (3, 2)], [2, 3, 1], [4, 2]; nchunks=50, min_work=0)
    M = Matrix(A)
    x, u = randn(rng, 6), randn(rng, 6)
    @test rel_ok(mul!(zeros(6), A, x), M * x, Float64) && rel_ok(mul!(zeros(6), A', u), M' * u, Float64)
    @test rel_ok(gram_diagonal_blocks!(zeros(20), A), gram_reference(A), Float64)
    @test length(A.plan.rows.chunks) <= 3 && length(A.plan.cols.chunks) <= 2
    @test threaded_allocs_ok(warm_allocs(alloc_mul, zeros(6), A', u))
end

@testset "Threaded products: chunks are balanced by stored entries, $(Threads.nthreads()) threads" begin
    rng = Xoshiro(23)
    # Ten row blocks of 1: the first two store a 1 × 100 block, the other eight a 1 × 1 block (208 entries)
    coords = [[(i, 1) for i in 1:2]; [(i, 2) for i in 3:10]]
    for (nchunks, expected) in ((1, [1:10]), (2, [1:1, 2:10]), (4, [1:1, 2:2, 3:10]))
        A = random_system(rng, coords, fill(1, 10), [100, 1]; nchunks, min_work=0)
        x = randn(rng, 101)
        @test rel_ok(mul!(zeros(10), A, x), Matrix(A) * x, Float64)
        @test [c.blocks for c in A.plan.rows.chunks] == expected
    end
end
