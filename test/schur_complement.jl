using Test, BlockLinearSystems, LinearAlgebra, Random

# schur_complement! (BlockLinearSystems 0.3.4, for NLLSModel's reduction = :project): the undamped Schur complement of the
# eliminated blocks of a SchurBlockHessian, against the dense formula
@testset "schur_complement!" begin
    rng = MersenneTwister(5)
    # Two retained blocks (2 and 3) and three eliminated (3, 3, 2); eliminated block e couples to the retained ones listed
    sizes = [2, 3, 3, 3, 2]
    eliminated = [false, false, true, true, true]
    rows = [[1, 3], [2, 3], [1, 2, 4], [2, 5], [1, 5]]
    st = SchurStructure(sizes, rows; eliminated)
    H = SchurBlockHessian{Float64, Matrix{Float64}}(st)
    n = sum(sizes)
    # A dense symmetric positive definite matrix in the layout order with the structure's pattern: a sum of JᵀJ over
    # the row blocks, plus the identity
    order = blockorder(st)
    lay = invperm(order)                              # the layout number of each of the caller's blocks
    off = cumsum([0; sizes[order]])
    rng_of(k) = off[k] .+ (1:sizes[order[k]])         # the layout columns of layout block k
    A = Matrix{Float64}(I, n, n)
    for r in rows
        J = zeros(4, n)
        for i in r
            J[:, rng_of(lay[i])] = randn(rng, 4, sizes[i])
        end
        A .+= J' * J
    end
    shares(k, l) = any(r -> order[k] in r && order[l] in r, rows)
    for k in 1:5, l in k:5
        (k == l || shares(k, l)) && addblock!(H, k, l, A, rng_of(k), rng_of(l))
    end
    b = randn(rng, n)
    nr = sum(sizes[.!eliminated])    # the retained dimensions
    S, g = zeros(nr, nr), zeros(nr)
    ws = schur_complement_workspace(H)
    @test schur_complement!(S, g, H, b, ws)
    r, e = 1:nr, nr+1:n
    @test S ≈ A[r, r] - A[r, e] * (A[e, e] \ A[e, r])
    @test S == S'
    @test g ≈ b[r] - A[r, e] * (A[e, e] \ b[e])
    # The workspace given: nothing allocated
    schur_complement!(S, g, H, b, ws)
    @test (@allocated schur_complement!(S, g, H, b, ws)) == 0
    # The default workspace gives the same
    S2, g2 = zeros(nr, nr), zeros(nr)
    @test schur_complement!(S2, g2, H, b) && S2 == S && g2 == g
    # A singular eliminated block: false
    H0 = SchurBlockHessian{Float64, Matrix{Float64}}(st)
    @test !schur_complement!(S, g, H0, b)
    @test_throws DimensionMismatch schur_complement!(zeros(nr + 1, nr + 1), g, H, b)
    @test_throws DimensionMismatch schur_complement!(S, zeros(nr - 1), H, b)
    @test_throws DimensionMismatch schur_complement!(S, g, H, zeros(n + 1))
end

# reduce_block! (BlockLinearSystems 0.3.5, for NLLSModel's immediate reduction): one eliminated block at a time into a
# dense reduced system, against the dense formula
@testset "reduce_block!" begin
    rng = MersenneTwister(7)
    nr, dims = 7, [3, 2, 3, 1]
    ne = sum(dims)
    n = nr + ne
    # Each eliminated block couples to some retained entries only, and not to other eliminated blocks
    eoff = nr .+ cumsum([0; dims])
    couples = [[1, 2, 5], [3, 4], [1, 6, 7], [2]]
    A = Matrix{Float64}(I, n, n)
    for (k, d) in enumerate(dims)
        cols = [couples[k]; eoff[k] .+ (1:d)]
        J = randn(rng, 4, length(cols))
        A[cols, cols] .+= J' * J
    end
    A[1:nr, 1:nr] .+= let J = randn(rng, 9, nr); J' * J end
    b = randn(rng, n)
    S, g = triu(A[1:nr, 1:nr]), b[1:nr]
    ws = reduce_block_workspace(Float64, 1, 1)   # too small: grows
    for (k, d) in enumerate(dims)
        e = eoff[k] .+ (1:d)
        @test reduce_block!(S, g, A[e, e], A[e, couples[k]], b[e], couples[k], ws)
    end
    r, e = 1:nr, nr+1:n
    ref = A[r, r] - A[r, e] * (A[e, e] \ A[e, r])
    @test triu(S) ≈ triu(ref)
    @test g ≈ b[r] - A[r, e] * (A[e, e] \ b[e])
    # The lower triangle is not touched
    @test tril(S, -1) == zeros(nr, nr)
    # Large enough a workspace: nothing allocated
    E, C, be, cols = A[eoff[1] .+ (1:3), eoff[1] .+ (1:3)], A[eoff[1] .+ (1:3), couples[1]], b[eoff[1] .+ (1:3)], couples[1]
    ws3 = reduce_block_workspace(Float64, 3, nr)
    reduce_block!(S, g, E, C, be, cols, ws3)
    @test (@allocated reduce_block!(S, g, E, C, be, cols, ws3)) == 0
    # A singular block: false, nothing written
    S0, g0 = copy(S), copy(g)
    @test !reduce_block!(S, g, zeros(3, 3), C, be, cols, ws3)
    @test S == S0 && g == g0
    @test_throws DimensionMismatch reduce_block!(S, g, E, C, be, [1, 2], ws3)
end

# Blocks at and above D_STATIC (register and LAPACK arithmetic), retained entries in one run, several runs and none
@testset "reduce_block!: sizes and runs, $T" for T in (Float64, Float32)
    rng = MersenneTwister(8)
    nr = 12
    for d in (1, 3, 8, 9, 12), cols in (collect(1:12), [1, 2, 3, 7, 8, 12], [2, 4, 9], Int[])
        J = randn(rng, T, d + 4, d)
        E, C, be = J' * J, randn(rng, T, d, length(cols)), randn(rng, d)
        S, g = zeros(T, nr, nr), zeros(nr)
        ws = reduce_block_workspace(T, d, nr)
        @test reduce_block!(S, g, E, C, be, cols, ws)
        ref = zeros(nr, nr)
        ref[cols, cols] = -Float64.(C)' * (Float64.(E) \ Float64.(C))
        gref = zeros(nr)
        gref[cols] = -Float64.(C)' * (Float64.(E) \ be)
        tol = 100 * d * eps(T) * cond(Float64.(E))
        @test norm(S - triu(ref)) <= tol * norm(ref)
        @test norm(g - gref) <= tol * norm(C) * norm(Float64.(E) \ be)
        @test (@allocated reduce_block!(S, g, E, C, be, cols, ws)) == 0
    end
end
