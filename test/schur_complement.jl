using Test, BlockLinearSystems, LinearAlgebra, Random, SparseArrays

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
    # A zero eliminated block is positive semi-definite: its pseudo-inverse is zero (improvements.md item 42)
    H0 = SchurBlockHessian{Float64, Matrix{Float64}}(st)
    @test schur_complement!(S, g, H0, b) && iszero(S) && g == b[r]
    # An indefinite one: false
    Hi = SchurBlockHessian{Float64, Matrix{Float64}}(st)
    Ai = copy(A)
    Ai[rng_of(3), rng_of(3)] = -A[rng_of(3), rng_of(3)]
    for k in 1:5, l in k:5
        (k == l || shares(k, l)) && addblock!(Hi, k, l, Ai, rng_of(k), rng_of(l))
    end
    @test !schur_complement!(S, g, Hi, b)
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
    # An indefinite block: false, nothing written
    S0, g0 = copy(S), copy(g)
    @test !reduce_block!(S, g, -E, C, be, cols, ws3)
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

# reduce_block! into a sparse reduced system (improvements.md item 41): the same values as into a dense one, in the
# stored entries of a pattern that holds the upper triangle of every reduced block (and others, which are not written)
@testset "reduce_block!: sparse target, $T" for T in (Float64, Float32)
    rng = MersenneTwister(9)
    nr = 12
    blocks = [(d, cols) for d in (1, 3, 8, 9) for cols in ([1, 2, 3, 7, 8, 12], [2, 4, 9], [3, 4, 7], Int[])]
    # The pattern: every pair of the blocks' entries, both triangles, plus the diagonal and an entry no block touches
    P = falses(nr, nr)
    for (_, cols) in blocks
        P[cols, cols] .= true
    end
    P[diagind(P)] .= true
    P[5, 11] = true
    I_, J_ = Tuple.(findall(P)) |> x -> (first.(x), last.(x))
    Ss = sparse(I_, J_, zeros(T, length(I_)), nr, nr)
    Sd, gd, gs = zeros(T, nr, nr), zeros(nr), zeros(nr)
    for (d, cols) in blocks
        J = randn(rng, T, d + 4, d)
        E, C, be = J' * J, randn(rng, T, d, length(cols)), randn(rng, d)
        ws = reduce_block_workspace(T, d, nr)
        @test reduce_block!(Sd, gd, E, C, be, cols, ws)
        @test reduce_block!(Ss, gs, E, C, be, cols, ws)
        S1, g1 = copy(Ss), zeros(nr)
        @test (@allocated reduce_block!(S1, g1, E, C, be, cols, ws)) == 0
    end
    # The same arithmetic, so the same values, in the upper triangle only
    @test Matrix(Ss) == triu(Sd)
    @test gs == gd
    # One pattern, values of its own
    S2 = SparseMatrixCSC(nr, nr, Ss.colptr, Ss.rowval, zeros(T, nnz(Ss)))
    J = randn(rng, T, 7, 3)
    ws = reduce_block_workspace(T, 3, nr)
    @test reduce_block!(S2, zeros(nr), J' * J, randn(rng, T, 3, 3), randn(rng, 3), [2, 4, 9], ws)
    @test Matrix(Ss) == triu(Sd)
    @test count(!iszero, nonzeros(S2)) == 6
    # An indefinite block: false, nothing written
    S0, g0 = copy(Ss), copy(gs)
    @test !reduce_block!(Ss, gs, -(J' * J), randn(rng, T, 3, 2), randn(rng, 3), [2, 4], ws)
    @test Ss == S0 && gs == g0
    # An entry missing from the pattern
    @test_throws ArgumentError reduce_block!(Ss, gs, J' * J, randn(rng, T, 3, 2), randn(rng, 3), [10, 11], ws)
    @test_throws ArgumentError reduce_block!(Ss, gs, J' * J, randn(rng, T, 3, 3), randn(rng, 3), [5, 6, 11], ws)
end

# reduce_block! into the pattern build_schur_pattern lays out for a structure, against schur_complement!
@testset "reduce_block!: sparse target on the Schur pattern" begin
    rng = MersenneTwister(10)
    sizes = [2, 3, 3, 3, 2]
    eliminated = [false, false, true, true, true]
    rows = [[1, 3], [2, 3], [1, 2, 4], [2, 5], [1, 5]]
    st = SchurStructure(sizes, rows; eliminated)
    nr = sum(sizes[.!eliminated])
    S = copy(build_schur_pattern(st).S_sparse)
    Sd, g, gd = zeros(nr, nr), zeros(nr), zeros(nr)
    bs = blocksizes(st)
    off = cumsum([0; bs])
    ws = reduce_block_workspace(Float64, 3, nr)
    for e in nretained(st) + 1:nblocks(st)
        # The retained blocks that share a row block with eliminated block e, in layout numbers
        lay = invperm(blockorder(st))
        coupled = sort([lay[i] for r in rows if blockorder(st)[e] in r for i in r if !eliminated[i]])
        cols = reduce(vcat, [collect(off[r] + 1:off[r + 1]) for r in coupled])
        J = randn(rng, 5, bs[e])
        E, C, be = J' * J, randn(rng, bs[e], length(cols)), randn(rng, bs[e])
        @test reduce_block!(S, g, E, C, be, cols, ws)
        @test reduce_block!(Sd, gd, E, C, be, cols, ws)
    end
    @test Matrix(S) == triu(Sd)
    @test g == gd
end

# reduce_block_qr! (the Jacobian form): blocks of rows reduced one at a time into a running triangular factor, against the
# Schur complement and reduced gradient of the whole Jacobian
@testset "reduce_block_qr!, $T, nr = $nr" for T in (Float64, Float32), nr in (1, 5, 40)
    rng = MersenneTwister(9)
    ws, ws2 = reduce_block_qr_workspace(T, nr), reduce_block_qr_workspace(T, nr)
    R, q = fill(T(NaN), nr + 1, nr), fill(NaN, nr + 1)
    R2, q2 = copy(R), copy(q)
    alloc(ws, E, C, r, cols) = @allocated reduce_block_qr!(ws, E, C, r, cols)
    S, g, rss = zeros(nr, nr), zeros(nr), 0.0
    nblk = 30
    for b in 1:nblk
        d = (0, 1, 3, 9)[mod1(b, 4)]
        M = b == 7 ? 150 : d + rand(rng, 0:6)   # one block longer than the buffer
        cols = b == 5 ? Int[] : randperm(rng, nr)[1:rand(rng, 1:nr)]   # in any order
        E, C, r = randn(rng, T, M, d), randn(rng, T, M, length(cols)), randn(rng, M)
        P = Matrix{Float64}(I, M, M)
        E64, C64 = Float64.(E), Float64.(C)
        d > 0 && (P -= E64 * pinv(E64))
        S[cols, cols] += C64' * P * C64
        g[cols] += C64' * P * r
        rss += r' * P * r
        into = isodd(b) ? ws : ws2   # two workspaces, joined below
        @test reduce_block_qr!(into, E, C, r, cols)
    end
    reduced_factor!(R2, q2, ws2)
    @test reduce_block_qr!(ws, zeros(T, nr + 1, 0), R2, q2, 1:nr)
    reduced_factor!(R, q, ws)
    tol = 1000 * eps(T)
    @test istriu(R)
    @test norm(Float64.(R)' * R - S) <= tol * norm(S)
    @test norm(Float64.(R)' * q - g) <= tol * sqrt(tr(S)) * sqrt(rss)
    @test norm(q) ≈ sqrt(rss) rtol=tol
    # Reading it changes nothing
    @test reduced_factor!(similar(R), similar(q), ws) == R
    # Again after zero!, and no allocation
    zero!(ws)
    @test all(iszero, reduced_factor!(R, q, ws)) && all(iszero, q)
    E, C, r, cols = randn(rng, T, 150, 2), randn(rng, T, 150, nr), randn(rng, 150), collect(1:nr)
    alloc(ws, E, C, r, cols)
    @test alloc(ws, randn(rng, T, 150, 2), C, r, cols) == 0
    @test (@allocated reduced_factor!(R, q, ws)) == 0
    # Rank deficient (a zero column, then repeated ones), and fewer rows than dimensions: reduced by the pseudo-inverse (improvements.md
    # item 42), the directions of squared singular value at most singular_tol(T) times the largest dropped. (A block whose
    # least singular value is merely small, above the strict QR's test of M eps relative, is reduced by that QR, as
    # before: rows of a well-conditioned table are exact enough to keep it.)
    rtol = sqrt(BlockLinearSystems.singular_tol(T))
    for (M, d, rank) in ((4, 2, 1), (4, 5, 4), (6, 3, 0), (10, 6, 3), (8, 8, 7), (2, 5, 2), (3, 1, 0), (9, 7, 2))
        zero!(ws)
        base = randn(rng, T, M, max(rank, 1))
        E = rank == 0 ? zeros(T, M, d) : base[:, mod1.(1:d, rank)]
        d >= 2 && (E[:, 2] .= 0)   # so that the strict QR stops there, whatever the rounding on the repeated columns
        C, r = randn(rng, T, M, nr), randn(rng, M)
        E64, C64 = Float64.(E), Float64.(C)
        P = I - E64 * pinv(E64; rtol)
        S, g, rss = C64' * P * C64, C64' * P * r, r' * P * r
        @test reduce_block_qr!(ws, E, C, r, cols)
        reduced_factor!(R, q, ws)
        R64 = Float64.(R)
        # The projection is only as accurate as the kept directions are conditioned
        sv = filter(>(rtol * maximum(svdvals(E64); init = 0.0)), svdvals(E64))
        tolk = tol * (isempty(sv) ? 1.0 : first(sv) / last(sv))
        @test norm(R64' * R64 - S) <= tolk * norm(C64)^2
        @test norm(R64' * q - g) <= tolk * norm(C64) * norm(r)
        @test abs(norm(q)^2 - rss) <= tolk * norm(r)^2
    end
    # No rows at all: nothing to add
    zero!(ws)
    @test reduce_block_qr!(ws, zeros(T, 0, 2), zeros(T, 0, nr), zeros(0), cols)
    @test all(iszero, reduced_factor!(R, q, ws))
    # No allocation once the scratch has grown to the block's size
    E = randn(rng, T, 12, 9)
    E[:, 9] .= E[:, 1]
    alloc(ws, copy(E), randn(rng, T, 12, nr), randn(rng, 12), cols)
    @test alloc(ws, copy(E), randn(rng, T, 12, nr), randn(rng, 12), cols) == 0
    # Refused: not finite; nothing is added
    before = copy(reduced_factor!(R, q, ws))
    C, r = randn(rng, T, 4, nr), randn(rng, 4)
    @test !reduce_block_qr!(ws, fill(T(Inf), 4, 1), copy(C), copy(r), cols)
    @test !reduce_block_qr!(ws, T[1 0; 0 NaN; 0 0; 0 0], copy(C), copy(r), cols)
    @test reduced_factor!(R, q, ws) == before
    @test_throws DimensionMismatch reduce_block_qr!(ws, zeros(T, 4, 1), zeros(T, 3, nr), zeros(4), cols)
    @test_throws BoundsError reduce_block_qr!(ws, randn(rng, T, 4, 1), zeros(T, 4, 1), zeros(4), [nr + 1])
    @test_throws DimensionMismatch reduced_factor!(zeros(T, nr, nr), zeros(nr), ws)
end
@test_throws ArgumentError reduce_block_qr_workspace(Float64, 0)
