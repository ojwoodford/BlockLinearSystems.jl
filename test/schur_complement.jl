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
