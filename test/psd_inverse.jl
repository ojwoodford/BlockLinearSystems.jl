using Test, Random, LinearAlgebra, StaticArrays, BlockLinearSystems
using BlockLinearSystems: inv_sym_block, inv_psd_block, singular_tol   # internal names
include("fixtures/load.jl")
using Main.SchurFixtures: schur_solve

# improvements.md item 42: an eliminated block that fails the Cholesky test but is positive semi-definite to tolerance is
# inverted by its pseudo-inverse; an indefinite one still fails; one that passes is inverted as before

# A d × d Gauss-Newton block of rank `rank`, and a coupling and gradient in its range, as from residuals J_p x_p + J_c x_c
function gn_block(rng, ::Type{T}, d, rank, m) where T
    M = d + m + 3
    Jp = randn(rng, M, rank) * randn(rng, rank, d)
    Jc, r = randn(rng, M, m), randn(rng, M)
    return T.(Jp' * Jp), T.(Jp' * Jc), Jp' * r
end

# What the kernels do with an eliminated block: inv_sym_block, and the fallback if that fails
function inv_eliminated_block(H::SMatrix{D, D, T}, lambda::T, scale::SVector{D, T}) where {D, T}
    res = inv_sym_block(H, lambda, scale)
    return res.success ? res : inv_psd_block(H + lambda * SMatrix{D, D, T}(Diagonal(scale)), zeros(T, D, 3D))
end

# The bytes the fallback allocates, after a warm-up
psd_first(H, scratch) = inv_psd_block(H, scratch).invH[1]
psd_allocs(H, scratch) = (psd_first(H, scratch); @allocated psd_first(H, scratch))

@testset "inv_sym_block, then inv_psd_block, $T" for T in (Float64, Float32)
    rng = MersenneTwister(42)
    for D in 1:8
        z = zeros(SVector{D, T})
        # Positive definite: the fallback agrees with inv_sym_block
        for lambda in (zero(T), T(0.1))
            H = SMatrix{D, D, T}(let J = randn(rng, T, D + 2, D); J' * J end)
            scale = SVector{D, T}(abs.(diag(H)))
            res = inv_sym_block(H, lambda, scale)
            @test res.success
            @test inv_psd_block(H + lambda * SMatrix{D, D, T}(Diagonal(scale)), zeros(T, D, 3D)).invH ≈ res.invH rtol = 100 * sqrt(eps(T))
        end
        # Positive semi-definite, of every rank below D: the pseudo-inverse. The eigenvalues kept are well above the
        # threshold (in [0.2, 1]), so that the reference's threshold does not matter
        for rank in 0:D - 1
            Q = qr(randn(rng, D, D)).Q * Matrix(I, D, D)
            E = Q * Diagonal([0.2 .+ 0.8 .* rand(rng, rank); zeros(D - rank)]) * Q'
            H = SMatrix{D, D, T}((E + E') / 2)
            @test !inv_sym_block(H, zero(T), z).success
            res = inv_eliminated_block(H, zero(T), z)
            @test res.success
            ref = pinv(Float64.(H); rtol = sqrt(eps(T)))
            @test norm(res.invH - ref) <= 100 * sqrt(eps(T)) * max(norm(ref), 1)
            @test res.invH == res.invH'
        end
        # A damped block with a zero diagonal entry (Marquardt scaling leaves it undamped): the damped block's pseudo-inverse
        H = SMatrix{D, D, T}(Diagonal([zero(T); ones(T, D - 1)]))
        res = inv_eliminated_block(H, T(0.5), SVector{D, T}(diag(H)))
        @test res.success && res.invH ≈ Diagonal([zero(T); fill(T(2 / 3), D - 1)])
        # Indefinite, negative definite, not finite: false
        neg = SMatrix{D, D, T}(Diagonal([-one(T); ones(T, D - 1)]))
        @test !inv_eliminated_block(neg, zero(T), z).success
        @test !inv_eliminated_block(-SMatrix{D, D, T}(I), zero(T), z).success
        @test !inv_eliminated_block(SMatrix{D, D, T}(fill(T(NaN), D, D)), zero(T), z).success
        @test !inv_eliminated_block(SMatrix{D, D, T}(Diagonal([T(Inf); ones(T, D - 1)])), zero(T), z).success
        # Negative only to within the tolerance of the largest eigenvalue (a rounding error): positive semi-definite. At
        # size 1 there is no larger eigenvalue, and any negative entry fails
        tiny = SMatrix{D, D, T}(Diagonal([-singular_tol(T) / 2; ones(T, D - 1)]))
        @test inv_eliminated_block(tiny, zero(T), z).success == (D > 1)
        # The fallback allocates nothing
        E, _, _ = gn_block(rng, T, D, D - 1, 1)
        @test psd_allocs(SMatrix{D, D, T}((E + E') / 2), zeros(T, D, 3D)) == 0
    end
end

# reduce_block! with a singular block equals the λ → 0 limit of the damped reduction, which (the coupling and gradient
# in the block's range) is the reduction by the pseudo-inverse; at sizes in registers and above D_STATIC
@testset "reduce_block!: singular positive semi-definite blocks, $T" for T in (Float64, Float32)
    rng = MersenneTwister(43)
    nr = 7
    for d in (1, 2, 3, 6, 10), rank in unique(max.(0, (d - 1, d - 2))), cols in (collect(1:nr), [1, 2, 5, 6])
        m = length(cols)
        E, C, be = gn_block(rng, T, d, rank, m)
        E = (E + E') / 2
        S, g = zeros(T, nr, nr), zeros(nr)
        ws = reduce_block_workspace(T, d, nr)
        @test reduce_block!(S, g, E, C, be, cols, ws)
        E64, C64 = Float64.(E), Float64.(C)
        ref, gref = zeros(nr, nr), zeros(nr)
        ref[cols, cols] = -C64' * pinv(E64; rtol = sqrt(eps(T))) * C64
        gref[cols] = -C64' * pinv(E64; rtol = sqrt(eps(T))) * be
        tol = T === Float64 ? 1e-10 : 1e-3
        @test norm(S - triu(ref)) <= tol * max(norm(ref), 1)
        @test norm(g - gref) <= tol * max(norm(gref), 1)
        # The λ → 0 limit of the damped reduction
        if T === Float64
            lim = -C64' * ((E64 + 1e-9 * I) \ C64)
            @test norm(S[cols, cols] - triu(lim)) <= 1e-6 * max(norm(lim), 1)
        end
        S2, g2 = zeros(T, nr, nr), zeros(nr)
        reduce_block!(S2, g2, E, C, be, cols, ws)
        @test (@allocated reduce_block!(S2, g2, E, C, be, cols, ws)) == 0
        # Indefinite: false, nothing written
        S3, g3 = copy(S2), copy(g2)
        @test !reduce_block!(S2, g2, E - T(norm(E) + 1) * I, C, be, cols, ws)
        @test S2 == S3 && g2 == g3
    end
end

# The stored-block reduction (schur_complement!, and through it the Schur systems' solves), with singular positive
# semi-definite eliminated blocks of sizes 2, 3 and 10, in a problem of Gauss-Newton form: the reduced system by the
# pseudo-inverse, and the undamped Schur solve the least-norm solution of the (singular) whole system
@testset "schur_complement! and schur_solve: singular positive semi-definite blocks" begin
    rng = MersenneTwister(44)
    sizes = [3, 2, 2, 3, 10]
    eliminated = [false, false, true, true, true]
    rank = [3, 2, 1, 2, 8]
    rows = [[1, 3], [2, 3], [1, 4], [2, 5], [1, 2, 5]]
    st = SchurStructure(sizes, rows; eliminated)
    order = blockorder(st)
    lay = invperm(order)
    off = cumsum([0; sizes[order]])
    rng_of(k) = off[k] .+ (1:sizes[order[k]])
    n = sum(sizes)
    # Each variable's Jacobian columns are of its rank; every block is in each row block that names it
    basis = [randn(rng, rank[i], sizes[i]) for i in eachindex(sizes)]
    J = zeros(0, n)
    for rb in rows
        Jr = zeros(3 * length(rb) + 8, n)
        for i in rb
            Jr[:, rng_of(lay[i])] = randn(rng, size(Jr, 1), rank[i]) * basis[i]
        end
        J = [J; Jr]
    end
    A = J' * J
    b = J' * randn(rng, size(J, 1))
    H = SchurBlockHessian{Float64, Matrix{Float64}}(st)
    shares(k, l) = any(r -> order[k] in r && order[l] in r, rows)
    for k in 1:5, l in k:5
        (k == l || shares(k, l)) && addblock!(H, k, l, A, rng_of(k), rng_of(l))
    end
    nr = 5
    r, e = 1:nr, nr+1:n
    S, g = zeros(nr, nr), zeros(nr)
    ws = schur_complement_workspace(H)
    @test schur_complement!(S, g, H, b, ws)
    Ep = pinv(A[e, e]; rtol = 1e-10)
    Sref = A[r, r] - A[r, e] * Ep * A[e, r]
    @test norm(S - Sref) <= 1e-9 * norm(Sref)
    @test norm(g - (b[r] - A[r, e] * Ep * b[e])) <= 1e-9 * norm(b)
    @test (@allocated schur_complement!(S, g, H, b, ws)) == 0
    # The undamped solve: the least-norm solution of A x = b (S is positive definite, so the null space of A is that of
    # the eliminated blocks, and the step has no part in it)
    x, ok = schur_solve(H, b, ones(n), 0.0)
    @test ok
    @test norm(x - pinv(A; rtol = 1e-10) * b) <= 1e-8 * norm(x)
end
