# The Jacobian form of `reduce_block!` (schur_reduction.jl): one eliminated block at a time, its rows reduced by QR as soon
# as they are assembled, and what is left of them folded into a running triangular factor. Nothing is kept per
# eliminated block, and no normal equations are formed.
#
# The rows left after a block's QR are rows of the reduced Jacobian J̃. They are collected in a buffer of K rows, and each
# full buffer B is folded into R by a QR of [R; B] (LAPACK `tpqrt`, which uses that R is triangular: 2 K nr² operations).
# The residual column is carried apart in Float64, to which the T reflectors are applied in Float64, as in qr_reduction.jl.
mutable struct ReduceBlockQRWorkspace{T}
    R::Matrix{T}         # the running factor, nr × nr: its upper triangle (the lower one is never written or read)
    q::Vector{Float64}   # the first nr entries of Qᵀr̃
    rss::Float64         # the sum of squares of the others
    B::Matrix{T}         # K × nr: the rows not folded yet, zero beyond `rows`
    qB::Vector{Float64}  # their residuals
    rows::Int
    V::Matrix{T}         # LAPACK's: the block reflectors' triangular factors (nb × nr) and the work array
    work::Vector{T}
    F::Matrix{T}         # the scratch of a rank-deficient block (`reduce_rank_deficient!`): d × (2d + 1), grown on demand
    Fr::Vector{Float64}  # and its residuals, d
end

const TPQRT_BLOCK = 16       # the block size of `tpqrt`: 16 was faster than 32 at nr = 120 and 300 (M1 Pro, 2026-12-12)
const REDUCE_QR_MINROWS = 64 # the least number of buffered rows, so that a small R is not refactored at every block

for (T, tpqrt) in ((Float64, :dtpqrt_), (Float32, :stpqrt_))
    @eval function tpqrt!(R::Matrix{$T}, B::Matrix{$T}, k::Int, V::Matrix{$T}, work::Vector{$T})
        n, nb = size(R, 1), size(V, 1)
        info = Ref{LinearAlgebra.BlasInt}()
        ccall((LinearAlgebra.BLAS.@blasfunc($tpqrt), LinearAlgebra.BLAS.libblastrampoline), Cvoid,
              (Ref{LinearAlgebra.BlasInt}, Ref{LinearAlgebra.BlasInt}, Ref{LinearAlgebra.BlasInt}, Ref{LinearAlgebra.BlasInt},
               Ptr{$T}, Ref{LinearAlgebra.BlasInt}, Ptr{$T}, Ref{LinearAlgebra.BlasInt},
               Ptr{$T}, Ref{LinearAlgebra.BlasInt}, Ptr{$T}, Ref{LinearAlgebra.BlasInt}),
              k, n, 0, nb, R, n, B, size(B, 1), V, nb, work, info)
        LinearAlgebra.LAPACK.chkargsok(info[])
        return nothing
    end
end

"""
    reduce_block_qr_workspace(T, nr)

The workspace of [`reduce_block_qr!`](@ref) for a reduced system of `nr` retained entries, in element type `T` (`Float64`
or `Float32`): the running triangular factor, zero, and a buffer of `max(nr, $REDUCE_QR_MINROWS)` rows. Its size depends on
`nr` only. [`zero!`](@ref) starts it again.
"""
function reduce_block_qr_workspace(::Type{T}, nr::Integer) where T
    nr >= 1 || throw(ArgumentError("nr is $nr; the reduced system needs at least one retained entry"))
    K = max(Int(nr), REDUCE_QR_MINROWS)
    nb = min(Int(nr), TPQRT_BLOCK)
    return ReduceBlockQRWorkspace{T}(zeros(T, nr, nr), zeros(nr), 0.0, zeros(T, K, nr), zeros(K), 0, zeros(T, nb, nr), zeros(T, nb * nr), zeros(T, 0, 0), zeros(0))
end

function zero!(ws::ReduceBlockQRWorkspace{T}) where T
    fill!(ws.R, zero(T))
    fill!(ws.q, 0.0)
    ws.rss = 0.0
    fill!(ws.B, zero(T))
    ws.rows = 0
    return ws
end

"""
    reduce_block_qr!(workspace, E, C, r, cols) -> Bool

Reduce one eliminated block, given by its rows of the Jacobian, into the workspace's running factor, undamped: the
Jacobian form of [`reduce_block!`](@ref). `E` (`M × d`) holds the block's rows in its own columns, `C` (`M × m`) in those
of the `m` retained entries `cols` (distinct, in any order) and `r` (`M`) their residuals; all three are overwritten. A QR
of `E` is applied to `C` and `r`; the last `M - d` rows are then rows of the reduced Jacobian `J̃` (whose `J̃ᵀJ̃` is the
Schur complement), which are folded into the triangular factor of those of every block so far: `J̃` is not kept, and `J̃ᵀJ̃`
is not formed. [`reduced_factor!`](@ref) reads the result. Rows that touch no eliminated block are added with `d = 0`.

A block that is numerically rank deficient (`M < d` included) is reduced by its pseudo-inverse, as `reduce_block!` reduces
a singular positive semi-definite block: the directions of `E` whose squared singular value is at most `singular_tol(T)`
times the largest are dropped, so the reduced rows are those of `(I - P)C`, `P` the projection onto the range of `E`
less them. Returns `false`, and adds nothing, if the block is not finite. It allocates nothing, but for the first
rank-deficient block of each new largest size, when the workspace's scratch grows. The folding calls LAPACK, on the calling thread's behalf: for use on several threads at once, each
with a workspace of its own, BLAS is best set to one thread.
"""
function reduce_block_qr!(ws::ReduceBlockQRWorkspace{T}, E::AbstractMatrix{T}, C::AbstractMatrix{T}, r::AbstractVector{Float64},
        cols::AbstractVector{<:Integer}) where T
    M, d = size(E)
    m = length(cols)
    (size(C) == (M, m) && length(r) == M) ||
        throw(DimensionMismatch("E is $(size(E)), C $(size(C)), r $(length(r)) and cols $m: expected M × d, M × m, M and m"))
    all(c -> 1 <= c <= size(ws.R, 1), cols) || throw(BoundsError(ws.q, cols))
    k = triangularize_block!(E, C, r)
    rk = d
    if k != 0
        rk = reduce_rank_deficient!(ws, E, C, r, k)
        rk < 0 && return false
    end
    if m == 0
        @inbounds for i in rk + 1:M
            ws.rss += abs2(r[i])
        end
        return true
    end
    i0 = rk
    @inbounds while i0 < M
        n = min(size(ws.B, 1) - ws.rows, M - i0)
        for j in 1:m
            c = cols[j]
            @simd ivdep for i in 1:n
                ws.B[ws.rows + i, c] = C[i0 + i, j]
            end  # COV_EXCL_LINE (the end of a @simd loop is never counted)
        end
        for i in 1:n
            ws.qB[ws.rows + i] = r[i0 + i]
        end
        ws.rows += n
        i0 += n
        ws.rows == size(ws.B, 1) && fold_rows!(ws)
    end
    return true
end

# Householder QR of E, applied to C and, in Float64, to r; E is left as R above its diagonal (on it too) and the
# reflectors below. Returns 0, or the first column that is not
# finite or that depends numerically on those before it (the test of `qr_table!`), 1 if M < d: columns before it are
# reduced, it and those after it are not.
function triangularize_block!(E::AbstractMatrix{T}, C::AbstractMatrix{T}, r::AbstractVector{Float64}) where T
    M, d = size(E)
    M >= d || return 1
    tol = M * eps(T)
    @inbounds for k in 1:d
        s_top = zero(T)
        for i in 1:k - 1
            s_top += abs2(E[i, k])
        end
        s_sub = zero(T)
        @simd for i in k:M
            s_sub += abs2(E[i, k])
        end  # COV_EXCL_LINE (the end of a @simd loop is never counted)
        nrm = sqrt(s_sub)
        a = E[k, k]
        beta = a >= zero(T) ? -nrm : nrm
        (isfinite(beta) && abs(beta) > tol * sqrt(s_top + s_sub)) || return k
        scale = inv(a - beta)
        @simd ivdep for i in k + 1:M
            E[i, k] *= scale
        end  # COV_EXCL_LINE (the end of a @simd loop is never counted)
        tau = (beta - a) / beta
        E[k, k] = beta   # R's diagonal, for `reduce_rank_deficient!`
        for j in k + 1:d
            reflect!(E, j, E, k, tau, M)
        end
        for j in axes(C, 2)
            reflect!(C, j, E, k, tau, M)
        end
        s = r[k]
        for i in k + 1:M
            s += E[i, k] * r[i]
        end
        s *= tau
        r[k] -= s
        for i in k + 1:M
            r[i] -= s * E[i, k]
        end
    end
    return 0
end

# The rank-deficient block, which `triangularize_block!` stopped at column k0 (improvements.md item 42). The Householder
# QR goes on from k0 with no test, to p = min(M, d) columns, leaving the block's rows as [R; 0] with R p × d. The top p
# rows are then rotated by the eigenvectors U of R Rᵀ (whose eigenvalues are the squared singular values of E, those of
# the Gauss-Newton block EᵀE): the rotated rows UᵀR are orthogonal, their norms the singular values. Those kept by the
# rule of `psd_inverse!` (σ² > singular_tol(T) max σ²) go first; the others, with rows p + 1:M, are the reduced rows, their
# part in E dropped. Returns their first row less one (the number kept), or -1 if the block is not finite. Called only
# once the strict QR has failed, and apart from it, so that the code of the strict QR, and its results, are unchanged.
@noinline function reduce_rank_deficient!(ws::ReduceBlockQRWorkspace{T}, E::AbstractMatrix{T}, C::AbstractMatrix{T},
        r::AbstractVector{Float64}, k0::Int) where T
    M, d = size(E)
    p = min(M, d)
    @inbounds for k in k0:p
        s_sub = zero(T)
        for i in k:M
            s_sub += abs2(E[i, k])
        end
        nrm = sqrt(s_sub)
        isfinite(nrm) || return -1
        a = E[k, k]
        beta = a >= zero(T) ? -nrm : nrm
        if iszero(beta)   # a zero column: no reflector, and the column is zero already
            continue
        end
        scale = inv(a - beta)
        for i in k + 1:M
            E[i, k] *= scale
        end
        tau = (beta - a) / beta
        E[k, k] = beta
        for j in k + 1:d
            reflect!(E, j, E, k, tau, M)
        end
        for j in axes(C, 2)
            reflect!(C, j, E, k, tau, M)
        end
        s = r[k]
        for i in k + 1:M
            s += E[i, k] * r[i]
        end
        s *= tau
        r[k] -= s
        for i in k + 1:M
            r[i] -= s * E[i, k]
        end
    end
    p == 0 && return 0
    if size(ws.F, 1) < p
        ws.F = zeros(T, p, 2p + 1)
        ws.Fr = zeros(p)
    end
    F = ws.F
    G = view(F, 1:p, 1:p)
    U = view(F, 1:p, p + 1:2p)
    t = view(F, 1:p, 2p + 1)
    # G = R Rᵀ, R the upper trapezoid of E's top p rows (the reflectors below its diagonal are not part of it)
    @inbounds for l in 1:p, i in 1:l
        s = zero(T)
        for j in l:d
            s += E[i, j] * E[l, j]
        end
        G[i, l] = s
        G[l, i] = s
    end
    jacobi_eigen!(G, U, p)
    smax = zero(T)
    @inbounds for i in 1:p
        isfinite(G[i, i]) || return -1   # COV_EXCL_LINE (only if a finite R's squares overflow)
        smax = max(smax, G[i, i])
    end
    lo = singular_tol(T) * smax
    # Rotate the top p rows of C and r by Uᵀ, kept rows first; E is not needed again
    rk = 0
    @inbounds for i in 1:p
        rk += G[i, i] > lo
    end
    @inbounds for j in axes(C, 2)
        for i in 1:p
            s = zero(T)
            for l in 1:p
                s += U[l, i] * C[l, j]
            end
            t[i] = s
        end
        place_rotated!(view(C, :, j), t, G, lo, p)
    end
    tr = ws.Fr
    @inbounds for i in 1:p
        s = 0.0
        for l in 1:p
            s += U[l, i] * r[l]
        end
        tr[i] = s
    end
    place_rotated!(r, tr, G, lo, p)
    return rk
end
# The rotated rows t[1:p] written back to y[1:p], those kept (eigenvalue G[i, i] > lo) first, each group in order
@inline function place_rotated!(y::AbstractVector, t::AbstractVector, G::AbstractMatrix, lo, p::Int)
    n = 0
    @inbounds for i in 1:p
        if G[i, i] > lo
            n += 1
            y[n] = t[i]
        end
    end
    @inbounds for i in 1:p
        if !(G[i, i] > lo)
            n += 1
            y[n] = t[i]
        end
    end
    return nothing
end
# Column j of Y less its part along the reflector v = [1; V[k+1:M, k]]
@inline function reflect!(Y, j::Int, V, k::Int, tau, M::Int)
    @inbounds begin
        s = Y[k, j]
        @simd for i in k + 1:M
            s += V[i, k] * Y[i, j]
        end  # COV_EXCL_LINE (the end of a @simd loop is never counted)
        s *= tau
        Y[k, j] -= s
        @simd ivdep for i in k + 1:M
            Y[i, j] -= s * V[i, k]
        end  # COV_EXCL_LINE (the end of a @simd loop is never counted)
    end
    return nothing
end

# The buffered rows folded into R and q: the QR of [R; B]. Reflector j is [eⱼ; B[:, j]] after LAPACK, its factor the
# diagonal entry of its block's triangular factor.
function fold_rows!(ws::ReduceBlockQRWorkspace{T}) where T
    k = ws.rows
    k == 0 && return ws
    B, q, qB, V = ws.B, ws.q, ws.qB, ws.V
    tpqrt!(ws.R, B, k, V, ws.work)
    nb = size(V, 1)
    @inbounds for j in axes(B, 2)
        tau = V[(j - 1) % nb + 1, j]
        s = q[j]
        @simd for i in 1:k
            s += B[i, j] * qB[i]
        end  # COV_EXCL_LINE (the end of a @simd loop is never counted)
        s *= tau
        q[j] -= s
        @simd ivdep for i in 1:k
            qB[i] -= s * B[i, j]
        end  # COV_EXCL_LINE (the end of a @simd loop is never counted)
    end
    @inbounds for i in 1:k
        ws.rss += abs2(qB[i])
    end
    fill!(B, zero(T))
    ws.rows = 0
    return ws
end

"""
    reduced_factor!(R, q, workspace) -> R

Write what [`reduce_block_qr!`](@ref) has accumulated: `R` (`(nr + 1) × nr`) the triangular factor of the reduced Jacobian
`J̃`, its lower part and last row zero, and `q` (`nr + 1`) the first `nr` entries of `Qᵀr̃`, then the norm of the rest. So
`RᵀR = J̃ᵀJ̃`, `Rᵀq = J̃ᵀr̃` and `‖q‖ = ‖r̃‖`: the least-squares problem in the retained variables is that of `J̃` and `r̃`,
damped or not. The workspace keeps its state, and more blocks can be added. To join the workspaces of several threads,
add one's `R` and `q` to another with `reduce_block_qr!`, as rows that touch no eliminated block.
"""
function reduced_factor!(R::AbstractMatrix{T}, q::AbstractVector{Float64}, ws::ReduceBlockQRWorkspace{T}) where T
    nr = size(ws.R, 1)
    (size(R) == (nr + 1, nr) && length(q) == nr + 1) ||
        throw(DimensionMismatch("R is $(size(R)) and q has length $(length(q)); expected $((nr + 1, nr)) and $(nr + 1)"))
    fold_rows!(ws)
    @inbounds for j in 1:nr
        for i in 1:j
            R[i, j] = ws.R[i, j]
        end
        for i in j + 1:nr + 1
            R[i, j] = zero(T)
        end
        q[j] = ws.q[j]
    end
    @inbounds q[nr + 1] = sqrt(ws.rss)
    return R
end
