# The inverse of an eliminated block that fails the Cholesky test of `inv_sym_block` (kernels.jl) but is positive
# semi-definite to tolerance (improvements.md item 42). Such a block is singular, or nearly: under a Gauss-Newton Hessian
# a near-null direction of an eliminated block couples to the retained variables only as much as its eigenvalue allows,
# so the Schur complement stays bounded, and the inverse below gives it. An indefinite block still fails, so that negative
# curvature is not hidden from the iterator.
#
# The rule: the eigen-decomposition H = V diag(σ) Vᵀ; fail if min σ < -τ max σ or a σ is not finite; otherwise the
# pseudo-inverse, dropping each σ ≤ τ max σ (a zero block inverts to zero). τ is `singular_tol(T)`, the tolerance of the
# Cholesky test, which every block that reaches here fails: its least pivot², relative to its diagonal, bounds
# min σ / max σ from above. Under a Gauss-Newton block the pseudo-inverse gives the λ → 0 limit of the damped Schur
# complement, and the back-substitution the least-norm step, with no move along the undetermined directions.
#
# A smooth floor, σ ← max(σ, τ max σ), was measured against it (2026-12-13) and not kept: the floored inverse has entries
# of order 1 / (τ max σ), and forming W = E⁻¹C and CᵀW with them leaves a rounding error of about eps / τ (1e-6 to 1e-5
# relative) in the reduced system, against 1e-16 to 1e-14 for the pseudo-inverse, on rank-deficient blocks of sizes 2 to
# 10 (rank d - 1 and d - 2).

# The most sweeps of the Jacobi iteration. A sweep converges quadratically once the off-diagonal is small; at sizes up to
# 8 a handful suffice, and the cap only stops a matrix that is not finite.
const JACOBI_SWEEPS = 32

# Cyclic Jacobi eigen-decomposition of the symmetric d × d matrix in `A` (both triangles read and written): on return the
# diagonal of `A` holds the eigenvalues and the columns of `V` the eigenvectors. Jacobi, not LAPACK or a closed form,
# because its stopping test, relative to the diagonal, gives the small eigenvalues of a positive semi-definite matrix to
# high relative accuracy, which is what the test against τ max σ needs; and it allocates nothing at any size.
@inline function jacobi_eigen!(A::AbstractMatrix{T}, V::AbstractMatrix{T}, d::Int) where T
    @inbounds for j in 1:d, i in 1:d
        V[i, j] = ifelse(i == j, one(T), zero(T))
    end
    @inbounds for _ in 1:JACOBI_SWEEPS
        rotated = false
        for q in 2:d, p in 1:q - 1
            apq = A[p, q]
            app = A[p, p]
            aqq = A[q, q]
            # Not for a NaN either, so a matrix that is not finite stops at once
            abs(apq) > eps(T) * sqrt(abs(app * aqq)) || continue
            rotated = true
            theta = (aqq - app) / (2 * apq)
            t = (theta >= 0 ? one(T) : -one(T)) / (abs(theta) + hypot(theta, one(T)))
            c = inv(sqrt(t * t + one(T)))
            s = t * c
            for k in 1:d
                akp = A[k, p]
                akq = A[k, q]
                A[k, p] = c * akp - s * akq
                A[k, q] = s * akp + c * akq
            end
            for k in 1:d
                apk = A[p, k]
                aqk = A[q, k]
                A[p, k] = c * apk - s * aqk
                A[q, k] = s * apk + c * aqk
            end
            A[p, q] = zero(T)
            A[q, p] = zero(T)
            for k in 1:d
                vkp = V[k, p]
                vkq = V[k, q]
                V[k, p] = c * vkp - s * vkq
                V[k, q] = s * vkp + c * vkq
            end
        end
        rotated || break
    end
    return nothing
end

# The eigen-decomposition of the symmetric block in `A` (d × d, both triangles), and the test of the rule above. On
# success the diagonal of `A` holds the inverted eigenvalues (zero for those dropped), and the inverse is `psd_inverse_entry`.
@inline function psd_inverse!(A::AbstractMatrix{T}, V::AbstractMatrix{T}, d::Int) where T
    jacobi_eigen!(A, V, d)
    smax = smin = @inbounds A[1, 1]
    @inbounds for i in 2:d
        smax = max(smax, A[i, i])
        smin = min(smin, A[i, i])
    end
    (isfinite(smax) && isfinite(smin) && smin >= -singular_tol(T) * smax) || return false
    lo = singular_tol(T) * smax
    @inbounds for i in 1:d
        A[i, i] = A[i, i] > lo ? inv(A[i, i]) : zero(T)
    end
    return true
end

# Entry (i, j) of the inverse, after `psd_inverse!`
@inline function psd_inverse_entry(A::AbstractMatrix{T}, V::AbstractMatrix{T}, i::Int, j::Int, d::Int) where T
    acc = zero(T)
    @inbounds for k in 1:d
        acc += A[k, k] * (V[i, k] * V[j, k])   # exactly symmetric in i and j
    end
    return acc
end

# The fallback for the static sizes, its result in registers. The eigen-decomposition works in `scratch` (at least D × 3D:
# the block, its eigenvectors and its inverse side by side), not in MMatrix storage, which Julia 1.10, and later versions
# under coverage, put on the heap. Not inlined: the fast path stays as small as it was.
@noinline function inv_psd_block(H::SMatrix{D, D, T}, scratch::AbstractMatrix{T}) where {D, T}
    A = view(scratch, 1:D, 1:D)
    V = view(scratch, 1:D, D + 1:2D)
    Hinv = view(scratch, 1:D, 2D + 1:3D)
    @inbounds for j in 1:D, i in 1:D
        A[i, j] = H[i, j]
    end
    psd_inverse!(A, V, D) || return (invH = zeros(SMatrix{D, D, T, D * D}), success = false)
    @inbounds for j in 1:D, i in 1:D
        Hinv[i, j] = psd_inverse_entry(A, V, i, j, D)
    end
    return (invH = SMatrix{D, D, T, D * D}(Hinv), success = true)
end

# The kernels' two inverters, tried in turn, with the same signature: `inv_sym_block` (which needs no scratch) and the
# pseudo-inverse of the damped block `H + lambda * diag(scale)`. The inverter is a type parameter of the kernels, so their
# code for `inv_sym_block` is what it was before the fallback was added.
@inline inv_sym_block(H::SMatrix{P, P, T}, lambda::T, scale::SVector{P, T}, ::AbstractMatrix) where {P, T} =
    inv_sym_block(H, lambda, scale)
@inline inv_psd_damped(H::SMatrix{P, P, T}, lambda::T, scale::SVector{P, T}, scratch::AbstractMatrix{T}) where {P, T} =
    inv_psd_block(H + lambda * SMatrix{P, P, T}(Diagonal(scale)), scratch)
