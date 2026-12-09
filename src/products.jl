# Block products of a SparseBlockLinearSystem: `y = α A x + β y` (mulblocks!) and `y = α Aᵀ u + β y` (multrsp!), the
# kernels of iterative solvers, and their public face, LinearAlgebra.mul! on the system and on the wrapper that
# `adjoint` and `transpose` return. The products are of the stored blocks. They follow the system's plan
# (product_plan.jl): each side of it is a list of chunks, each chunk writes only its own entries of `y`, setting them
# to `β y` first and then adding its blocks' products.
#
# Each block product is computed in `promote_type(T, eltype(x))` and stored in `y`'s element type.

# The run-time loop: one loop nest over a block of R × C entries with run-time sizes (BM1's well-written loop).
struct LoopForm end

# y[yo:] += α B x[xo:], B the R × C block at data[s:]. Below 8 rows, a dot product along each row (accumulated in a
# register); from 8 rows, four columns per pass over y.
@inline function blk_mul!(::LoopForm, ::Type{Tc}, α::Tc, y, yo::Int, data, s::Int, x, xo::Int, R, C) where Tc
    r0, c0 = dimval(R), dimval(C)
    if r0 < 8
        @inbounds for r in 0:r0 - 1
            acc = zero(Tc)
            for c in 0:c0 - 1
                acc = muladd(Tc(data[s + c * r0 + r]), Tc(x[xo + c]), acc)
            end
            y[yo + r] += α * acc
        end
        return nothing
    end
    c = 0
    @inbounds while c + 3 < c0
        x0, x1, x2, x3 = α * Tc(x[xo + c]), α * Tc(x[xo + c + 1]), α * Tc(x[xo + c + 2]), α * Tc(x[xo + c + 3])
        b0 = s + c * r0; b1 = b0 + r0; b2 = b1 + r0; b3 = b2 + r0
        @simd for r in 0:r0 - 1
            y[yo + r] = muladd(Tc(data[b3 + r]), x3, muladd(Tc(data[b2 + r]), x2, muladd(Tc(data[b1 + r]), x1, muladd(Tc(data[b0 + r]), x0, y[yo + r]))))
        end
        c += 4
    end
    @inbounds while c < c0
        xc = α * Tc(x[xo + c])
        b = s + c * r0
        @simd for r in 0:r0 - 1
            y[yo + r] = muladd(Tc(data[b + r]), xc, y[yo + r])
        end
        c += 1
    end
    return nothing
end

# y[yo:] += α Bᵀ u[uo:], B the R × C block at data[s:]: four column dots per pass (u read once), @simd over rows.
@inline function blk_tmul!(::LoopForm, ::Type{Tc}, α::Tc, y, yo::Int, data, s::Int, u, uo::Int, R, C) where Tc
    r0, c0 = dimval(R), dimval(C)
    c = 0
    @inbounds while c + 3 < c0
        b0 = s + c * r0; b1 = b0 + r0; b2 = b1 + r0; b3 = b2 + r0
        a0 = a1 = a2 = a3 = zero(Tc)
        @simd for r in 0:r0 - 1
            ur = Tc(u[uo + r])
            a0 = muladd(Tc(data[b0 + r]), ur, a0); a1 = muladd(Tc(data[b1 + r]), ur, a1)
            a2 = muladd(Tc(data[b2 + r]), ur, a2); a3 = muladd(Tc(data[b3 + r]), ur, a3)
        end
        y[yo + c] += α * a0; y[yo + c + 1] += α * a1; y[yo + c + 2] += α * a2; y[yo + c + 3] += α * a3
        c += 4
    end
    @inbounds while c < c0
        b = s + c * r0
        acc = zero(Tc)
        @simd for r in 0:r0 - 1
            acc = muladd(Tc(data[b + r]), Tc(u[uo + r]), acc)
        end
        y[yo + c] += α * acc
        c += 1
    end
    return nothing
end

# The sides of the plan, built on first use
function rows_side(A::SparseBlockLinearSystem)
    side = A.plan.rows
    side === nothing || return side
    it = A.indicestransposed
    return A.plan.rows = build_product_side(A.rowblocksizes, A.columnblocksizes, it.colptr, it.rowval, A.nchunks)
end
function cols_side(A::SparseBlockLinearSystem)
    side = A.plan.cols
    side === nothing || return side
    ix = A.indices
    return A.plan.cols = build_product_side(A.columnblocksizes, A.rowblocksizes, ix.colptr, ix.rowval, A.nchunks)
end

# y[rng] = β y[rng]; with β == 0, zero without reading y (so that a NaN in y is overwritten)
function prescale!(y::AbstractVector, rng::UnitRange{Int}, β::Number)
    if iszero(β)
        @inbounds for i in rng
            y[i] = zero(eltype(y))
        end
    elseif !isone(β)
        @inbounds for i in rng
            y[i] = β * y[i]
        end
    end
    return nothing
end

# The entries of the output that a chunk of `side` writes
@inline chunk_range(side::ProductSide, chunk::ProductChunk) =
    @inbounds side.starts[first(chunk.blocks)]:side.starts[last(chunk.blocks) + 1] - 1

# The run-time item `blocks` (row blocks) of `A x`
function loop_mul!(y, A::SparseBlockLinearSystem, x, side::ProductSide, blocks::UnitRange{Int}, α::Tc) where Tc
    it = A.indicestransposed
    ptr, idx, nz = it.colptr, it.rowval, it.nzval
    rb, cb, data = A.rowblocksizes, A.columnblocksizes, A.data
    @inbounds for i in blocks
        R, yo = rb[i], side.starts[i]
        for k in ptr[i]:ptr[i + 1] - 1
            j = idx[k]
            blk_mul!(LoopForm(), Tc, α, y, yo, data, nz[k], x, side.otherstarts[j], R, cb[j])
        end
    end
    return nothing
end

# The run-time item `blocks` (column blocks) of `Aᵀ u`
function loop_tmul!(y, A::SparseBlockLinearSystem, u, side::ProductSide, blocks::UnitRange{Int}, α::Tc) where Tc
    ix = A.indices
    ptr, idx, nz = ix.colptr, ix.rowval, ix.nzval
    rb, cb, data = A.rowblocksizes, A.columnblocksizes, A.data
    @inbounds for j in blocks
        C, yo = cb[j], side.starts[j]
        for k in ptr[j]:ptr[j + 1] - 1
            i = idx[k]
            blk_tmul!(LoopForm(), Tc, α, y, yo, data, nz[k], u, side.otherstarts[i], rb[i], C)
        end
    end
    return nothing
end

function mul_chunk!(y, A::SparseBlockLinearSystem, x, side::ProductSide, chunk::ProductChunk, α::Tc, β::Number, skip::Bool) where Tc
    prescale!(y, chunk_range(side, chunk), β)
    skip && return nothing
    for blocks in chunk.loops
        loop_mul!(y, A, x, side, blocks, α)
    end
    return nothing
end

function tmul_chunk!(y, A::SparseBlockLinearSystem, u, side::ProductSide, chunk::ProductChunk, α::Tc, β::Number, skip::Bool) where Tc
    prescale!(y, chunk_range(side, chunk), β)
    skip && return nothing
    for blocks in chunk.loops
        loop_tmul!(y, A, u, side, blocks, α)
    end
    return nothing
end

# mulblocks!(y, A, x, α, β) -> y: y = α A x + β y, of the stored blocks of A. `y` must not alias `x`.
function mulblocks!(y::AbstractVector, A::SparseBlockLinearSystem{T}, x::AbstractVector, α::Number, β::Number) where T
    length(y) == A.m || throw(DimensionMismatch("y has length $(length(y)), expected $(A.m)"))
    length(x) == A.n || throw(DimensionMismatch("x has length $(length(x)), expected $(A.n)"))
    Base.require_one_based_indexing(y, x)
    side = rows_side(A)
    Tc = promote_type(T, eltype(x))
    αc, skip = convert(Tc, α), iszero(α)
    for chunk in side.chunks
        mul_chunk!(y, A, x, side, chunk, αc, β, skip)
    end
    return y
end

# multrsp!(y, A, u, α, β) -> y: y = α Aᵀ u + β y, of the stored blocks of A. `y` must not alias `u`.
function multrsp!(y::AbstractVector, A::SparseBlockLinearSystem{T}, u::AbstractVector, α::Number, β::Number) where T
    length(y) == A.n || throw(DimensionMismatch("y has length $(length(y)), expected $(A.n)"))
    length(u) == A.m || throw(DimensionMismatch("u has length $(length(u)), expected $(A.m)"))
    Base.require_one_based_indexing(y, u)
    side = cols_side(A)
    Tc = promote_type(T, eltype(u))
    αc, skip = convert(Tc, α), iszero(α)
    for chunk in side.chunks
        tmul_chunk!(y, A, u, side, chunk, αc, β, skip)
    end
    return y
end

# The transpose (and adjoint: the entries are real) of a system, for its products
struct TransposedBlockSystem{T, S <: SparseBlockLinearSystem{T}}
    parent::S
end

Base.adjoint(A::SparseBlockLinearSystem{<:Real}) = TransposedBlockSystem(A)
Base.transpose(A::SparseBlockLinearSystem{<:Real}) = TransposedBlockSystem(A)
Base.adjoint(W::TransposedBlockSystem) = W.parent
Base.transpose(W::TransposedBlockSystem) = W.parent
Base.size(W::TransposedBlockSystem) = (W.parent.n, W.parent.m)
Base.size(W::TransposedBlockSystem, dim) = dim == 1 ? W.parent.n : (dim == 2 ? W.parent.m : 1)
Base.eltype(::TransposedBlockSystem{T}) where T = T

LinearAlgebra.mul!(y::AbstractVector, A::SparseBlockLinearSystem{<:Real}, x::AbstractVector) = mulblocks!(y, A, x, true, false)
LinearAlgebra.mul!(y::AbstractVector, A::SparseBlockLinearSystem{<:Real}, x::AbstractVector, α::Number, β::Number) =
    mulblocks!(y, A, x, α, β)
LinearAlgebra.mul!(y::AbstractVector, W::TransposedBlockSystem, u::AbstractVector) = multrsp!(y, W.parent, u, true, false)
LinearAlgebra.mul!(y::AbstractVector, W::TransposedBlockSystem, u::AbstractVector, α::Number, β::Number) =
    multrsp!(y, W.parent, u, α, β)
