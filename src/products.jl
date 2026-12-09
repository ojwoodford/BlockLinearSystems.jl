# Block products of a SparseBlockLinearSystem: `y = α A x + β y` (mulblocks!) and `y = α Aᵀ u + β y` (multrsp!), the
# kernels of iterative solvers, and their public face, LinearAlgebra.mul! on the system and on the wrapper that
# `adjoint` and `transpose` return. The products are of the stored blocks. They follow the system's plan
# (product_plan.jl): each side of it is a list of chunks, each chunk writes only its own entries of `y`, setting them
# to `β y` first and then adding its blocks' products, so the chunks run on threads without races (threaded as the
# elimination's kernels are, threading.jl: more than one chunk, at least `min_work` stored entries, more than one
# thread).
#
# Each block product is computed in `promote_type(T, eltype(x))` and stored in `y`'s element type.

# The forms of a block kernel. `LoopForm`: one loop nest over the block; with `Int` sizes it is the run-time loop
# (BM1's well-written one), with `StaticInt` sizes its trip counts are compile-time constants. `SMatrixForm`: the
# block is loaded into an `SMatrix` (register arithmetic), static sizes only.
struct LoopForm end
struct SMatrixForm end

# The static form of a kernel for an R × C block: an SMatrix up to K entries, the static loop above. BM1's cut-offs
# (improvements.md item 20, measured in Float64): K = 529 for `A x`, 36 for `Aᵀ u`.
const MUL_SMATRIX_MAX = 529
const TMUL_SMATRIX_MAX = 36
@inline kernel_form(::Val{K}, ::StaticInt{R}, ::StaticInt{C}) where {K, R, C} = R * C <= K ? SMatrixForm() : LoopForm()

@inline load_smatrix(::Type{Tc}, data, s::Int, ::StaticInt{R}, ::StaticInt{C}) where {Tc, R, C} =
    SMatrix{R, C, Tc, R * C}(ntuple(k -> Tc(@inbounds(data[s + k - 1])), Val(R * C)))
@inline load_svector(::Type{Tc}, v, o::Int, ::StaticInt{N}) where {Tc, N} =
    SVector{N, Tc}(ntuple(k -> Tc(@inbounds(v[o + k - 1])), Val(N)))
@inline function add_svector!(v, o::Int, w::SVector{N}) where N
    @inbounds for k in 1:N
        v[o + k - 1] += w[k]
    end
    return nothing
end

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

# The scalars a product's per-run kernels read, held in the plan's side (one per compute type `Tc`) because a
# dynamically dispatched call boxes a scalar argument: `α`, and the offsets of `y` and `x` in the arrays the kernels
# index (`kernel_array`). Set by each product before its chunks run, so products on systems that share a plan must
# not run at the same time.
mutable struct ProductCall{Tc}
    α::Tc
    yoff::Int
    xoff::Int
end

function product_call(side::ProductSide, ::Type{Tc}) where Tc
    for c in side.calls
        c isa ProductCall{Tc} && return c
    end
    c = ProductCall{Tc}(zero(Tc), 0, 0)
    push!(side.calls, c)
    return c
end

# The array a per-run kernel indexes for `v`, and the offset of `v` in it: a contiguous view is replaced by its
# parent, because the dynamically dispatched call would box the view. Any other vector is passed as it is.
@inline kernel_array(v::Array) = (v, 0)
@inline kernel_array(v::Base.FastContiguousSubArray{<:Any, 1, <:Array}) = (parent(v), v.offset1)
@inline kernel_array(v::AbstractVector) = (v, 0)

# y[yo:] += α Σₖ Bₖ x[xo(k):] over the stored blocks k1:k2 of one row block, contiguous in `data` from `s`
@inline function mul_segment!(::SMatrixForm, ::Type{Tc}, α::Tc, y, yo, data, s, x, xbase, idx, k1, k2, sR::StaticInt{R}, sC::StaticInt{C}) where {Tc, R, C}
    acc = zero(SVector{R, Tc})
    @inbounds for k in k1:k2
        acc += load_smatrix(Tc, data, s, sR, sC) * load_svector(Tc, x, xbase + idx[k] * C, sC)
        s += R * C
    end
    add_svector!(y, yo, α * acc)
    return nothing
end
@inline function mul_segment!(::LoopForm, ::Type{Tc}, α::Tc, y, yo, data, s, x, xbase, idx, k1, k2, sR::StaticInt{R}, sC::StaticInt{C}) where {Tc, R, C}
    @inbounds for k in k1:k2
        blk_mul!(LoopForm(), Tc, α, y, yo, data, s, x, xbase + idx[k] * C, sR, sC)
        s += R * C
    end
    return nothing
end

# y[yo:] += α Σₖ Bₖᵀ u[uo(k):] over the stored blocks k1:k2 of one column block
@inline function tmul_segment!(::SMatrixForm, ::Type{Tc}, α::Tc, y, yo, data, nz, u, ubase, idx, k1, k2, sR::StaticInt{R}, sC::StaticInt{C}) where {Tc, R, C}
    acc = zero(SVector{C, Tc})
    @inbounds for k in k1:k2
        acc += load_smatrix(Tc, data, nz[k], sR, sC)' * load_svector(Tc, u, ubase + idx[k] * R, sR)
    end
    add_svector!(y, yo, α * acc)
    return nothing
end
@inline function tmul_segment!(::LoopForm, ::Type{Tc}, α::Tc, y, yo, data, nz, u, ubase, idx, k1, k2, sR::StaticInt{R}, sC::StaticInt{C}) where {Tc, R, C}
    @inbounds for k in k1:k2
        blk_tmul!(LoopForm(), Tc, α, y, yo, data, nz[k], u, ubase + idx[k] * R, sR, sC)
    end
    return nothing
end

# The per-run kernels: one dynamically dispatched call per pair, static in the block sizes. Every argument is a heap
# object or a singleton, so the call boxes nothing; the scalars are read from `call`.
# A x: own blocks are row blocks (R rows), the other side's are column blocks (C columns); idx/nz from
# `indicestransposed`, the stored blocks of a row block contiguous in `data`.
@noinline function run_mul!(::Val{R}, ::Val{C}, p::RunPair, call::ProductCall{Tc}, y, data, x, idx, nz) where {R, C, Tc}
    sR, sC = static(R), static(C)
    α, segs = call.α, p.segs
    xbase = call.xoff + p.otherstart0 - p.other0 * C
    @inbounds for q in 1:3:length(segs)
        i, k1, k2 = segs[q], segs[q + 1], segs[q + 2]
        yo = call.yoff + p.ownstart0 + (i - p.own0) * R
        mul_segment!(kernel_form(Val(MUL_SMATRIX_MAX), sR, sC), Tc, α, y, yo, data, nz[k1], x, xbase, idx, k1, k2, sR, sC)
    end
    return nothing
end

# Aᵀ u: own blocks are column blocks (C columns), the other side's are row blocks (R rows); idx/nz from `indices`
@noinline function run_tmul!(::Val{C}, ::Val{R}, p::RunPair, call::ProductCall{Tc}, y, data, u, idx, nz) where {C, R, Tc}
    sR, sC = static(R), static(C)
    α, segs = call.α, p.segs
    ubase = call.xoff + p.otherstart0 - p.other0 * R
    @inbounds for q in 1:3:length(segs)
        j, k1, k2 = segs[q], segs[q + 1], segs[q + 2]
        yo = call.yoff + p.ownstart0 + (j - p.own0) * C
        tmul_segment!(kernel_form(Val(TMUL_SMATRIX_MAX), sR, sC), Tc, α, y, yo, data, nz, u, ubase, idx, k1, k2, sR, sC)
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

# One chunk of `A x`: its rows of y set to β y, then its items added. `yk`, `xk`: the arrays of `kernel_array`.
function mul_chunk!(y, yk, A::SparseBlockLinearSystem, x, xk, side::ProductSide, chunk::ProductChunk, call::ProductCall{Tc}, β::Number, skip::Bool) where Tc
    prescale!(y, chunk_range(side, chunk), β)
    skip && return nothing
    it = A.indicestransposed
    for p in chunk.pairs
        run_mul!(p.vown, p.vother, p, call, yk, A.data, xk, it.rowval, it.nzval)   # dynamic dispatch, once per pair
    end
    for blocks in chunk.loops
        loop_mul!(y, A, x, side, blocks, call.α)
    end
    return nothing
end

# One chunk of `Aᵀ u`: its columns of y set to β y, then its items added
function tmul_chunk!(y, yk, A::SparseBlockLinearSystem, u, uk, side::ProductSide, chunk::ProductChunk, call::ProductCall{Tc}, β::Number, skip::Bool) where Tc
    prescale!(y, chunk_range(side, chunk), β)
    skip && return nothing
    ix = A.indices
    for p in chunk.pairs
        run_tmul!(p.vown, p.vother, p, call, yk, A.data, uk, ix.rowval, ix.nzval)   # dynamic dispatch, once per pair
    end
    for blocks in chunk.loops
        loop_tmul!(y, A, u, side, blocks, call.α)
    end
    return nothing
end

# Set the scalars of a product in its side's holder
function set_call!(side::ProductSide, ::Type{Tc}, α::Number, yoff::Int, xoff::Int) where Tc
    call = product_call(side, Tc)
    call.α, call.yoff, call.xoff = convert(Tc, α), yoff, xoff
    return call
end

# mulblocks!(y, A, x, α, β) -> y: y = α A x + β y, of the stored blocks of A. `y` must not alias `x`.
function mulblocks!(y::AbstractVector, A::SparseBlockLinearSystem{T}, x::AbstractVector, α::Number, β::Number) where T
    length(y) == A.m || throw(DimensionMismatch("y has length $(length(y)), expected $(A.m)"))
    length(x) == A.n || throw(DimensionMismatch("x has length $(length(x)), expected $(A.n)"))
    Base.require_one_based_indexing(y, x)
    side = rows_side(A)
    (yk, yoff), (xk, xoff) = kernel_array(y), kernel_array(x)
    call = set_call!(side, promote_type(T, eltype(x)), α, yoff, xoff)
    skip, chunks = iszero(α), side.chunks
    foreach_index(length(chunks), use_threads(length(chunks), length(A.data), A.min_work)) do c
        @inbounds mul_chunk!(y, yk, A, x, xk, side, chunks[c], call, β, skip)
    end
    return y
end

# multrsp!(y, A, u, α, β) -> y: y = α Aᵀ u + β y, of the stored blocks of A. `y` must not alias `u`.
function multrsp!(y::AbstractVector, A::SparseBlockLinearSystem{T}, u::AbstractVector, α::Number, β::Number) where T
    length(y) == A.n || throw(DimensionMismatch("y has length $(length(y)), expected $(A.n)"))
    length(u) == A.m || throw(DimensionMismatch("u has length $(length(u)), expected $(A.m)"))
    Base.require_one_based_indexing(y, u)
    side = cols_side(A)
    (yk, yoff), (uk, uoff) = kernel_array(y), kernel_array(u)
    call = set_call!(side, promote_type(T, eltype(u)), α, yoff, uoff)
    skip, chunks = iszero(α), side.chunks
    foreach_index(length(chunks), use_threads(length(chunks), length(A.data), A.min_work)) do c
        @inbounds tmul_chunk!(y, yk, A, u, uk, side, chunks[c], call, β, skip)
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
