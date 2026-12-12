# Block products of a SparseBlockLinearSystem: `y = α A x + β y` (mulblocks!), `y = α Aᵀ u + β y` (multrsp!) and the
# block diagonal of `AᵀA` (gram_diagonal_blocks!), the kernels of iterative solvers, and their public face, LinearAlgebra.mul! on the system and on the wrapper that
# `adjoint` and `transpose` return. The products are of the stored blocks. They follow the system's plan
# (product_plan.jl). `A x` and the block diagonal: each side of the plan is a list of chunks, each chunk writes only
# its own entries of the output, setting them to `β y` (or zero) first and then adding its blocks' products, so the
# chunks run on threads without races. `Aᵀ u` loops over the row blocks (the rows side, as `A x`), reading `data` in
# order and adding each block's product into `y` at its column block: chunk 1 into `y`, every other chunk into its own
# accumulator, which are then added into `y` (measured against the loop over column blocks, M3 of the block products:
# faster on 1 and 4 threads, and the column loop lost to CSC on a large Jacobian). Threaded as the elimination's
# kernels are (threading.jl: more than one chunk, at least `min_work` stored entries, more than one thread).
#
# Each block product is computed in `promote_type(T, eltype(x))` and stored in `y`'s element type.

# The forms of a block kernel. `LoopForm`: one loop nest over the block; with `Int` sizes it is the run-time loop
# (BM1's well-written one), with `StaticInt` sizes its trip counts are compile-time constants. `SMatrixForm`: the
# block is loaded into an `SMatrix` (register arithmetic), static sizes only.
struct LoopForm end
struct SMatrixForm end

# The static form of a kernel for an R × C block: an SMatrix up to K entries, the static loop above. BM1's cut-offs
# (improvements.md item 20, measured in Float64): K = 529 for `A x`, 36 for `Aᵀ u` (measured with `Aᵀ u` looping over
# column blocks; the row-block loop, which replaced it, was measured with the same cut-off).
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
        end  # COV_EXCL_LINE
        c += 4
    end
    @inbounds while c < c0
        xc = α * Tc(x[xo + c])
        b = s + c * r0
        @simd for r in 0:r0 - 1
            y[yo + r] = muladd(Tc(data[b + r]), xc, y[yo + r])
        end  # COV_EXCL_LINE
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
        end  # COV_EXCL_LINE
        y[yo + c] += α * a0; y[yo + c + 1] += α * a1; y[yo + c + 2] += α * a2; y[yo + c + 3] += α * a3
        c += 4
    end
    @inbounds while c < c0
        b = s + c * r0
        acc = zero(Tc)
        @simd for r in 0:r0 - 1
            acc = muladd(Tc(data[b + r]), Tc(u[uo + r]), acc)
        end  # COV_EXCL_LINE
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

# y[ybase + idx[k] C:] += α Bₖᵀ u[uo:] for the stored blocks k1:k2 of one row block, contiguous in `data` from `s`
@inline function tmul_segment!(::SMatrixForm, ::Type{Tc}, α::Tc, y, ybase, data, s, u, uo, idx, k1, k2, sR::StaticInt{R}, sC::StaticInt{C}) where {Tc, R, C}
    ui = α * load_svector(Tc, u, uo, sR)
    @inbounds for k in k1:k2
        add_svector!(y, ybase + idx[k] * C, load_smatrix(Tc, data, s, sR, sC)' * ui)
        s += R * C
    end
    return nothing
end
@inline function tmul_segment!(::LoopForm, ::Type{Tc}, α::Tc, y, ybase, data, s, u, uo, idx, k1, k2, sR::StaticInt{R}, sC::StaticInt{C}) where {Tc, R, C}
    @inbounds for k in k1:k2
        blk_tmul!(LoopForm(), Tc, α, y, ybase + idx[k] * C, data, s, u, uo, sR, sC)
        s += R * C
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

# Aᵀ u: as A x, own blocks are row blocks (R rows), the other side's column blocks (C columns); `y` is the array the
# chunk adds into (`y`'s or an accumulator), at `call.yoff`
@noinline function run_tmul!(::Val{R}, ::Val{C}, p::RunPair, call::ProductCall{Tc}, y, data, u, idx, nz) where {R, C, Tc}
    sR, sC = static(R), static(C)
    α, segs = call.α, p.segs
    ybase = call.yoff + p.otherstart0 - p.other0 * C
    @inbounds for q in 1:3:length(segs)
        i, k1, k2 = segs[q], segs[q + 1], segs[q + 2]
        uo = call.xoff + p.ownstart0 + (i - p.own0) * R
        tmul_segment!(kernel_form(Val(TMUL_SMATRIX_MAX), sR, sC), Tc, α, y, ybase, data, nz[k1], u, uo, idx, k1, k2, sR, sC)
    end
    return nothing
end

# The sides of the plan, built on first use
function rows_side(A::SparseBlockLinearSystem)
    side = A.plan.rows
    side === nothing || return side
    it = A.indicestransposed
    return A.plan.rows = build_product_side(A.rowblocksizes, A.columnblocksizes, it.colptr, it.rowval, A.nchunks, false)
end
function cols_side(A::SparseBlockLinearSystem)
    side = A.plan.cols
    side === nothing || return side
    ix = A.indices
    return A.plan.cols = build_product_side(A.columnblocksizes, A.rowblocksizes, ix.colptr, ix.rowval, A.nchunks, true)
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

# The run-time item `blocks` (row blocks) of `Aᵀ u`, added into `y` (`y` itself or an accumulator)
function loop_tmul!(y, A::SparseBlockLinearSystem, u, side::ProductSide, blocks::UnitRange{Int}, α::Tc) where Tc
    it = A.indicestransposed
    ptr, idx, nz = it.colptr, it.rowval, it.nzval
    rb, cb, data = A.rowblocksizes, A.columnblocksizes, A.data
    @inbounds for i in blocks
        R, uo = rb[i], side.starts[i]
        for k in ptr[i]:ptr[i + 1] - 1
            j = idx[k]
            blk_tmul!(LoopForm(), Tc, α, y, side.otherstarts[j], data, nz[k], u, uo, R, cb[j])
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

# One chunk of `Aᵀ u`: its items added into `y` (`y` itself or the chunk's accumulator; `yk` its kernel array)
function tmul_chunk!(y, yk, A::SparseBlockLinearSystem, u, uk, side::ProductSide, chunk::ProductChunk, call::ProductCall{Tc}) where Tc
    it = A.indicestransposed
    for p in chunk.pairs
        run_tmul!(p.vown, p.vother, p, call, yk, A.data, uk, it.rowval, it.nzval)   # dynamic dispatch, once per pair
    end
    for blocks in chunk.loops
        loop_tmul!(y, A, u, side, blocks, call.α)
    end
    return nothing
end

# The work of `Aᵀ u` in one compute type, held in the rows side (in `calls`), made by the first such product: a holder
# per chunk (chunk 1 adds into `y`, at `y`'s offset in its kernel array; chunk c > 1 into its accumulator, at 0), and
# the accumulators of chunks 2 and up, each of the length of `y`
struct TransposeWork{Tc}
    calls::Vector{ProductCall{Tc}}
    accs::Vector{Vector{Tc}}
end
function transpose_work(side::ProductSide, ::Type{Tc}, n::Int) where Tc
    for w in side.calls
        w isa TransposeWork{Tc} && return w
    end
    nc = length(side.chunks)
    w = TransposeWork{Tc}([ProductCall{Tc}(zero(Tc), 0, 0) for _ in 1:nc], [zeros(Tc, n) for _ in 2:nc])
    push!(side.calls, w)
    return w
end

# y[r] += Σ accumulators[r], r the c-th of nc ranges of y
function add_accumulators!(y, accs, c::Int, nc::Int)
    n = length(y)
    r = fld((c - 1) * n, nc) + 1:fld(c * n, nc)
    @inbounds for a in accs
        @simd for j in r
            y[j] += a[j]
        end  # COV_EXCL_LINE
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
    side = rows_side(A)
    chunks = side.chunks
    if iszero(α) || isempty(chunks)
        prescale!(y, 1:length(y), β)
        return y
    end
    (yk, yoff), (uk, uoff) = kernel_array(y), kernel_array(u)
    Tc = promote_type(T, eltype(u))
    work = transpose_work(side, Tc, A.n)
    a = convert(Tc, α)
    for c in eachindex(work.calls)
        call = work.calls[c]
        call.α, call.yoff, call.xoff = a, c == 1 ? yoff : 0, uoff
    end
    nc = length(chunks)
    threaded = use_threads(nc, length(A.data), A.min_work)
    foreach_index(nc, threaded) do c
        @inbounds if c == 1
            prescale!(y, 1:length(y), β)
            tmul_chunk!(y, yk, A, u, uk, side, chunks[1], work.calls[1])
        else
            acc = work.accs[c - 1]
            fill!(acc, zero(eltype(acc)))
            tmul_chunk!(acc, acc, A, u, uk, side, chunks[c], work.calls[c])
        end
    end
    if nc > 1
        foreach_index(nc, threaded) do c
            add_accumulators!(y, work.accs, c, nc)
        end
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

# ------------------------------------------------------------------------------------------------------------------
# The block diagonal of AᵀA
# ------------------------------------------------------------------------------------------------------------------

# The static form of the block diagonal's kernel for an R × C block: an SMatrix up to this many entries, the static
# loop above. Measured (M1 of the block products, Julia 1.10 and 1.13): the SMatrix form wins up to 36 entries (6 × 6),
# is mixed at 48-49 and loses above.
const GRAM_SMATRIX_MAX = 36

# D[o:] += the upper triangle of BᵀB, B the R × C block at data[s:], in Tw (column dots, @simd over rows)
@inline function gram_block!(::LoopForm, ::Type{Tw}, D, o::Int, data, s::Int, R, C) where Tw
    r0, c0 = dimval(R), dimval(C)
    @inbounds for col in 0:c0 - 1
        bc = s + col * r0
        for row in 0:col
            br = s + row * r0
            acc = zero(Tw)
            @simd for r in 0:r0 - 1
                acc = muladd(Tw(data[br + r]), Tw(data[bc + r]), acc)
            end  # COV_EXCL_LINE
            D[o + col * c0 + row] += acc
        end
    end
    return nothing
end

# D[o:] += the upper triangle of Σₖ BₖᵀBₖ over the stored blocks k1:k2 of one column block
@inline function gram_segment!(::SMatrixForm, ::Type{Tw}, D, o, data, nz, k1, k2, sR::StaticInt{R}, sC::StaticInt{C}) where {Tw, R, C}
    acc = zero(SMatrix{C, C, Tw, C * C})
    @inbounds for k in k1:k2
        B = load_smatrix(Tw, data, nz[k], sR, sC)
        acc += B' * B
    end
    @inbounds for col in 1:C, row in 1:col
        D[o + (col - 1) * C + row - 1] += acc[row, col]
    end
    return nothing
end
@inline function gram_segment!(::LoopForm, ::Type{Tw}, D, o, data, nz, k1, k2, sR::StaticInt, sC::StaticInt) where Tw
    @inbounds for k in k1:k2
        gram_block!(LoopForm(), Tw, D, o, data, nz[k], sR, sC)
    end
    return nothing
end

# The per-run kernel of the block diagonal, on the cols side: own blocks are column blocks (C columns), the other
# side's are row blocks (R rows); `call.yoff` is the offset of D in `Dk`
@noinline function run_gram!(::Val{C}, ::Val{R}, p::RunPair, call::ProductCall{Tw}, Dk, data, nz, dstarts, mask) where {C, R, Tw}
    sR, sC = static(R), static(C)
    segs = p.segs
    @inbounds for q in 1:3:length(segs)
        j, k1, k2 = segs[q], segs[q + 1], segs[q + 2]
        selected(mask, j) || continue
        gram_segment!(kernel_form(Val(GRAM_SMATRIX_MAX), sR, sC), Tw, Dk, call.yoff + dstarts[j], data, nz, k1, k2, sR, sC)
    end
    return nothing
end

# The run-time item `blocks` (column blocks) of the block diagonal
function loop_gram!(D, A::SparseBlockLinearSystem, side::ProductSide, blocks::UnitRange{Int}, ::Type{Tw}, mask) where Tw
    ix = A.indices
    ptr, idx, nz = ix.colptr, ix.rowval, ix.nzval
    rb, cb, data = A.rowblocksizes, A.columnblocksizes, A.data
    @inbounds for j in blocks
        selected(mask, j) || continue
        C, o = cb[j], side.dstarts[j]
        for k in ptr[j]:ptr[j + 1] - 1
            gram_block!(LoopForm(), Tw, D, o, data, nz[k], rb[idx[k]], C)
        end
    end
    return nothing
end

# Whether column block j is one to build: every block (`mask === nothing`), or those with mask[j] true
@inline selected(::Nothing, j::Int) = true
@inline selected(mask::AbstractVector{Bool}, j::Int) = @inbounds mask[j]

# One chunk of the block diagonal: its (selected) blocks of D zeroed, their items' upper triangles added, then each
# block's upper triangle mirrored into its lower (as reduced_diagonal_blocks! does). Blocks not selected are not touched.
function gram_chunk!(D, Dk, A::SparseBlockLinearSystem, side::ProductSide, chunk::ProductChunk, call::ProductCall{Tw},
                     mask=nothing) where Tw
    dstarts = side.dstarts
    if mask === nothing
        @inbounds for i in dstarts[first(chunk.blocks)]:dstarts[last(chunk.blocks) + 1] - 1
            D[i] = zero(eltype(D))
        end
    else
        @inbounds for j in chunk.blocks
            mask[j] || continue
            for i in dstarts[j]:dstarts[j + 1] - 1
                D[i] = zero(eltype(D))
            end
        end
    end
    for p in chunk.pairs
        run_gram!(p.vown, p.vother, p, call, Dk, A.data, A.indices.nzval, dstarts, mask)   # dynamic dispatch, once per pair
    end
    for blocks in chunk.loops
        loop_gram!(D, A, side, blocks, Tw, mask)
    end
    cb = A.columnblocksizes
    @inbounds for j in chunk.blocks
        selected(mask, j) || continue
        d, o = cb[j], dstarts[j]
        for col in 1:d, row in col + 1:d
            D[o + (col - 1) * d + row - 1] = D[o + (row - 1) * d + col - 1]
        end
    end
    return nothing
end

# gram_diagonal_blocks!(D, A) -> D: the block diagonal of AᵀA, one full d_b × d_b block per column block b (the sum
# over its stored blocks A_kb of A_kbᵀ A_kb), stored column-major one after another in `D`, as
# factor_diagonal_blocks! and solve_diagonal_blocks! take them. A column block with no stored block gives a zero
# block. Each contribution is computed in promote_type(T, Float64) and added into D in D's element type.
gram_diagonal_blocks!(D::AbstractVector, A::SparseBlockLinearSystem) = gram_blocks!(D, A, nothing)

# gram_diagonal_blocks!(D, A, mask) -> D: as above, for the column blocks b with mask[b] true only; the other blocks of
# D are left as they are. For rebuilding the blocks of the columns whose stored blocks changed (a partial
# re-linearization) at a cost in proportion to their stored blocks, with the same kernels and threading as the whole
# block diagonal (the plan's other items are skipped, not computed).
function gram_diagonal_blocks!(D::AbstractVector, A::SparseBlockLinearSystem, mask::AbstractVector{Bool})
    length(mask) == length(A.columnblocksizes) ||
        throw(DimensionMismatch("mask has length $(length(mask)), expected $(length(A.columnblocksizes))"))
    Base.require_one_based_indexing(mask)
    return gram_blocks!(D, A, mask)
end

function gram_blocks!(D::AbstractVector, A::SparseBlockLinearSystem{T}, mask) where T
    cb = A.columnblocksizes
    len = sum(k -> runlength(cb, k) * runblocksize(cb, k)^2, 1:nruns(cb); init=0)
    length(D) == len || throw(DimensionMismatch("D has length $(length(D)), expected $len"))
    Base.require_one_based_indexing(D)
    side = cols_side(A)
    Dk, doff = kernel_array(D)
    call = set_call!(side, promote_type(T, Float64), true, doff, 0)
    chunks = side.chunks
    foreach_index(length(chunks), use_threads(length(chunks), length(A.data), A.min_work)) do c
        @inbounds gram_chunk!(D, Dk, A, side, chunks[c], call, mask)
    end
    return D
end
