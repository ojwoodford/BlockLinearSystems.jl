# The plan of the block products of a SparseBlockLinearSystem (products.jl). It is created empty with the system and
# cached in it; `copy_structure` copies share it. Creating it walks nothing: a system that never multiplies (a
# Hessian) pays nothing for it (rules.md 22). Each side is built by the first product that needs it, and stored.
#   rows: the side of `A x` and of `Aᵀ u`, over the row blocks of A (from `indicestransposed`)
#   cols: the side of the block diagonal of `AᵀA`, over the column blocks of A (from `indices`)
# The two sides are the same construction on the two CSC index matrices: each lists, per block of its side ("own"
# blocks), the stored blocks of that block, by the other side's block, with each stored block's start in `data`.

# Static kernels serve block sizes up to this in each dimension; a larger size is served by the run-time loop. BM1
# (improvements.md item 20) measured static kernels to 32 and no further; M1 of the block products found that static
# kernels up to 32 never lose more than 13 % to the run-time loop in the products and mostly win (Julia 1.10, 1.13).
# The block diagonal's static loop (above its SMatrix cut-off) does lose, by up to 32 % at 12-20 × 6 and 16 × 16.
const PRODUCT_STATIC_MAX = 32
# Per-run dispatch serves a segment of a run when its stored blocks number at least this many times its pairs;
# otherwise the run-time loop serves it. Measured (M1 of the block products, rows of 2 and 3 alternating in runs of L,
# Julia 1.10 and 1.13): per run starts to win at 4-6 blocks per pair for `A x` and 3-4 for `Aᵀ u` (then a column-block
# loop); at 4 it wins in three of the four cases.
const PRODUCT_SHORT_RUN = 4
# The default `min_work` of a SparseBlockLinearSystem: the stored entries (`length(data)`) from which its products
# thread. Measured on the Jacobian shape, 4 threads against 1, Julia 1.10 and 1.13 (M4 of the block products): `A x`,
# `Aᵀ u` and the block diagonal were faster threaded at every size from 1 800 entries (the block diagonal on 1.10 from
# 3 600), at break-even at 1 800, slower at 900.
const PRODUCT_MIN_WORK = 3600

# A pair (run of own blocks, run of the other side's blocks) of a segment: one dynamically dispatched call of a kernel
# static in both block sizes, `vown` and `vother` (`Val`s, held as `Any` so that the call dispatches on them and
# boxes nothing). `own0` and `other0` are the first blocks of the two runs, `ownstart0` and `otherstart0` their first
# scalar indices. `segs` lists (own block, first and last position in the CSC) of the stored blocks of each own
# block of the segment that lie in the other run: an own block's offset is `ownstart0 + (b - own0) × own size`, the
# other's likewise.
mutable struct RunPair
    vown::Any
    vother::Any
    own0::Int
    ownstart0::Int
    other0::Int
    otherstart0::Int
    segs::Vector{Int}
end

# One chunk of a side: a contiguous range of the side's blocks, whose entries of the output only this chunk writes,
# and its work.
#   pairs: per-run items, one dynamically dispatched call of a static kernel each
#   loops: run-time items, ranges of the side's blocks, run by the run-time loop (sizes read per block)
struct ProductChunk
    blocks::UnitRange{Int}
    pairs::Vector{RunPair}
    loops::Vector{UnitRange{Int}}
end

# One side of the plan.
#   starts: the first scalar index of each own block, and one past the last (length + 1 entries)
#   otherstarts: the first scalar index of each of the other side's blocks
#   dstarts: on the cols side, the first index of each column block's d × d block in a flat vector of the diagonal
#            blocks, and one past the last (empty on the rows side)
#   calls: the scalars of a product that its per-run kernels read (`ProductCall`s, one per compute type), held here
#          because a dynamically dispatched call would box them; on the rows side also the work of `Aᵀ u`
#          (`TransposeWork`s: a holder per chunk and the accumulators, one per compute type)
struct ProductSide
    chunks::Vector{ProductChunk}
    starts::Vector{Int}
    otherstarts::Vector{Int}
    dstarts::Vector{Int}
    calls::Vector{Any}
end

mutable struct ProductPlan
    rows::Union{Nothing, ProductSide}
    cols::Union{Nothing, ProductSide}
end
ProductPlan() = ProductPlan(nothing, nothing)

# The side over the `own` blocks; `ptr` and `idx` are the colptr and rowval of the CSC that lists, for each own block,
# its stored blocks by the other side's block. At most `nchunks` chunks. `diagonal`: whether to lay out the own blocks'
# diagonal blocks (`dstarts`).
function build_product_side(own::BlockRLE, other::BlockRLE, ptr::Vector{Int}, idx::Vector{Int}, nchunks::Int, diagonal::Bool)
    starts = Vector{Int}(undef, length(own) + 1)
    starts[1] = 1
    for b in 1:length(own)
        starts[b + 1] = starts[b] + own[b]
    end
    dstarts = diagonal ? Vector{Int}(undef, length(own) + 1) : Int[]
    if diagonal
        dstarts[1] = 1
        for b in 1:length(own)
            dstarts[b + 1] = dstarts[b] + own[b]^2
        end
    end
    otherstarts = computestartindices(other)
    otherrun = Vector{Int}(undef, length(other))
    for r in 1:nruns(other), b in runblockrange(other, r)
        otherrun[b] = r
    end
    chunks = ProductChunk[]
    for blocks in balanced_chunks(own, other, ptr, idx, nchunks)
        pairs, loops = RunPair[], UnitRange{Int}[]
        for l in 1:nruns(own)
            seg = intersect(runblockrange(own, l), blocks)
            isempty(seg) && continue
            segment_items!(pairs, loops, seg, l, own, other, otherrun, starts, otherstarts, ptr, idx)
        end
        push!(chunks, ProductChunk(blocks, pairs, loops))
    end
    return ProductSide(chunks, starts, otherstarts, dstarts, Any[])
end

# The items of the segment `seg` of own run `l`: its pairs, one per run of the other side that its stored blocks
# touch, if it is served per run, else one run-time item. Per run when both block sizes of every pair are at most
# PRODUCT_STATIC_MAX and the segment's stored blocks number at least PRODUCT_SHORT_RUN per pair.
function segment_items!(pairs, loops, seg, l, own, other, otherrun, starts, otherstarts, ptr, idx)
    bypair = Dict{Int, Vector{Int}}()   # other run => segs
    for b in seg
        k = ptr[b]
        while k < ptr[b + 1]
            r = otherrun[idx[k]]
            k2 = k
            while k2 + 1 < ptr[b + 1] && otherrun[idx[k2 + 1]] == r
                k2 += 1
            end
            append!(get!(Vector{Int}, bypair, r), (b, k, k2))
            k = k2 + 1
        end
    end
    nstored = ptr[last(seg) + 1] - ptr[first(seg)]
    perrun = runblocksize(own, l) <= PRODUCT_STATIC_MAX && nstored >= PRODUCT_SHORT_RUN * length(bypair) &&
             all(r -> runblocksize(other, r) <= PRODUCT_STATIC_MAX, keys(bypair))
    if !perrun
        push_loop!(loops, seg)
        return nothing
    end
    own0 = first(runblockrange(own, l))
    for r in sort!(collect(keys(bypair)))
        other0 = first(runblockrange(other, r))
        push!(pairs, RunPair(Val(runblocksize(own, l)), Val(runblocksize(other, r)), own0, starts[own0], other0,
                             otherstarts[other0], bypair[r]))
    end
    return nothing
end

# Add the run-time item `seg` to `loops`, merged with the last one if the two are adjacent
function push_loop!(loops::Vector{UnitRange{Int}}, seg::UnitRange{Int})
    if !isempty(loops) && last(loops[end]) + 1 == first(seg)
        loops[end] = first(loops[end]):last(seg)
    else
        push!(loops, seg)
    end
    return loops
end

# At most `nchunks` contiguous ranges of the own blocks, covering them all, balanced by stored scalar entries: a block
# goes to the chunk in which the middle of its entries falls, so empty chunks do not occur. No blocks, no ranges.
function balanced_chunks(own::BlockRLE, other::BlockRLE, ptr::Vector{Int}, idx::Vector{Int}, nchunks::Int)
    n = length(own)
    work = Vector{Int}(undef, n)
    for b in 1:n
        w = 0
        for k in ptr[b]:ptr[b + 1] - 1
            w += other[idx[k]]
        end
        work[b] = own[b] * w
    end
    total = sum(work; init=0)
    ranges = UnitRange{Int}[]
    n == 0 && return ranges
    (nchunks == 1 || total == 0) && return push!(ranges, 1:n)
    first_b, current, cum = 1, 0, 0
    for b in 1:n
        c = min(fld((2cum + work[b]) * nchunks, 2total) + 1, nchunks)
        if c != current
            b > 1 && push!(ranges, first_b:b - 1)
            first_b, current = b, c
        end
        cum += work[b]
    end
    return push!(ranges, first_b:n)
end
