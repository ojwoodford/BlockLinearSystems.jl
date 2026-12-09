# The plan of the block products of a SparseBlockLinearSystem (products.jl). It is created empty with the system and
# cached in it; `copy_structure` copies share it. Creating it walks nothing: a system that never multiplies (a
# Hessian) pays nothing for it (rules.md 22). Each side is built by the first product that needs it, and stored.
#   rows: the side of `A x`, over the row blocks of A (from `indicestransposed`)
#   cols: the side of `Aᵀ u`, over the column blocks of A (from `indices`)
# The two sides are the same construction on the two CSC index matrices: each lists, per block of its side ("own"
# blocks), the stored blocks of that block, by the other side's block, with each stored block's start in `data`.

# One chunk of a side: a contiguous range of the side's blocks, whose entries of the output only this chunk writes,
# and its work.
#   loops: run-time items, ranges of the side's blocks, run by the run-time loop (sizes read per block)
struct ProductChunk
    blocks::UnitRange{Int}
    loops::Vector{UnitRange{Int}}
end

# One side of the plan.
#   starts: the first scalar index of each own block, and one past the last (length + 1 entries)
#   otherstarts: the first scalar index of each of the other side's blocks
struct ProductSide
    chunks::Vector{ProductChunk}
    starts::Vector{Int}
    otherstarts::Vector{Int}
end

mutable struct ProductPlan
    rows::Union{Nothing, ProductSide}
    cols::Union{Nothing, ProductSide}
end
ProductPlan() = ProductPlan(nothing, nothing)

# The side over the `own` blocks; `ptr` and `idx` are the colptr and rowval of the CSC that lists, for each own block,
# its stored blocks by the other side's block. At most `nchunks` chunks.
function build_product_side(own::BlockRLE, other::BlockRLE, ptr::Vector{Int}, idx::Vector{Int}, nchunks::Int)
    starts = Vector{Int}(undef, length(own) + 1)
    starts[1] = 1
    for b in 1:length(own)
        starts[b + 1] = starts[b] + own[b]
    end
    chunks = ProductChunk[]
    for blocks in balanced_chunks(own, other, ptr, idx, nchunks)
        loops = UnitRange{Int}[]
        for l in 1:nruns(own)
            seg = intersect(runblockrange(own, l), blocks)
            isempty(seg) || push_loop!(loops, seg)
        end
        push!(chunks, ProductChunk(blocks, loops))
    end
    return ProductSide(chunks, starts, computestartindices(other))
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
