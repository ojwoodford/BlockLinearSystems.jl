"""
    SchurReductionWorkspace{T}

Pre-allocated scratch memory and caches for parallel Schur reduction and back-substitution.

The reduction runs in two phases. Phase 1 (parallel over chunks of eliminated blocks) factors every
`E_e`, caching `E_inv`, `z_e` and `W_er = E_inv * C_er` (`W_data`, laid out like `C_data`). Phase 2
(parallel over `col_chunks`, disjoint ranges of retained blocks) has each chunk write straight into the
columns of `S` (and entries of `g_S`) that it owns, so no per-chunk copies of `S` are needed and nothing
has to be merged afterwards.

Memory: `E_inv` takes `d_e²` values per eliminated block, and each chunk holds a `d_max × 3d_max` scratch matrix
(`d_max` the largest eliminated dimension, at least 3), for the Cholesky factor of a block above
`BlockLinearSystems.D_STATIC` and for the positive semi-definite fallback (psd_inverse.jl). Eliminated blocks up to 65535 are supported, but large ones cost memory accordingly.
"""
struct SchurReductionWorkspace{T}
    W_scratch::Vector{Matrix{T}}          # per chunk: max_De x 3max_De scratch for phase 1 (the factor above D_STATIC; the fallback's eigen-decomposition)
    t_scratch::Vector{Vector{Float64}}    # per chunk: max_De scratch for the back-substitution of blocks above D_STATIC (empty otherwise)
    W_data::Vector{T}                     # W_er = E_e^-1 C_er for every coupling, same layout as C_data
    E_inv_data::Vector{T}                 # Cached E_e(lambda)^-1: length sum_e d_e^2
    z_data::Vector{Float64}               # Cached z_e = E_e(lambda)^-1 b_e: length sum_e d_e (b is Float64, whatever T is)
    retained_ptr::Vector{Int}                  # Retained-block-major CSR pointer into retained_entry
    retained_entry::Vector{Int}                # Coupling entries (indices into entry_retained) of each retained block, ascending
    entry_eliminated::Vector{Int}           # Eliminated block of each coupling entry
    col_chunks::Vector{UnitRange{Int}}    # Disjoint ranges of retained blocks, one per phase-2 chunk
    failed_block::Base.Threads.Atomic{Int}
end

"Split the retained blocks `1:n` into `K` contiguous ranges of roughly equal work (couplings plus the diagonal)."
function partition_columns(retained_ptr::Vector{Int}, K::Int)
    n = length(retained_ptr) - 1
    total = retained_ptr[end] - retained_ptr[1] + n
    ranges = UnitRange{Int}[]
    start = 1
    for k in 1:K
        stop = start - 1
        if k == K
            stop = n
        else
            target = (total * k) / K
            while stop < n && (retained_ptr[stop + 2] - retained_ptr[1] + (stop + 1)) <= target
                stop += 1
            end
        end
        push!(ranges, start:stop)
        start = stop + 1
    end
    return ranges
end

function SchurReductionWorkspace{T}(structure::SchurStructure, nchunks::Int) where T
    max_De = max_run_blocksize(structure.e_dims; init=3)

    # One scratch matrix per phase-1 chunk: for blocks above D_STATIC, and for the fallback of psd_inverse.jl at any size
    nscratch = max(nchunks, maximum(length, structure.chunks; init=1))
    W_scratch = [Matrix{T}(undef, max_De, 3max_De) for _ in 1:nscratch]
    t_scratch = [Vector{Float64}(undef, max_De > D_STATIC ? max_De : 0) for _ in 1:nscratch]

    total_r_size = sum(Int(d)^2 for d in structure.e_dims; init=0)
    total_e_scalars = sum(Int(d) for d in structure.e_dims; init=0)
    E_inv_data = Vector{T}(undef, total_r_size)
    z_data = Vector{Float64}(undef, total_e_scalars)

    ncoup = length(structure.entry_retained)
    total_c = 0
    for e in 1:structure.neblocks, c in structure.eliminated_ptr[e]:(structure.eliminated_ptr[e + 1] - 1)
        total_c += Int(structure.r_dims[structure.entry_retained[c]]) * Int(structure.e_dims[e])
    end
    W_data = Vector{T}(undef, total_c)

    # Retained-block-major index of the couplings
    entry_eliminated = Vector{Int}(undef, ncoup)
    counts = zeros(Int, structure.nrblocks + 1)
    for e in 1:structure.neblocks, c in structure.eliminated_ptr[e]:(structure.eliminated_ptr[e + 1] - 1)
        entry_eliminated[c] = e
        counts[structure.entry_retained[c] + 1] += 1
    end
    retained_ptr = cumsum(vcat(1, counts[2:end]))
    retained_entry = Vector{Int}(undef, ncoup)
    fill_pos = copy(retained_ptr)
    for c in 1:ncoup   # ascending c means ascending eliminated block within each retained block
        r = structure.entry_retained[c]
        retained_entry[fill_pos[r]] = c
        fill_pos[r] += 1
    end

    return SchurReductionWorkspace{T}(
        W_scratch, t_scratch, W_data, E_inv_data, z_data,
        retained_ptr, retained_entry, entry_eliminated, partition_columns(retained_ptr, max(nchunks, 1)),
        Base.Threads.Atomic{Int}(0)
    )
end

"""
    trial_workspace(ws)

A workspace for a second linear system with the same structure: own `E_inv`/`z` caches and failure flag;
the scratch (`W_data`, `W_scratch`) is only live within one solve and is shared.
"""
trial_workspace(ws::SchurReductionWorkspace{T}) where T = SchurReductionWorkspace{T}(
    ws.W_scratch, ws.t_scratch, ws.W_data, similar(ws.E_inv_data), similar(ws.z_data),
    ws.retained_ptr, ws.retained_entry, ws.entry_eliminated, ws.col_chunks, Base.Threads.Atomic{Int}(0)
)

"""
    factor_eliminated!(inverter, E_inv_data, z_data, W_data, scratch, structure, E_data, C_data, b_e, scaling_e, lambda, e, s_de)

Phase 1 for eliminated block `e`: invert `E_e + lambda * diag(scaling)`, cache `E_inv` and
`z_e = E_inv * b_e`, and store `W_er = E_inv * C_er` for every coupled retained block in `W_data`.
`inverter` is `inv_sym_block` (Cholesky; `false` if the damped block is numerically singular or not positive definite)
or, for a block that fails that, `inv_psd_damped` (the pseudo-inverse of a positive semi-definite block, psd_inverse.jl;
`false` only if it is indefinite or not finite). The inverter is a type parameter, so the code for `inv_sym_block` is
what it was before the fallback was added: a block that passes the test gives bit-identical results.

`s_de` is a `StaticInt` for blocks of up to `D_STATIC` dimensions (register arithmetic), otherwise the
`Int` dimension, which uses a LAPACK Cholesky on the `scratch` matrix (O(d^3) per eliminated block plus
O(d^2) per coupling row; no allocation).
"""
# `T` is the element type of the matrices; `b_e`, `z_data`, `lambda` and the scaling are Float64. The damping is
# formed in Float64 and narrowed to T once.
# Conditioned (conditioning.jl), the block is that of the scaled system: S_e E_e S_e, the damping λ·sc·s², b_e scaled and
# each coupling column C scaled by s_e and its retained variable's s_r (`s_r`, `s_e` the scale's two parts; ones when
# off). E⁻¹, z and W are then the scaled system's.
@inline function factor_eliminated!(inverter::F,
    E_inv_data::Vector{T}, z_data::Vector{<:Real}, W_data::Vector{T}, scratch::Matrix{T},
    structure::SchurStructure, E_data::Vector{T}, C_data::Vector{T},
    b_e::AbstractVector, scaling_e::AbstractVector, lambda::Real, e::Int, s_de::StaticInt{De},
    s_r::AbstractVector, s_e::AbstractVector
) where {F, T, De}
    eo = structure.eoffsets[e]
    sc_off = structure.boffsets_e[e]

    se = SVector{De, Float64}(make_svec(s_e, sc_off, s_de))
    damp = SVector{De, T}((lambda .* make_svec(scaling_e, sc_off, s_de)) .* (se .* se))
    Es = SMatrix{De, De, T, De * De}(ntuple(Val(De * De)) do k
        i = (k - 1) % De + 1
        j = (k - 1) ÷ De + 1
        @inbounds scaled(T, E_data[eo + k - 1], se[i] * se[j])
    end)
    res = inverter(Es, one(T), damp, scratch)
    res.success || return false
    E_inv = res.invH
    @inbounds for i in 1:(De * De)
        E_inv_data[eo + i - 1] = E_inv[i]
    end

    z_e = E_inv * (make_svec(b_e, sc_off, s_de) .* se)
    @inbounds for i in 1:De
        z_data[sc_off + i - 1] = z_e[i]
    end

    @inbounds for c in structure.eliminated_ptr[e]:(structure.eliminated_ptr[e + 1] - 1)
        co = structure.coffsets[c]
        r = structure.entry_retained[c]
        dr = Int(structure.r_dims[r])
        ro = structure.boffsets_r[r]
        for ir in 1:dr
            w_ir = E_inv * scaled_column(C_data, co + (ir - 1) * De, s_e, sc_off, s_r[ro + ir - 1], s_de)
            for i in 1:De
                W_data[co + (ir - 1) * De + i - 1] = w_ir[i]
            end
        end
    end
    return true
end

@inline function factor_eliminated!(inverter::F,
    E_inv_data::Vector{T}, z_data::Vector{<:Real}, W_data::Vector{T}, scratch::Matrix{T},
    structure::SchurStructure, E_data::Vector{T}, C_data::Vector{T},
    b_e::AbstractVector, scaling_e::AbstractVector, lambda::Real, e::Int, de::Int,
    s_r::AbstractVector, s_e::AbstractVector
) where {F, T}
    eo = structure.eoffsets[e]
    sc_off = structure.boffsets_e[e]

    M = view(scratch, 1:de, 1:de)
    @inbounds for j in 1:de, i in 1:de
        M[i, j] = scaled(T, E_data[eo + (j - 1) * de + i - 1], s_e[sc_off + i - 1] * s_e[sc_off + j - 1])
    end
    @inbounds for i in 1:de
        si = s_e[sc_off + i - 1]
        M[i, i] = T(Float64(M[i, i]) + lambda * scaling_e[sc_off + i - 1] * (si * si))
    end
    invert_scratch!(inverter, E_inv_data, M, scratch, E_data, scaling_e, lambda, eo, sc_off, de, s_e) || return false

    @inbounds for i in 1:de
        acc = 0.0   # z_e is Float64: E⁻¹ in T times b_e in Float64, accumulated in Float64
        for j in 1:de
            acc += E_inv_data[eo + (j - 1) * de + i - 1] * (b_e[sc_off + j - 1] * s_e[sc_off + j - 1])
        end
        z_data[sc_off + i - 1] = acc
    end

    @inbounds for c in structure.eliminated_ptr[e]:(structure.eliminated_ptr[e + 1] - 1)
        co = structure.coffsets[c]
        r = structure.entry_retained[c]
        dr = Int(structure.r_dims[r])
        ro = structure.boffsets_r[r]
        for ir in 1:dr
            row_off = co + (ir - 1) * de
            f = s_r[ro + ir - 1]
            for i in 1:de
                acc = zero(T)
                for j in 1:de
                    acc += E_inv_data[eo + (j - 1) * de + i - 1] * scaled(T, C_data[row_off + j - 1], s_e[sc_off + j - 1] * f)
                end
                W_data[row_off + i - 1] = acc
            end
        end
    end
    return true
end

# The inverse of the damped block in M (both triangles) into E_inv_data, above D_STATIC, by Cholesky. Every pivot must be
# safely positive relative to its (damped) diagonal entry, which is recomputed from the inputs.
@inline function invert_scratch!(::typeof(inv_sym_block), E_inv_data::Vector{T}, M, scratch, E_data, scaling_e, lambda,
        eo::Int, sc_off::Int, de::Int, s_e) where T
    _, info = LinearAlgebra.LAPACK.potrf!('U', M)
    info == 0 || return false
    @inbounds for i in 1:de
        si = s_e[sc_off + i - 1]
        hii = Float64(E_data[eo + (i - 1) * (de + 1)]) * (si * si) + lambda * scaling_e[sc_off + i - 1] * (si * si)
        ratio = abs2(M[i, i]) / hii
        (isfinite(ratio) && ratio > singular_tol(T)) || return false
    end
    LinearAlgebra.LAPACK.potri!('U', M)

    @inbounds for j in 1:de, i in 1:j
        v = M[i, j]
        E_inv_data[eo + (j - 1) * de + i - 1] = v
        E_inv_data[eo + (i - 1) * de + j - 1] = v
    end
    return true
end
# The same by the positive semi-definite fallback (psd_inverse.jl), the eigenvectors in the second half of the scratch
@inline function invert_scratch!(::typeof(inv_psd_damped), E_inv_data::Vector{T}, M, scratch, E_data, scaling_e, lambda,
        eo::Int, sc_off::Int, de::Int, s_e) where T
    V = view(scratch, 1:de, size(scratch, 1) .+ (1:de))
    psd_inverse!(M, V, de) || return false
    @inbounds for j in 1:de, i in 1:de
        E_inv_data[eo + (j - 1) * de + i - 1] = psd_inverse_entry(M, V, i, j, de)
    end
    return true
end

"""
    factor_eliminated_group!(ws..., e_chunk, s_de) -> Bool

Phase 1 over a chunk of eliminated blocks of uniform dimension. On failure the lowest failing
eliminated block index is recorded in `failed_block`.
"""
function factor_eliminated_group!(
    E_inv_data::Vector{T}, z_data::Vector{<:Real}, W_data::Vector{T}, scratch::Matrix{T},
    failed_block::Base.Threads.Atomic{Int},
    structure::SchurStructure, E_data::Vector{T}, C_data::Vector{T},
    b_e::AbstractVector, scaling_e::AbstractVector, lambda::Real,
    e_chunk::UnitRange{Int}, s_de::Union{StaticInt, Int},
    s_r::AbstractVector=UnitScale(structure.nr), s_e::AbstractVector=UnitScale(length(b_e))
) where T
    @inbounds for e in e_chunk
        fb = failed_block[]                  # a lower failure elsewhere: no block above it can be the lowest
        fb != 0 && e > fb && return false
        # A block that fails the Cholesky test is tried again by the positive semi-definite fallback (improvements.md
        # item 42), so that only an indefinite or non-finite block fails
        if !(factor_eliminated!(inv_sym_block, E_inv_data, z_data, W_data, scratch, structure, E_data, C_data, b_e, scaling_e, lambda, e, s_de, s_r, s_e) ||
             factor_eliminated!(inv_psd_damped, E_inv_data, z_data, W_data, scratch, structure, E_data, C_data, b_e, scaling_e, lambda, e, s_de, s_r, s_e))
            old = failed_block[]
            while (old == 0 || e < old)
                old_val = Threads.atomic_cas!(failed_block, old, e)
                old_val == old && break
                # Retry only when another thread changed failed_block between the read and the CAS: a race that no
                # deterministic test can force, so these two lines are excluded from coverage.
                old = failed_block[]  # COV_EXCL_LINE
            end  # COV_EXCL_LINE
            return false
        end
    end
    return true
end

# Contribution of coupling entry c2 (eliminated block e, retained block r2) to g_S and to the column
# block r2 of S: g_S[r2] -= C_er2' z_e and S[r1, r2] -= W_er1' C_er2 for every r1 <= r2 coupled to e.
# Conditioned, C is read scaled (`scaled_column`), and W and z are the scaled system's
@inline function accumulate_entry_dense!(
    S::Matrix{T}, g_S::AbstractVector, structure::SchurStructure, C_data::Vector{T}, W_data::Vector{T}, z_data::Vector{<:Real},
    c2::Int, e::Int, s_de::Union{StaticInt, Int}, s_r::AbstractVector, s_e::AbstractVector
) where T
    de = dimval(s_de)
    r2 = structure.entry_retained[c2]
    dr2 = Int(structure.r_dims[r2])
    ro2 = structure.boffsets_r[r2]
    co2 = structure.coffsets[c2]
    sc_off = structure.boffsets_e[e]
    @inbounds for ir in 1:dr2
        g_S[ro2 + ir - 1] -= dot_col(scaled_column(C_data, co2 + (ir - 1) * de, s_e, sc_off, s_r[ro2 + ir - 1], s_de), z_data, sc_off, s_de)
    end
    @inbounds for c1 in structure.eliminated_ptr[e]:c2
        r1 = structure.entry_retained[c1]
        dr1 = Int(structure.r_dims[r1])
        ro1 = structure.boffsets_r[r1]
        wo1 = structure.coffsets[c1]
        for col in 1:dr2
            c_off = co2 + (col - 1) * de
            cs = scaled_column(C_data, c_off, s_e, sc_off, s_r[ro2 + col - 1], s_de)
            nrow = r1 == r2 ? col : dr1      # diagonal block: upper triangle only
            for row in 1:nrow
                S[ro1 + row - 1, ro2 + col - 1] -= dot_col(W_data, wo1 + (row - 1) * de, cs, s_de)
            end
        end
    end
    return nothing
end

"""
    accumulate_dense_columns!(S, g_S, structure, C_data, W_data, z_data, retained_ptr, retained_entry, entry_eliminated, r_range)

Phase 2 for the retained blocks in `r_range`: write all contributions to their columns of the dense upper
triangle of `S` and to `g_S` directly. Chunks with disjoint `r_range` never write the same entry.
"""
function accumulate_dense_columns!(
    S::Matrix{T}, g_S::AbstractVector, structure::SchurStructure, C_data::Vector{T}, W_data::Vector{T}, z_data::Vector{<:Real},
    retained_ptr::Vector{Int}, retained_entry::Vector{Int}, entry_eliminated::Vector{Int}, r_range::UnitRange{Int},
    s_r::AbstractVector=UnitScale(structure.nr), s_e::AbstractVector=UnitScale(0)
) where T
    @inbounds for r2 in r_range
        for k in retained_ptr[r2]:(retained_ptr[r2 + 1] - 1)
            c2 = retained_entry[k]
            e = entry_eliminated[c2]
            dispatch_dim(Int(structure.e_dims[e])) do s_de
                accumulate_entry_dense!(S, g_S, structure, C_data, W_data, z_data, c2, e, s_de, s_r, s_e)
            end
        end
    end
    return nothing
end

@inline function accumulate_entry_sparse!(
    nzval::Vector{T}, g_S::AbstractVector, structure::SchurStructure, C_data::Vector{T}, W_data::Vector{T}, z_data::Vector{<:Real},
    S_colptr::Vector{Ti}, block_colptr::Vector{Ti}, block_rowval::Vector{Ti}, block_row_offsets::Vector{Int}, col_heights::Vector{Int},
    c2::Int, e::Int, s_de::Union{StaticInt, Int}, s_r::AbstractVector, s_e::AbstractVector
) where {T, Ti}
    de = dimval(s_de)
    r2 = structure.entry_retained[c2]
    dr2 = Int(structure.r_dims[r2])
    ro2 = structure.boffsets_r[r2]
    co2 = structure.coffsets[c2]
    sc_off = structure.boffsets_e[e]
    @inbounds for ir in 1:dr2
        g_S[ro2 + ir - 1] -= dot_col(scaled_column(C_data, co2 + (ir - 1) * de, s_e, sc_off, s_r[ro2 + ir - 1], s_de), z_data, sc_off, s_de)
    end
    col_base = S_colptr[ro2]
    stride = col_heights[r2]
    b_row_idx = block_colptr[r2]
    b_row_end = block_colptr[r2 + 1] - 1
    @inbounds for c1 in structure.eliminated_ptr[e]:c2
        r1 = structure.entry_retained[c1]
        dr1 = Int(structure.r_dims[r1])
        wo1 = structure.coffsets[c1]
        # monotone merge-walk down the block column
        while b_row_idx <= b_row_end && block_rowval[b_row_idx] < r1
            b_row_idx += 1
        end
        (b_row_idx <= b_row_end && block_rowval[b_row_idx] == r1) || throw_missing_block(r1, r2)
        row_offset = block_row_offsets[b_row_idx]
        for col in 1:dr2
            c_off = co2 + (col - 1) * de
            cs = scaled_column(C_data, c_off, s_e, sc_off, s_r[ro2 + col - 1], s_de)
            col_ptr = col_base + (col - 1) * stride + row_offset
            nrow = r1 == r2 ? col : dr1
            for row in 1:nrow
                nzval[col_ptr + row - 1] -= dot_col(W_data, wo1 + (row - 1) * de, cs, s_de)
            end
        end
    end
    return nothing
end

"""
    accumulate_sparse_columns!(nzval, g_S, structure, C_data, W_data, z_data, retained_ptr, retained_entry, entry_eliminated,
                               S_colptr, block_colptr, block_rowval, block_row_offsets, col_heights, r_range)

Sparse counterpart of [`accumulate_dense_columns!`](@ref), writing into `S.nzval`.
"""
function accumulate_sparse_columns!(
    nzval::Vector{T}, g_S::AbstractVector, structure::SchurStructure, C_data::Vector{T}, W_data::Vector{T}, z_data::Vector{<:Real},
    retained_ptr::Vector{Int}, retained_entry::Vector{Int}, entry_eliminated::Vector{Int},
    S_colptr::Vector{Ti}, block_colptr::Vector{Ti}, block_rowval::Vector{Ti},
    block_row_offsets::Vector{Int}, col_heights::Vector{Int}, r_range::UnitRange{Int},
    s_r::AbstractVector=UnitScale(structure.nr), s_e::AbstractVector=UnitScale(0)
) where {T, Ti}
    @inbounds for r2 in r_range
        for k in retained_ptr[r2]:(retained_ptr[r2 + 1] - 1)
            c2 = retained_entry[k]
            e = entry_eliminated[c2]
            dispatch_dim(Int(structure.e_dims[e])) do s_de
                accumulate_entry_sparse!(nzval, g_S, structure, C_data, W_data, z_data, S_colptr, block_colptr, block_rowval,
                                         block_row_offsets, col_heights, c2, e, s_de, s_r, s_e)
            end
        end
    end
    return nothing
end

"""
    reset_schur_dense!(S, R, scaling_r, lambda, ws, s_r = ones)

Reset dense reduced system S = R + lambda * diag(scaling_r) and the failure flag. `lambda` and `scaling_r` must be
finite and non-negative (`ArgumentError` otherwise, before `S` is written). Conditioned, S is that of the scaled
system, S_r R S_r + λ·diag(scaling_r)·S_r² (each entry formed in Float64 and narrowed once).
"""
function reset_schur_dense!(
    S::Matrix{T}, R::Matrix{T}, scaling_r::AbstractVector,
    lambda::Real, ws::SchurReductionWorkspace{T}, s_r::AbstractVector=UnitScale(size(S, 1))
) where T
    check_damping(lambda, scaling_r, :scaling_r)
    if s_r isa UnitScale
        copyto!(S, R)
    else
        @inbounds for j in axes(S, 2), i in axes(S, 1)
            S[i, j] = scaled(T, R[i, j], s_r[i] * s_r[j])
        end
    end
    @inbounds for (i, sc) in enumerate(scaling_r)
        si = s_r[i]
        S[i, i] = T(Float64(S[i, i]) + lambda * sc * (si * si))
    end
    ws.failed_block[] = 0
    return nothing
end

"""
    reset_schur_sparse!(nzval, R_nzval, r_to_s_map, diag_inds, scaling_r, lambda, ws, s_r = ones, S = nothing)

Reset sparse reduced system S = R + lambda * diag(scaling_r) and the failure flag. `lambda` and `scaling_r` must be
finite and non-negative (`ArgumentError` otherwise, before `nzval` is written). Conditioned (a scale `s_r` and the
sparse matrix `S` whose `nzval` this is, for its pattern), S is that of the scaled system, as for the dense one.
"""
function reset_schur_sparse!(
    nzval::Vector{T}, R_nzval::Vector{T}, r_to_s_map::Vector{Int},
    diag_inds::Vector{Int}, scaling_r::AbstractVector,
    lambda::Real, ws::SchurReductionWorkspace{T}, s_r::AbstractVector=UnitScale(length(diag_inds)), S=nothing
) where T
    check_damping(lambda, scaling_r, :scaling_r)
    fill!(nzval, zero(T))
    @inbounds for i in eachindex(r_to_s_map)
        idx = r_to_s_map[i]
        if idx > 0
            nzval[idx] = R_nzval[i]
        end
    end
    s_r isa UnitScale || scale_sparse!(S, s_r)
    @inbounds for (i, idx) in enumerate(diag_inds)
        si = s_r[i]
        nzval[idx] = T(Float64(nzval[idx]) + lambda * scaling_r[i] * (si * si))
    end
    ws.failed_block[] = 0
    return nothing
end

# Phase 1 for all groups of eliminated blocks; false if any block failed
function factor_all_eliminated!(
    structure::SchurStructure, E_data::Vector{T}, C_data::Vector{T}, b_e::AbstractVector,
    scaling_e::AbstractVector, lambda::Real, ws::SchurReductionWorkspace{T}, s_r::AbstractVector, s_e::AbstractVector
) where T
    for g_idx in 1:nruns(structure.e_dims)
        chunks = structure.chunks[g_idx]
        threaded = use_threads(length(chunks), length(structure.entry_retained), structure.min_work)
        dispatch_dim(runblocksize(structure.e_dims, g_idx)) do s_de
            foreach_index(length(chunks), threaded) do k
                factor_eliminated_group!(ws.E_inv_data, ws.z_data, ws.W_data, ws.W_scratch[k], ws.failed_block,
                                        structure, E_data, C_data, b_e, scaling_e, lambda, chunks[k], s_de, s_r, s_e)
            end
        end
        ws.failed_block[] != 0 && return false
    end
    return true
end

"""
    reduce_schur_dense!(S, g_S, b_r, b_e, scaling_e, lambda, structure, E_data, C_data, ws, s_r = ones, s_e = ones)

Two-phase Schur reduction into the dense upper triangle of `S` (already holding `R` plus damping) and `g_S`.
`lambda` and `scaling_e` must be finite and non-negative (`ArgumentError` otherwise, before any work). Conditioned
(the scale's retained and eliminated parts `s_r`, `s_e`), the reduction is that of the scaled system, and `S` must
hold the scaled `R` plus damping (`reset_schur_dense!` with the same `s_r`).
"""
function reduce_schur_dense!(
    S::Matrix{T}, g_S::AbstractVector, b_r::AbstractVector, b_e::AbstractVector,
    scaling_e::AbstractVector, lambda::Real, structure::SchurStructure,
    E_data::Vector{T}, C_data::Vector{T}, ws::SchurReductionWorkspace{T},
    s_r::AbstractVector=UnitScale(length(b_r)), s_e::AbstractVector=UnitScale(length(b_e))
) where T
    check_damping(lambda, scaling_e, :scaling_e)
    factor_all_eliminated!(structure, E_data, C_data, b_e, scaling_e, lambda, ws, s_r, s_e) || return false
    scaled_copy!(g_S, b_r, s_r)
    nk = length(ws.col_chunks)
    foreach_index(nk, use_threads(nk, length(structure.entry_retained), structure.min_work)) do k
        accumulate_dense_columns!(S, g_S, structure, C_data, ws.W_data, ws.z_data, ws.retained_ptr, ws.retained_entry, ws.entry_eliminated, ws.col_chunks[k], s_r, s_e)
    end
    return true
end

"""
    reduce_schur_sparse!(S, g_S, b_r, b_e, scaling_e, lambda, structure, E_data, C_data,
                         block_colptr, block_rowval, block_row_offsets, col_heights, ws, s_r = ones, s_e = ones)

Two-phase Schur reduction into `S.nzval` (already holding `R` plus damping) and `g_S`.
`lambda` and `scaling_e` must be finite and non-negative (`ArgumentError` otherwise, before any work). Conditioned, as
[`reduce_schur_dense!`](@ref).
"""
function reduce_schur_sparse!(
    S::SparseMatrixCSC{T, Ti}, g_S::AbstractVector, b_r::AbstractVector, b_e::AbstractVector,
    scaling_e::AbstractVector, lambda::Real, structure::SchurStructure,
    E_data::Vector{T}, C_data::Vector{T},
    block_colptr::Vector{Ti}, block_rowval::Vector{Ti},
    block_row_offsets::Vector{Int}, col_heights::Vector{Int},
    ws::SchurReductionWorkspace{T},
    s_r::AbstractVector=UnitScale(length(b_r)), s_e::AbstractVector=UnitScale(length(b_e))
) where {T, Ti}
    check_damping(lambda, scaling_e, :scaling_e)
    factor_all_eliminated!(structure, E_data, C_data, b_e, scaling_e, lambda, ws, s_r, s_e) || return false
    scaled_copy!(g_S, b_r, s_r)
    nk = length(ws.col_chunks)
    foreach_index(nk, use_threads(nk, length(structure.entry_retained), structure.min_work)) do k
        accumulate_sparse_columns!(S.nzval, g_S, structure, C_data, ws.W_data, ws.z_data, ws.retained_ptr, ws.retained_entry, ws.entry_eliminated,
                                   S.colptr, block_colptr, block_rowval, block_row_offsets, col_heights, ws.col_chunks[k], s_r, s_e)
    end
    return true
end

"""
    backsubstitute!(x_e, x_r, structure, C_data, ws::SchurReductionWorkspace, s_r = ones, s_e = ones)

Recover step Delta x_e for all eliminated blocks independently using the `E_inv` and `z` cached in `ws`
by [`reduce_schur_dense!`](@ref) / [`reduce_schur_sparse!`](@ref):
`x_e = z_e - E_e^-1 * (sum_r C_er x_r)` for each eliminated block e. The coupling sum is accumulated first
and `E_inv` is applied once per eliminated block. Blocks above `BlockLinearSystems.D_STATIC` dimensions use
the workspace's per-chunk scratch (shared with its [`trial_workspace`](@ref)s), so nothing is allocated.
Conditioned (`s_r`, `s_e` as for the reduction), `x_r` and the result `x_e` are in the scaled variables (y = S⁻¹x).
"""
function backsubstitute!(
    x_e::AbstractVector{TX}, x_r::AbstractVector{TR},
    structure::SchurStructure, C_data::Vector{T},
    ws::SchurReductionWorkspace{T},
    s_r::AbstractVector=UnitScale(length(x_r)), s_e::AbstractVector=UnitScale(length(x_e))
) where {T, TX, TR}
    E_inv_data, z_data, scratch = ws.E_inv_data, ws.z_data, ws.t_scratch
    for g_idx in 1:nruns(structure.e_dims)
        de = runblocksize(structure.e_dims, g_idx)
        chunks = structure.chunks[g_idx]
        threaded = use_threads(length(chunks), length(structure.entry_retained), structure.min_work)
        # Function barrier on the (static) block dimension
        dispatch_dim(de) do s_de
            foreach_index(length(chunks), threaded) do k
                backsubstitute_group!(x_e, x_r, structure, C_data, E_inv_data, z_data, scratch[k], chunks[k], s_de, s_r, s_e)
            end
        end
    end
    return nothing
end

# x_e, x_r, z and the coupling sum t are Float64; C and E⁻¹ are in T
function backsubstitute_group!(
    x_e::AbstractVector{TX}, x_r::AbstractVector{TR},
    structure::SchurStructure, C_data::Vector{T},
    E_inv_data::Vector{T}, z_data::Vector{TZ}, ::Vector{Float64},
    e_chunk::UnitRange{Int}, s_de::StaticInt{De}, s_r::AbstractVector, s_e::AbstractVector
) where {T, De, TX, TR, TZ}
    eliminated_ptr = structure.eliminated_ptr
    entry_retained = structure.entry_retained
    coffsets = structure.coffsets
    boffsets_r = structure.boffsets_r
    boffsets_e = structure.boffsets_e
    eoffsets = structure.eoffsets
    r_dims = structure.r_dims

    @inbounds for e in e_chunk
        e_off = boffsets_e[e]

        # t = sum over the retained blocks r coupled to e of C_er * x_r
        t = zero(SVector{De, Float64})
        for c in eliminated_ptr[e]:(eliminated_ptr[e + 1] - 1)
            r = entry_retained[c]
            dr = Int(r_dims[r])
            ro = boffsets_r[r]
            co = coffsets[c]
            for ir in 1:dr
                t += scaled_column(C_data, co + (ir - 1) * De, s_e, e_off, s_r[ro + ir - 1], s_de) * x_r[ro + ir - 1]
            end
        end

        xe = make_svec(z_data, e_off, s_de) - make_smat(E_inv_data, eoffsets[e], s_de) * t
        for i in 1:De
            x_e[e_off + i - 1] = xe[i]
        end
    end
    return nothing
end

# Blocks above D_STATIC dimensions: same computation with run-time loops; `t` is the first `de` entries of the
# chunk's Float64 scratch vector (max_De >= de)
function backsubstitute_group!(
    x_e::AbstractVector{TX}, x_r::AbstractVector{TR},
    structure::SchurStructure, C_data::Vector{T},
    E_inv_data::Vector{T}, z_data::Vector{TZ}, t::Vector{Float64},
    e_chunk::UnitRange{Int}, de::Int, s_r::AbstractVector, s_e::AbstractVector
) where {T, TX, TR, TZ}
    @inbounds for e in e_chunk
        e_off = structure.boffsets_e[e]
        eo = structure.eoffsets[e]
        for i in 1:de
            t[i] = 0.0
        end
        for c in structure.eliminated_ptr[e]:(structure.eliminated_ptr[e + 1] - 1)
            r = structure.entry_retained[c]
            dr = Int(structure.r_dims[r])
            ro = structure.boffsets_r[r]
            co = structure.coffsets[c]
            for ir in 1:dr
                xc = x_r[ro + ir - 1]
                f = s_r[ro + ir - 1]
                for i in 1:de
                    t[i] += scaled(T, C_data[co + (ir - 1) * de + i - 1], s_e[e_off + i - 1] * f) * xc
                end
            end
        end
        for i in 1:de
            acc = z_data[e_off + i - 1]
            for j in 1:de
                acc -= E_inv_data[eo + (j - 1) * de + i - 1] * t[j]
            end
            x_e[e_off + i - 1] = acc
        end
    end
    return nothing
end

"""
    schur_complement_workspace(H::SchurBlockHessian{T, Matrix{T}})

The workspace of [`schur_complement!`](@ref) for Hessians of the structure of `H`: build it once and pass it to each call.
"""
schur_complement_workspace(H::SchurBlockHessian{T, Matrix{T}}) where T =
    SchurReductionWorkspace{T}(H.structure, isempty(H.structure.chunks) ? 1 : length(H.structure.chunks[1]))

"""
    schur_complement!(S::Matrix{T}, g_S, H::SchurBlockHessian{T, Matrix{T}}, b, workspace = schur_complement_workspace(H)) -> Bool

The Schur complement of the eliminated blocks of `H`, undamped: `S = R - Σₑ Cₑᵀ Eₑ⁻¹ Cₑ` (both triangles written) and
`g_S = b_r - Σₑ Cₑᵀ Eₑ⁻¹ b_e`, `b` in the layout of `H` (the retained entries, then the eliminated ones). This is the
system in the retained variables of a problem whose eliminated variables are solved exactly at each retained point
(variable projection, NLLSModel's `reduction = :project`), the damping left to its solver. Returns `false`, `S` and
`g_S` then undefined, if an eliminated block is indefinite or not finite. A singular, positive semi-definite block is
replaced by its pseudo-inverse, dropping the eigenvalues up to `τ·σ_max` (`τ` about `10⁻¹²` in `Float64`), which for a
Gauss–Newton block gives the Schur complement in the limit of zero damping. `H` and `b` are not changed. With
the workspace given, it allocates nothing.
"""
function schur_complement!(S::Matrix{T}, g_S::AbstractVector, H::SchurBlockHessian{T, Matrix{T}}, b::AbstractVector,
        ws::SchurReductionWorkspace{T}=schur_complement_workspace(H)) where T
    st = H.structure
    nr = st.nr
    ne = length(b) - nr
    size(S) == (nr, nr) || throw(DimensionMismatch("S is $(size(S)); the reduced system is $nr × $nr"))
    length(g_S) == nr || throw(DimensionMismatch("g_S has length $(length(g_S)); the reduced system has $nr entries"))
    ne == sum(Int, st.e_dims; init=0) || throw(DimensionMismatch("b has length $(length(b)); the Hessian has $(nr + sum(Int, st.e_dims; init=0)) entries"))
    reset_schur_dense!(S, H.R, UnitScale(nr), 0.0, ws)
    reduce_schur_dense!(S, g_S, view(b, 1:nr), view(b, nr+1:nr+ne), UnitScale(ne), 0.0, st, H.E_data, H.C_data, ws) || return false
    @inbounds for j in 1:nr, i in 1:j-1
        S[j, i] = S[i, j]
    end
    return true
end

# The scratch of `reduce_block!`: above D_STATIC the block's factor (or, in the positive semi-definite fallback, the
# block, its eigenvectors and its inverse, side by side), W = E⁻¹ C, E⁻¹ b_e, Cᵀ (one column per
# eliminated entry, so that a run of retained entries is contiguous) and the runs of consecutive entries of `cols`
mutable struct ReduceBlockWorkspace{T}
    F::Matrix{T}
    W::Matrix{T}
    z::Vector{T}
    Ct::Matrix{T}
    runs::Vector{Int}   # the position in `cols` of the first entry of each run, then m + 1
end

"""
    reduce_block_workspace(T, dmax, mmax)

The workspace of [`reduce_block!`](@ref) for eliminated blocks of up to `dmax` dimensions coupled to up to `mmax`
retained entries, in element type `T`. It grows, allocating, if a call needs more.
"""
reduce_block_workspace(::Type{T}, dmax::Integer, mmax::Integer) where T =
    ReduceBlockWorkspace{T}(zeros(T, dmax, 3dmax), zeros(T, dmax, mmax), zeros(T, dmax), zeros(T, mmax, dmax), zeros(Int, mmax + 1))

"""
    reduce_block!(S::Matrix{T}, g_S, E, C, b_e, cols, workspace) -> Bool
    reduce_block!(S::SparseMatrixCSC{T}, g_S, E, C, b_e, cols, workspace) -> Bool

Reduce one eliminated block into a dense reduced system, undamped: `S[cols, cols] -= Cᵀ E⁻¹ C` (the upper triangle of
`S`: `cols` must be increasing) and `g_S[cols] -= Cᵀ E⁻¹ b_e`. `E` is the block's `d × d` Hessian (its upper triangle is
read), `C` its `d × m` coupling to the `m` retained entries `cols` of `S`, `b_e` its gradient (`d`). This is the Schur
complement of [`schur_complement!`](@ref) one eliminated block at a time, for a caller that reduces each block as soon
as it is assembled and keeps none (NLLSModel's `reduction = :project` with immediate reduction). Returns `false`, and
writes nothing, if `E` is indefinite or not finite; a singular, positive semi-definite `E` is treated as by
[`schur_complement!`](@ref). With a large enough workspace
([`reduce_block_workspace`](@ref)) it allocates nothing. It is fastest when `cols` is made of runs of consecutive entries.

A sparse `S` is reduced into its stored values: the upper-triangle entries `S[cols, cols]` must be in its pattern, which
may hold any other entries (the lower triangle of a diagonal block, say: they are not written). The pattern of
[`build_schur_pattern`](@ref) holds them for every eliminated block of its structure. Several reductions can share one
pattern, each with values of its own (`SparseMatrixCSC(m, n, colptr, rowval, nzval)` shares the pattern), for example
one per thread, summed at the end. An entry missing from the pattern is an `ArgumentError`, and `S` is then undefined.
"""
function reduce_block!(S::Union{Matrix{T}, SparseMatrixCSC{T}}, g_S::AbstractVector, E::AbstractMatrix, C::AbstractMatrix,
        b_e::AbstractVector, cols::AbstractVector{<:Integer}, ws::ReduceBlockWorkspace{T}) where T
    d = size(E, 1)
    m = length(cols)
    (size(E, 2) == d && size(C) == (d, m) && length(b_e) == d) ||
        throw(DimensionMismatch("E is $(size(E)), C $(size(C)), b_e $(length(b_e)) and cols $m: expected d × d, d × m, d and m"))
    size(ws.F, 1) < d && (ws.F = zeros(T, d, 3d); ws.z = zeros(T, d))
    if size(ws.W, 1) < d || size(ws.W, 2) < m
        dn, mn = max(d, size(ws.W, 1)), max(m, size(ws.W, 2))
        ws.W = zeros(T, dn, mn)
        ws.Ct = zeros(T, mn, dn)
        resize!(ws.runs, mn + 1)
    end
    m == 0 || (checkbounds(S, cols[1], cols[1]); checkbounds(S, cols[m], cols[m]); checkbounds(g_S, cols[m]))
    return dispatch_dim(s_de -> reduce_block_kernel!(S, g_S, E, C, b_e, cols, ws, s_de), d)
end

# E⁻¹ C into W and E⁻¹ b_e into z, by `inverter` as in `factor_eliminated!` (the stored-block reduction's checks)
@inline function solve_block!(inverter::F, ws::ReduceBlockWorkspace{T}, E, C, b_e, m::Int, ::StaticInt{D}) where {F, T, D}
    Es = SMatrix{D, D, T, D * D}(ntuple(Val(D * D)) do k
        i = (k - 1) % D + 1
        j = (k - 1) ÷ D + 1
        @inbounds T(i <= j ? E[i, j] : E[j, i])
    end)
    res = inverter(Es, one(T), zero(SVector{D, T}), ws.F)
    res.success || return false
    z = res.invH * SVector{D, T}(ntuple(i -> @inbounds(T(b_e[i])), Val(D)))
    @inbounds for i in 1:D
        ws.z[i] = z[i]
    end
    @inbounds for j in 1:m
        w = res.invH * SVector{D, T}(ntuple(i -> @inbounds(T(C[i, j])), Val(D)))
        for i in 1:D
            ws.W[i, j] = w[i]
        end
    end
    return true
end
function solve_block!(::typeof(inv_sym_block), ws::ReduceBlockWorkspace{T}, E, C, b_e, m::Int, d::Int) where T
    F = view(ws.F, 1:d, 1:d)
    @inbounds for j in 1:d, i in 1:j
        F[i, j] = E[i, j]
    end
    _, info = LinearAlgebra.LAPACK.potrf!('U', F)
    info == 0 || return false
    @inbounds for i in 1:d
        ratio = abs2(F[i, i]) / Float64(E[i, i])
        (isfinite(ratio) && ratio > singular_tol(T)) || return false
    end
    W = view(ws.W, 1:d, 1:m)
    copyto!(W, C)
    @inbounds for i in 1:d
        ws.z[i] = b_e[i]
    end
    LinearAlgebra.LAPACK.potrs!('U', F, W)
    LinearAlgebra.LAPACK.potrs!('U', F, reshape(view(ws.z, 1:d), d, 1))
    return true
end

# The same by the positive semi-definite fallback (psd_inverse.jl), with the block, its eigenvectors and its inverse side by
# side in F
function solve_block!(::typeof(inv_psd_damped), ws::ReduceBlockWorkspace{T}, E, C, b_e, m::Int, d::Int) where T
    A = view(ws.F, 1:d, 1:d)
    V = view(ws.F, 1:d, d + 1:2d)
    Einv = view(ws.F, 1:d, 2d + 1:3d)
    @inbounds for j in 1:d, i in 1:d
        A[i, j] = T(i <= j ? E[i, j] : E[j, i])
    end
    psd_inverse!(A, V, d) || return false
    @inbounds for j in 1:d, i in 1:d
        Einv[i, j] = psd_inverse_entry(A, V, i, j, d)
    end
    @inbounds for j in 1:m, i in 1:d
        acc = zero(T)
        for k in 1:d
            acc += Einv[i, k] * T(C[k, j])
        end
        ws.W[i, j] = acc
    end
    @inbounds for i in 1:d
        acc = zero(T)
        for k in 1:d
            acc += Einv[i, k] * T(b_e[k])
        end
        ws.z[i] = acc
    end
    return true
end

# S[s0 + i, j] -= Σₖ Ct[i, k] w[k] for i in lo:hi
@inline function subtract_run!(S::Matrix{T}, s0::Int, j::Int, Ct::Matrix{T}, W::Matrix{T}, jw::Int, lo::Int, hi::Int, ::StaticInt{D}) where {T, D}
    w = SVector{D, T}(ntuple(k -> @inbounds(W[k, jw]), Val(D)))
    @inbounds @simd ivdep for i in lo:hi
        S[s0 + i, j] -= sum(ntuple(k -> @inbounds(Ct[i, k] * w[k]), Val(D)))
    end  # COV_EXCL_LINE (the end of a @simd loop is never counted)
    return nothing
end
@inline function subtract_run!(S::Matrix{T}, s0::Int, j::Int, Ct::Matrix{T}, W::Matrix{T}, jw::Int, lo::Int, hi::Int, d::Int) where T
    @inbounds for k in 1:d
        w = W[k, jw]
        @simd ivdep for i in lo:hi
            S[s0 + i, j] -= Ct[i, k] * w
        end  # COV_EXCL_LINE (the end of a @simd loop is never counted)
    end
    return nothing
end
# The same into stored values: nz[s0 + i] -= Σₖ Ct[i, k] w[k] for i in lo:hi
@inline function subtract_run!(nz::Vector{T}, s0::Int, Ct::Matrix{T}, W::Matrix{T}, jw::Int, lo::Int, hi::Int, ::StaticInt{D}) where {T, D}
    w = SVector{D, T}(ntuple(k -> @inbounds(W[k, jw]), Val(D)))
    @inbounds @simd ivdep for i in lo:hi
        nz[s0 + i] -= sum(ntuple(k -> @inbounds(Ct[i, k] * w[k]), Val(D)))
    end  # COV_EXCL_LINE (the end of a @simd loop is never counted)
    return nothing
end
@inline function subtract_run!(nz::Vector{T}, s0::Int, Ct::Matrix{T}, W::Matrix{T}, jw::Int, lo::Int, hi::Int, d::Int) where T
    @inbounds for k in 1:d
        w = W[k, jw]
        @simd ivdep for i in lo:hi
            nz[s0 + i] -= Ct[i, k] * w
        end  # COV_EXCL_LINE (the end of a @simd loop is never counted)
    end
    return nothing
end

# The block solved (W = E⁻¹ C, z = E⁻¹ b_e), its coupling transposed into Ct, g_S reduced and the runs of `cols` found.
# Returns the number of runs, -1 (nothing written) if the block cannot be inverted.
@inline function prepare_block!(g_S, E, C, b_e, cols, ws::ReduceBlockWorkspace{T}, s_de::Union{StaticInt, Int}) where T
    m = length(cols)
    # A block that fails the Cholesky test is tried again by the positive semi-definite fallback (improvements.md item 42)
    (solve_block!(inv_sym_block, ws, E, C, b_e, m, s_de) || solve_block!(inv_psd_damped, ws, E, C, b_e, m, s_de)) || return -1
    Ct, z, runs = ws.Ct, ws.z, ws.runs
    nruns = 0
    @inbounds for j in 1:m
        acc = 0.0
        for k in 1:dimval(s_de)
            Ct[j, k] = C[k, j]
            acc += Float64(C[k, j]) * Float64(z[k])
        end
        g_S[cols[j]] -= acc
        if j == 1 || cols[j] != cols[j - 1] + 1
            nruns += 1
            runs[nruns] = j
        end
    end
    @inbounds runs[nruns + 1] = m + 1
    return nruns
end

function reduce_block_kernel!(S::Matrix{T}, g_S, E, C, b_e, cols, ws::ReduceBlockWorkspace{T}, s_de::Union{StaticInt, Int}) where T
    nruns = prepare_block!(g_S, E, C, b_e, cols, ws, s_de)
    nruns < 0 && return false
    Ct, W, runs = ws.Ct, ws.W, ws.runs
    @inbounds for q in 1:nruns, j in runs[q]:runs[q + 1] - 1
        cj = Int(cols[j])
        for p in 1:q
            lo = runs[p]
            subtract_run!(S, Int(cols[lo]) - lo, cj, Ct, W, j, lo, p == q ? j : runs[p + 1] - 1, s_de)
        end
    end
    return true
end

# The sparse target: each run of rows in a column of `S` is a run of its stored values, found by bisection from the
# previous run of the same column (the runs are in increasing rows)
function reduce_block_kernel!(S::SparseMatrixCSC{T}, g_S, E, C, b_e, cols, ws::ReduceBlockWorkspace{T}, s_de::Union{StaticInt, Int}) where T
    nruns = prepare_block!(g_S, E, C, b_e, cols, ws, s_de)
    nruns < 0 && return false
    Ct, W, runs = ws.Ct, ws.W, ws.runs
    nz, rv, cp = nonzeros(S), rowvals(S), S.colptr
    @inbounds for q in 1:nruns, j in runs[q]:runs[q + 1] - 1
        cj = Int(cols[j])
        k, kend = Int(cp[cj]), Int(cp[cj + 1]) - 1
        for p in 1:q
            lo = runs[p]
            hi = p == q ? j : runs[p + 1] - 1
            k = first_row_at_least(rv, Int(cols[lo]), k, kend)
            (k + hi - lo <= kend && rv[k] == cols[lo] && rv[k + hi - lo] == cols[hi]) ||
                throw(ArgumentError("Entries $(cols[lo]):$(cols[hi]) of column $cj are not all in the pattern of S"))
            subtract_run!(nz, k - lo, Ct, W, j, lo, hi, s_de)
            k += hi - lo + 1
        end
    end
    return true
end

# The first position in lo:hi of `rowval` (sorted) holding a row of at least `row` (hi + 1 if none)
@inline function first_row_at_least(rowval::AbstractVector, row::Int, lo::Int, hi::Int)
    hi += 1
    @inbounds while lo < hi
        mid = (lo + hi) >>> 1
        rowval[mid] < row ? (lo = mid + 1) : (hi = mid)
    end
    return lo
end
