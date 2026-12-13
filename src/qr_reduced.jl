# reduced_nrows(structure::SchurJacobianStructure) -> Int
# Number of rows of the reduced Jacobian `J̃`.
reduced_nrows(jst::SchurJacobianStructure) = jst.reduced_offsets[end] - 1

# free_block_pairs(structure::SchurJacobianStructure) -> Vector{Tuple{Int, Int}}
# Pairs of retained blocks coupled through a free group.
function free_block_pairs(jst::SchurJacobianStructure)
    pairs = Tuple{Int, Int}[]
    for t in jst.schur.neblocks + 1:jst.ntables
        rng = jst.table_ptr[t]:jst.table_ptr[t + 1] - 1
        for u2 in rng, u1 in first(rng):u2 - 1
            push!(pairs, (jst.entry_retained[u1], jst.entry_retained[u2]))
        end
    end
    return unique!(pairs)
end

# ------------------------------------------------------------------------------------------------------------------
# Back-substitution
# ------------------------------------------------------------------------------------------------------------------

# x_e may be wider than the factored tables (Float64 x_e of a Float32 system): the right-hand side is then accumulated
# in x_e's element type
function qr_backsubstitute_group!(
    x_e::AbstractVector{TX}, x_r::AbstractVector, F::Vector{T}, Fr::Vector{Float64}, jst::SchurJacobianStructure,
    ::Vector{Float64}, e_chunk::UnitRange{Int}, s_de::StaticInt{De}, pinv::Vector{Bool}, Fq::Vector{Float64}
) where {TX, T, De}
    st = jst.schur
    TA = promote_type(TX, T)
    @inbounds for e in e_chunk
        pinv[e] && (qr_pinv_backsubstitute!(x_e, x_r, F, Fr, jst, Fq, e, De); continue)
        M = jst.table_nrows[e]
        C = jst.table_ncols[e]
        off = jst.raw_offsets[e]
        ce = C - De - 1
        t = SVector{De, TA}(make_svec(Fr, jst.residual_offsets[e], s_de))   # q, Float64
        for u in jst.table_ptr[e]:jst.table_ptr[e + 1] - 1
            r = jst.entry_retained[u]
            ro = st.boffsets_r[r]
            cb = off + (jst.entry_col[u] - 1) * M
            for j in 1:Int(st.r_dims[r])
                t -= make_svec(F, cb + (j - 1) * M, s_de) * x_r[ro + j - 1]
            end
        end
        U = SMatrix{De, De, T, De * De}(ntuple(Val(De * De)) do idx
            i = (idx - 1) % De + 1
            j = (idx - 1) ÷ De + 1
            F[off + (ce + j - 1) * M + i - 1]
        end)
        xe = UpperTriangular(U) \ t
        eo = st.boffsets_e[e]
        for i in 1:De
            x_e[eo + i - 1] = xe[i]
        end
    end
    return nothing
end

function qr_backsubstitute_group!(
    x_e::AbstractVector, x_r::AbstractVector, F::Vector{T}, Fr::Vector{Float64}, jst::SchurJacobianStructure,
    tbuf::Vector{Float64}, e_chunk::UnitRange{Int}, de::Int, pinv::Vector{Bool}, Fq::Vector{Float64}
) where T
    st = jst.schur
    @inbounds for e in e_chunk
        pinv[e] && (qr_pinv_backsubstitute!(x_e, x_r, F, Fr, jst, Fq, e, de); continue)
        M = jst.table_nrows[e]
        C = jst.table_ncols[e]
        off = jst.raw_offsets[e]
        ce = C - de - 1
        qb = jst.residual_offsets[e]
        for i in 1:de
            tbuf[i] = Fr[qb + i - 1]
        end
        for u in jst.table_ptr[e]:jst.table_ptr[e + 1] - 1
            r = jst.entry_retained[u]
            ro = st.boffsets_r[r]
            cb = off + (jst.entry_col[u] - 1) * M
            for j in 1:Int(st.r_dims[r])
                xj = x_r[ro + j - 1]
                for i in 1:de
                    tbuf[i] -= F[cb + (j - 1) * M + i - 1] * xj
                end
            end
        end
        eo = st.boffsets_e[e]
        for i in de:-1:1
            acc = tbuf[i]
            for j in i + 1:de
                acc -= F[off + (ce + j - 1) * M + i - 1] * x_e[eo + j - 1]
            end
            x_e[eo + i - 1] = acc / F[off + (ce + i - 1) * M + i - 1]
        end
    end
    return nothing
end

# The least-norm x_e of a block factored by `qr_table_pinv!`: its top rows K (orthogonal, zero below its rank) and
# t = q - B x_r give x_e = Kᵀ diag(1 / ‖Kᵢ‖²) t, zero rows skipped
@noinline function qr_pinv_backsubstitute!(x_e::AbstractVector, x_r::AbstractVector, F::Vector{T}, Fr::Vector{Float64},
        jst::SchurJacobianStructure, t::Vector{Float64}, e::Int, de::Int) where T
    st = jst.schur
    @inbounds begin
        M = jst.table_nrows[e]
        off = jst.raw_offsets[e]
        ce = jst.table_ncols[e] - de - 1
        qb = jst.residual_offsets[e]
        for i in 1:de
            t[i] = Fr[qb + i - 1]
        end
        for u in jst.table_ptr[e]:jst.table_ptr[e + 1] - 1
            r = jst.entry_retained[u]
            ro = st.boffsets_r[r]
            cb = off + (jst.entry_col[u] - 1) * M
            for j in 1:Int(st.r_dims[r])
                xj = x_r[ro + j - 1]
                for i in 1:de
                    t[i] -= F[cb + (j - 1) * M + i - 1] * xj
                end
            end
        end
        eo = st.boffsets_e[e]
        for j in 1:de
            x_e[eo + j - 1] = zero(eltype(x_e))
        end
        for i in 1:de
            n2 = 0.0
            for j in 1:de
                n2 += abs2(Float64(F[off + (ce + j - 1) * M + i - 1]))
            end
            n2 > 0 || continue
            w = t[i] / n2
            for j in 1:de
                x_e[eo + j - 1] += F[off + (ce + j - 1) * M + i - 1] * w
            end
        end
    end
    return nothing
end

# backsubstitute!(x_e, x_r, ws::QRReductionWorkspace)
# Recover the eliminated variables `x_e = U⁻¹ (q - B x_r)` from the retained ones, per table.
function backsubstitute!(x_e::AbstractVector, x_r::AbstractVector, ws::QRReductionWorkspace{T}) where T
    jst = ws.structure
    st = jst.schur
    for g_idx in 1:nruns(st.e_dims)
        chunks = st.chunks[g_idx]
        threaded = qr_threaded(jst, length(chunks))
        dispatch_dim(runblocksize(st.e_dims, g_idx)) do s_de
            foreach_index(length(chunks), threaded) do k
                qr_backsubstitute_group!(x_e, x_r, ws.factored, ws.fres, jst, ws.scratch[k], chunks[k], s_de, ws.pinv, ws.pscratch64[k])
            end
        end
    end
    return nothing
end

# ------------------------------------------------------------------------------------------------------------------
# The reduced problem
# ------------------------------------------------------------------------------------------------------------------

# Call f(r) for every retained block, threaded over the disjoint column chunks
@inline function foreach_retained(f::F, jst::SchurJacobianStructure) where F
    chunks = jst.col_chunks
    foreach_index(length(chunks), qr_threaded(jst, length(chunks))) do k
        for r in chunks[k]
            f(r)
        end
    end
    return nothing
end

# Call f(i) for i in 1:n, threaded over K contiguous ranges: one threaded iteration per range, not per item.
@inline function foreach_range(f::F, n::Int, K::Int, threaded::Bool) where F
    K = max(min(K, n), 1)
    foreach_index(K, threaded) do k
        for i in (div((k - 1) * n, K) + 1):div(k * n, K)
            f(i)
        end
    end
    return nothing
end

@inline foreach_table(f::F, jst::SchurJacobianStructure) where F =
    foreach_range(f, jst.ntables, qr_nchunks(jst), qr_threaded(jst, min(jst.ntables, qr_nchunks(jst))))

# dot of n contiguous entries of a and b
@inline function dot_run(a::AbstractVector{T}, ia::Int, b::AbstractVector, ib::Int, n::Int) where T
    acc = zero(promote_type(T, eltype(b)))
    @inbounds for i in 0:n - 1
        acc += a[ia + i] * b[ib + i]
    end
    return acc
end
# The same, accumulated in Float64 whatever the element types (the squared column norms of a Float32 system's J,
# which every query returns in Float64); for Float64 vectors it is `dot_run`
@inline function dot_run64(a::AbstractVector, ia::Int, b::AbstractVector, ib::Int, n::Int)
    acc = 0.0
    @inbounds for i in 0:n - 1
        acc += Float64(a[ia + i]) * Float64(b[ib + i])
    end
    return acc
end

# reduced_mul!(y, ws::QRReductionWorkspace, v)
# `y = J̃ v`.
function reduced_mul!(y::AbstractVector, ws::QRReductionWorkspace, v::AbstractVector)
    jst = ws.structure
    st = jst.schur
    F = ws.factored
    length(y) == reduced_nrows(jst) || throw(DimensionMismatch("y has length $(length(y)), expected $(reduced_nrows(jst))"))
    length(v) == st.nr || throw(DimensionMismatch("v has length $(length(v)), expected $(st.nr)"))
    foreach_table(jst) do t
        @inbounds begin
            M = jst.table_nrows[t]
            top = jst.table_top[t]
            off = jst.raw_offsets[t]
            yo = jst.reduced_offsets[t]
            n = M - top
            for i in 0:n - 1
                y[yo + i] = zero(eltype(y))
            end
            for u in jst.table_ptr[t]:jst.table_ptr[t + 1] - 1
                r = jst.entry_retained[u]
                ro = st.boffsets_r[r]
                cb = off + (jst.entry_col[u] - 1) * M + top
                for j in 1:Int(st.r_dims[r])
                    vj = v[ro + j - 1]
                    c0 = cb + (j - 1) * M
                    for i in 0:n - 1
                        y[yo + i] += F[c0 + i] * vj
                    end
                end
            end
        end
    end
    return y
end

# reduced_tmul!(g, ws::QRReductionWorkspace, w)
# `g = J̃ᵀ w`.
function reduced_tmul!(g::AbstractVector, ws::QRReductionWorkspace, w::AbstractVector)
    jst = ws.structure
    st = jst.schur
    F = ws.factored
    length(g) == st.nr || throw(DimensionMismatch("g has length $(length(g)), expected $(st.nr)"))
    length(w) == reduced_nrows(jst) || throw(DimensionMismatch("w has length $(length(w)), expected $(reduced_nrows(jst))"))
    foreach_retained(jst) do r
        @inbounds begin
            ro = st.boffsets_r[r]
            dr = Int(st.r_dims[r])
            for j in 0:dr - 1
                g[ro + j] = zero(eltype(g))
            end
            for k in jst.retained_ptr[r]:jst.retained_ptr[r + 1] - 1
                u = jst.retained_entry[k]
                t = jst.entry_table[u]
                M = jst.table_nrows[t]
                top = jst.table_top[t]
                cb = jst.raw_offsets[t] + (jst.entry_col[u] - 1) * M + top
                wo = jst.reduced_offsets[t]
                for j in 1:dr
                    g[ro + j - 1] += dot_run(F, cb + (j - 1) * M, w, wo, M - top)
                end
            end
        end
    end
    return g
end

# reduced_residual!(rt, ws::QRReductionWorkspace)
# `r̃`, in the row order of the reduced problem.
function reduced_residual!(rt::AbstractVector, ws::QRReductionWorkspace)
    jst = ws.structure
    Fr = ws.fres
    length(rt) == reduced_nrows(jst) || throw(DimensionMismatch("rt has length $(length(rt)), expected $(reduced_nrows(jst))"))
    foreach_table(jst) do t
        @inbounds begin
            M = jst.table_nrows[t]
            top = jst.table_top[t]
            cb = jst.residual_offsets[t] + top
            ro = jst.reduced_offsets[t]
            for i in 0:M - top - 1
                rt[ro + i] = Fr[cb + i]
            end
        end
    end
    return rt
end

# reduced_jacobian!(Jt::AbstractMatrix, rt::AbstractVector, ws::QRReductionWorkspace)
# Write the reduced problem densely: `Jt = J̃` (`reduced_nrows × nr`) and `rt = r̃`.
function reduced_jacobian!(Jt::AbstractMatrix, rt::AbstractVector, ws::QRReductionWorkspace)
    jst = ws.structure
    st = jst.schur
    F = ws.factored
    size(Jt) == (reduced_nrows(jst), st.nr) || throw(DimensionMismatch("Jt has size $(size(Jt)), expected $((reduced_nrows(jst), st.nr))"))
    length(rt) == reduced_nrows(jst) || throw(DimensionMismatch("rt has length $(length(rt)), expected $(reduced_nrows(jst))"))
    fill!(Jt, zero(eltype(Jt)))
    reduced_residual!(rt, ws)
    foreach_table(jst) do t
        @inbounds begin
            M = jst.table_nrows[t]
            top = jst.table_top[t]
            off = jst.raw_offsets[t]
            yo = jst.reduced_offsets[t]
            for u in jst.table_ptr[t]:jst.table_ptr[t + 1] - 1
                r = jst.entry_retained[u]
                ro = st.boffsets_r[r]
                cb = off + (jst.entry_col[u] - 1) * M + top
                for j in 1:Int(st.r_dims[r]), i in 0:M - top - 1
                    Jt[yo + i, ro + j - 1] = F[cb + (j - 1) * M + i]
                end
            end
        end
    end
    return Jt
end

# Number of reduced rows in each column of retained block r: the bottom rows of every table coupled to r
@inline function reduced_column_height(jst::SchurJacobianStructure, r::Int)
    h = 0
    @inbounds for k in jst.retained_ptr[r]:jst.retained_ptr[r + 1] - 1
        t = jst.entry_table[jst.retained_entry[k]]
        h += jst.table_nrows[t] - jst.table_top[t]
    end
    return h
end

# build_reduced_jacobian_pattern(structure::SchurJacobianStructure, ::Type{T}=Float64) -> SparseMatrixCSC{T, Int}
# The sparsity pattern of `J̃`, values zero. Each column of retained block r stores the reduced rows of every table
# coupled to r, tables in ascending order (the entries of r in `retained_entry` are ascending, hence so are their
# tables and their rows), so the fill finds a run's position by counting, without index arrays.
function build_reduced_jacobian_pattern(jst::SchurJacobianStructure, ::Type{T}=Float64) where T
    st = jst.schur
    colptr = Vector{Int}(undef, st.nr + 1)
    colptr[1] = 1
    for r in 1:st.nrblocks
        h = reduced_column_height(jst, r)
        ro = st.boffsets_r[r]
        for j in 0:Int(st.r_dims[r]) - 1
            colptr[ro + j + 1] = colptr[ro + j] + h
        end
    end
    rowval = Vector{Int}(undef, colptr[end] - 1)
    for r in 1:st.nrblocks, j in 0:Int(st.r_dims[r]) - 1
        p = colptr[st.boffsets_r[r] + j]
        for k in jst.retained_ptr[r]:jst.retained_ptr[r + 1] - 1
            t = jst.entry_table[jst.retained_entry[k]]
            for i in 0:jst.table_nrows[t] - jst.table_top[t] - 1
                rowval[p] = jst.reduced_offsets[t] + i
                p += 1
            end
        end
    end
    return SparseMatrixCSC(reduced_nrows(jst), st.nr, colptr, rowval, zeros(T, length(rowval)))
end

# Check, before any work, that Jt has the pattern of build_reduced_jacobian_pattern: its size, the height of every
# column, and the first row of every run (one run per table and column). Rows inside a run are not checked.
function check_reduced_jacobian_pattern(Jt::SparseMatrixCSC, jst::SchurJacobianStructure)
    st = jst.schur
    size(Jt) == (reduced_nrows(jst), st.nr) || throw(DimensionMismatch("Jt has size $(size(Jt)), expected $((reduced_nrows(jst), st.nr))"))
    colptr, rowval = Jt.colptr, Jt.rowval
    @inbounds for r in 1:st.nrblocks
        h = reduced_column_height(jst, r)
        for c in st.boffsets_r[r]:st.boffsets_r[r] + Int(st.r_dims[r]) - 1
            colptr[c + 1] - colptr[c] == h || throw(ArgumentError("Jt does not have the pattern of build_reduced_jacobian_pattern: column $c stores $(colptr[c + 1] - colptr[c]) entries, expected $h"))
            p = Int(colptr[c])
            for k in jst.retained_ptr[r]:jst.retained_ptr[r + 1] - 1
                t = jst.entry_table[jst.retained_entry[k]]
                n = jst.table_nrows[t] - jst.table_top[t]
                n == 0 || rowval[p] == jst.reduced_offsets[t] || throw(ArgumentError("Jt does not have the pattern of build_reduced_jacobian_pattern: column $c stores row $(rowval[p]), expected $(jst.reduced_offsets[t])"))
                p += n
            end
        end
    end
    return nothing
end

# reduced_jacobian!(Jt::SparseMatrixCSC, rt::AbstractVector, ws::QRReductionWorkspace)
# Sparse form: write `J̃` into `Jt.nzval` (the pattern of build_reduced_jacobian_pattern) and `rt = r̃`.
function reduced_jacobian!(Jt::SparseMatrixCSC, rt::AbstractVector, ws::QRReductionWorkspace)
    jst = ws.structure
    st = jst.schur
    F = ws.factored
    check_reduced_jacobian_pattern(Jt, jst)
    reduced_residual!(rt, ws)
    nzval = Jt.nzval
    colptr = Jt.colptr
    # Threaded by retained column ownership: each chunk writes the stored entries of its own columns
    foreach_retained(jst) do r
        @inbounds begin
            ro = st.boffsets_r[r]
            dr = Int(st.r_dims[r])
            p = 0                                    # position of this table's run within each column of r
            for k in jst.retained_ptr[r]:jst.retained_ptr[r + 1] - 1
                u = jst.retained_entry[k]
                t = jst.entry_table[u]
                M = jst.table_nrows[t]
                top = jst.table_top[t]
                n = M - top
                cb = jst.raw_offsets[t] + (jst.entry_col[u] - 1) * M + top
                for j in 0:dr - 1
                    q = Int(colptr[ro + j]) + p
                    c0 = cb + j * M
                    for i in 0:n - 1
                        nzval[q + i] = F[c0 + i]
                    end
                end
                p += n
            end
        end
    end
    return Jt
end

# Contributions of entry u2 (table t, retained block r2) to g_S[r2] and to block column r2 of S, through every
# entry u1 <= u2 of the same table (entries are sorted by retained block within a table, so r1 <= r2).
# `slot(u1, row, col)` returns the index in `Sv` of S[row of r1, col of r2].
@inline function accumulate_qr_entry!(slot::Fs, Sv::AbstractArray{T}, g_S::AbstractVector, F::Vector{T}, Fr::Vector{Float64},
                                      jst::SchurJacobianStructure, u2::Int) where {Fs, T}
    st = jst.schur
    @inbounds begin
        t = jst.entry_table[u2]
        M = jst.table_nrows[t]
        top = jst.table_top[t]
        n = M - top
        off = jst.raw_offsets[t] + top
        r2 = jst.entry_retained[u2]
        dr2 = Int(st.r_dims[r2])
        ro2 = st.boffsets_r[r2]
        cb2 = off + (jst.entry_col[u2] - 1) * M
        rb = jst.residual_offsets[t] + top
        for j in 1:dr2
            g_S[ro2 + j - 1] += dot_run(F, cb2 + (j - 1) * M, Fr, rb, n)   # in Float64 from the Float64 r̃
        end
        for u1 in jst.table_ptr[t]:u2
            dr1 = Int(st.r_dims[jst.entry_retained[u1]])
            cb1 = off + (jst.entry_col[u1] - 1) * M
            base = slot(u1)
            for col in 1:dr2
                nrow = u1 == u2 ? col : dr1      # diagonal block: upper triangle only
                for row in 1:nrow
                    Sv[base(row, col)] += dot_run(F, cb1 + (row - 1) * M, F, cb2 + (col - 1) * M, n)
                end
            end
        end
    end
    return nothing
end

# reduced_normal_dense!(S, g_S, ws::QRReductionWorkspace)
# Overwrite the upper triangle of `S` with `J̃ᵀJ̃` and `g_S` with `J̃ᵀr̃`.
function reduced_normal_dense!(S::Matrix{T}, g_S::AbstractVector, ws::QRReductionWorkspace{T}) where T
    jst = ws.structure
    st = jst.schur
    F = ws.factored
    size(S) == (st.nr, st.nr) || throw(DimensionMismatch("S has size $(size(S)), expected $((st.nr, st.nr))"))
    length(g_S) == st.nr || throw(DimensionMismatch("g_S has length $(length(g_S)), expected $(st.nr)"))
    nr = st.nr
    foreach_retained(jst) do r2
        @inbounds begin
            ro2 = st.boffsets_r[r2]
            dr2 = Int(st.r_dims[r2])
            for col in ro2:ro2 + dr2 - 1
                for row in 1:nr
                    S[row, col] = zero(T)
                end
                g_S[col] = zero(eltype(g_S))
            end
            for k in jst.retained_ptr[r2]:jst.retained_ptr[r2 + 1] - 1
                u2 = jst.retained_entry[k]
                accumulate_qr_entry!(S, g_S, F, ws.fres, jst, u2) do u1
                    base = (ro2 - 2) * nr + st.boffsets_r[jst.entry_retained[u1]] - 1
                    (row, col) -> base + (col * nr) + row     # linear index of S[ro1 + row - 1, ro2 + col - 1]
                end
            end
        end
    end
    return true
end

# reduced_normal_sparse!(S::SparseMatrixCSC, g_S, ws::QRReductionWorkspace, pattern)
# Sparse counterpart of [`reduced_normal_dense!`](@ref), writing `S.nzval`.
function reduced_normal_sparse!(S::SparseMatrixCSC{T}, g_S::AbstractVector, ws::QRReductionWorkspace{T}, pattern::NamedTuple) where T
    jst = ws.structure
    st = jst.schur
    F = ws.factored
    size(S) == (st.nr, st.nr) || throw(DimensionMismatch("S has size $(size(S)), expected $((st.nr, st.nr))"))
    length(g_S) == st.nr || throw(DimensionMismatch("g_S has length $(length(g_S)), expected $(st.nr)"))
    nzval = S.nzval
    S_colptr = S.colptr
    block_colptr = pattern.block_colptr
    block_rowval = pattern.block_rowval
    block_row_offsets = pattern.block_row_offsets
    col_heights = pattern.col_heights
    foreach_retained(jst) do r2
        @inbounds begin
            ro2 = st.boffsets_r[r2]
            dr2 = Int(st.r_dims[r2])
            for i in S_colptr[ro2]:S_colptr[ro2 + dr2] - 1
                nzval[i] = zero(T)
            end
            for col in ro2:ro2 + dr2 - 1
                g_S[col] = zero(eltype(g_S))
            end
            col_base = Int(S_colptr[ro2])
            stride = col_heights[r2]
            b_lo = Int(block_colptr[r2])
            b_hi = Int(block_colptr[r2 + 1]) - 1
            for k in jst.retained_ptr[r2]:jst.retained_ptr[r2 + 1] - 1
                u2 = jst.retained_entry[k]
                accumulate_qr_entry!(nzval, g_S, F, ws.fres, jst, u2) do u1
                    r1 = jst.entry_retained[u1]
                    rng = b_lo:b_hi
                    idx = searchsortedfirst(view(block_rowval, rng), r1)
                    (idx <= length(rng) && block_rowval[rng[idx]] == r1) || throw_missing_block(r1, r2)
                    row_offset = block_row_offsets[rng[idx]]
                    (row, col) -> col_base + (col - 1) * stride + row_offset + row - 1
                end
            end
        end
    end
    return true
end

# reduced_diagonal_blocks!(D::AbstractVector, ws::QRReductionWorkspace)
# The diagonal blocks of `J̃ᵀJ̃`, one full `d_r × d_r` block per retained block.
function reduced_diagonal_blocks!(D::AbstractVector{T}, ws::QRReductionWorkspace{T}) where T
    jst = ws.structure
    st = jst.schur
    F = ws.factored
    length(D) == jst.doffsets[end] - 1 || throw(DimensionMismatch("D has length $(length(D)), expected $(jst.doffsets[end] - 1)"))
    foreach_retained(jst) do r
        @inbounds begin
            dr = Int(st.r_dims[r])
            d0 = jst.doffsets[r]
            for i in d0:d0 + dr * dr - 1
                D[i] = zero(T)
            end
            for k in jst.retained_ptr[r]:jst.retained_ptr[r + 1] - 1
                u = jst.retained_entry[k]
                t = jst.entry_table[u]
                M = jst.table_nrows[t]
                top = jst.table_top[t]
                cb = jst.raw_offsets[t] + top + (jst.entry_col[u] - 1) * M
                for col in 1:dr, row in 1:col
                    D[d0 + (col - 1) * dr + row - 1] += dot_run(F, cb + (row - 1) * M, F, cb + (col - 1) * M, M - top)
                end
            end
            for col in 1:dr, row in col + 1:dr
                D[d0 + (col - 1) * dr + row - 1] = D[d0 + (row - 1) * dr + col - 1]
            end
        end
    end
    return D
end

# ------------------------------------------------------------------------------------------------------------------
# Quantities of the full problem, from the raw or the factored tables
# ------------------------------------------------------------------------------------------------------------------

table_data(J::SchurBlockJacobian) = J.data
table_data(ws::QRReductionWorkspace) = ws.factored
# Where table t starts in `table_data`, and its residual column in `residual_data`: neither the raw nor the factored
# tables hold a residual column (it is in the Float64 vectors J.r and ws.fres, at the same offsets)
@inline table_start(J::SchurBlockJacobian, t::Int) = @inbounds J.structure.raw_offsets[t]
@inline table_start(ws::QRReductionWorkspace, t::Int) = @inbounds ws.structure.raw_offsets[t]
@inline residual_data(J::SchurBlockJacobian) = J.r
@inline residual_data(ws::QRReductionWorkspace) = ws.fres
@inline residual_start(J::SchurBlockJacobian, t::Int) = @inbounds J.structure.residual_offsets[t]
@inline residual_start(ws::QRReductionWorkspace, t::Int) = @inbounds ws.structure.residual_offsets[t]

const SchurTables{T} = Union{SchurBlockJacobian{T}, QRReductionWorkspace{T}}

# f(col_base_index) summed over every column of retained block r, in every table, over all rows of the table
@inline function sum_retained_columns!(out::AbstractVector, src, r::Int, colfun::Fc) where Fc
    jst = src.structure
    st = jst.schur
    @inbounds begin
        ro = st.boffsets_r[r]
        dr = Int(st.r_dims[r])
        for j in 0:dr - 1
            out[ro + j] = zero(eltype(out))
        end
        for k in jst.retained_ptr[r]:jst.retained_ptr[r + 1] - 1
            u = jst.retained_entry[k]
            t = jst.entry_table[u]
            M = jst.table_nrows[t]
            cb = table_start(src, t) + (jst.entry_col[u] - 1) * M
            rb = residual_start(src, t)
            for j in 1:dr
                out[ro + j - 1] += colfun(cb + (j - 1) * M, rb, M)
            end
        end
    end
    return nothing
end

@inline function foreach_eliminated_column(f::Ff, src) where Ff
    jst = src.structure
    st = jst.schur
    foreach_range(st.neblocks, qr_nchunks(jst), qr_threaded(jst, min(st.neblocks, qr_nchunks(jst)))) do e
        @inbounds begin
            M = jst.table_nrows[e]
            C = jst.table_ncols[e]
            off = table_start(src, e)
            de = Int(st.e_dims[e])
            eo = st.nr + st.boffsets_e[e]
            for k in 1:de
                f(eo + k - 1, off + (C - de - 2 + k) * M, residual_start(src, e), M)
            end
        end
    end
    return nothing
end

# jtr!(g, src::Union{SchurBlockJacobian, QRReductionWorkspace})
# The gradient `g = Jᵀr` of the full problem, `[g_r; g_e]`.
function jtr!(g::AbstractVector, src::SchurTables)
    jst = src.structure
    D, R = table_data(src), residual_data(src)
    length(g) == jst.schur.nr + sum(Int, jst.schur.e_dims; init=0) || throw(DimensionMismatch("g has length $(length(g)), expected $(jst.schur.nr + sum(Int, jst.schur.e_dims; init=0))"))
    colfun = (cb, rb, M) -> dot_run(D, cb, R, rb, M)
    foreach_retained(r -> sum_retained_columns!(g, src, r, colfun), jst)
    foreach_eliminated_column((i, cb, rb, M) -> (@inbounds g[i] = dot_run(D, cb, R, rb, M)), src)
    return g
end

# jtj_diag!(d, src::Union{SchurBlockJacobian, QRReductionWorkspace})
# The squared column norms of `J`, i.e. `diag(JᵀJ)`, `[d_r; d_e]`.
function jtj_diag!(dg::AbstractVector, src::SchurTables)
    jst = src.structure
    D = table_data(src)
    length(dg) == jst.schur.nr + sum(Int, jst.schur.e_dims; init=0) || throw(DimensionMismatch("d has length $(length(dg)), expected $(jst.schur.nr + sum(Int, jst.schur.e_dims; init=0))"))
    colfun = (cb, rb, M) -> dot_run64(D, cb, D, cb, M)
    foreach_retained(r -> sum_retained_columns!(dg, src, r, colfun), jst)
    foreach_eliminated_column((i, cb, rb, M) -> (@inbounds dg[i] = dot_run64(D, cb, D, cb, M)), src)
    return dg
end

# jtj_quadform(src::Union{SchurBlockJacobian, QRReductionWorkspace}, v) -> Real
# `‖J v‖² = vᵀ(JᵀJ)v` for `v = [v_r; v_e]`, from the tables.
function jtj_quadform(src::SchurTables{T}, v::AbstractVector) where T
    jst = src.structure
    st = jst.schur
    D = table_data(src)
    length(v) == st.nr + sum(Int, st.e_dims; init=0) || throw(DimensionMismatch("v has length $(length(v)), expected $(st.nr + sum(Int, st.e_dims; init=0))"))
    total = zero(promote_type(T, eltype(v)))
    for t in 1:jst.ntables
        total += table_quadratic(D, table_start(src, t), jst, v, t, total)
    end
    return total
end

function table_quadratic(D::Vector{T}, off::Int, jst::SchurJacobianStructure, v::AbstractVector, t::Int, z::Tacc) where {T, Tacc}
    st = jst.schur
    part = zero(z)
    @inbounds begin
        M = jst.table_nrows[t]
        C = jst.table_ncols[t]
        de = t <= st.neblocks ? Int(st.e_dims[t]) : 0
        eo = t <= st.neblocks ? st.nr + st.boffsets_e[t] : 0
        urng = jst.table_ptr[t]:jst.table_ptr[t + 1] - 1
        for i in 1:M
            yi = zero(z)
            for u in urng
                r = jst.entry_retained[u]
                ro = st.boffsets_r[r]
                cb = off + (jst.entry_col[u] - 1) * M + i - 1
                for j in 1:Int(st.r_dims[r])
                    yi += D[cb + (j - 1) * M] * v[ro + j - 1]
                end
            end
            cb = off + (C - de - 1) * M + i - 1
            for k in 1:de
                yi += D[cb + (k - 1) * M] * v[eo + k - 1]
            end
            part += abs2(yi)
        end
    end
    return part
end
