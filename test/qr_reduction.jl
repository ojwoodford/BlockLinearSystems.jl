using Random, LinearAlgebra, SparseArrays, StaticArrays, Static, Test, BlockLinearSystems
using BlockLinearSystems: trial_workspace, QRReductionWorkspace, reduce_qr!, schur_jacobian_bytes, reduced_nrows, reduced_jacobian!, backsubstitute!   # internal: the kernels, withdrawn from the exports by EL6
using BlockLinearSystems: coupling_entry, eliminated_block, coupling_block   # internal: withdrawn from the exports by EL4
using Polyester   # BlockLinearSystems' kernels thread only with Polyester loaded
include("fixtures/load.jl")
using Main.QRFixtures, Main.AllocFixtures

# The QR elimination kernel. Test problems come from fixtures/QRFixtures.jl.

# U, B and q of table e (the top d_e rows), and the rows below U in the eliminated columns. The factored tables have
# the raw layout (no residual column); q = (Qᵀr)[1:d_e] is in the Float64 `fres` (SP-B6)
function qr_factors(ws::QRReductionWorkspace, e)
    jst = ws.structure
    M, C, de = jst.table_nrows[e], jst.table_ncols[e], jst.table_top[e]
    Tm = reshape(ws.factored[jst.raw_offsets[e]:jst.raw_offsets[e+1]-1], M, C - 1)
    q = ws.fres[jst.residual_offsets[e] .+ (0:de-1)]
    return (U = Tm[1:de, C-de:C-1], B = Tm[1:de, 1:C-de-1], q, below = Tm[de+1:M, C-de:C-1])
end

@testset "QR kernel: UᵀU = E + λ diag(s_e), UᵀB = C, Uᵀq = b_e (E2)" begin
    for T in (Float64, Float32)
        rng = Random.Xoshiro(21)
        tol = T === Float64 ? 1e-11 : 1e-4
        for p in qr_problems(T), lambda in (0.0, 0.4)
            J = p.J
            jst = J.structure
            st = jst.schur
            nr, n = st.nr, size(p.Jf, 2)
            sc_e = qr_scaling(p, rng)[nr+1:n]
            ws = QRReductionWorkspace(J)
            @test reduce_qr!(ws, J, sc_e, lambda)
            @test ws.failed_block[] == 0
            row = 0
            for e in 1:st.neblocks
                de, m = Int(st.e_dims[e]), jst.e_rows[e]
                rows = row+1:row+m
                ecols = nr .+ st.boffsets_e[e] .+ (0:de-1)
                rcols = reduce(vcat, [st.boffsets_r[r] .+ (0:Int(st.r_dims[r])-1) for r in jst.entry_retained[jst.table_ptr[e]:jst.table_ptr[e+1]-1]]; init=Int[])
                Je, Jr, re = Float64.(p.Jf[rows, ecols]), Float64.(p.Jf[rows, rcols]), Float64.(p.rf[rows])
                f = qr_factors(ws, e)
                U = Float64.(f.U)
                @test istriu(f.U) && all(iszero, f.below)
                E = Je' * Je + lambda * Diagonal(Float64.(sc_e[st.boffsets_e[e] .+ (0:de-1)]))
                @test norm(U' * U - E) <= tol * norm(E)
                @test norm(U' * Float64.(f.B) - Je' * Jr) <= tol * norm(Je) * norm(Jr)
                @test norm(U' * Float64.(f.q) - Je' * re) <= tol * norm(Je) * norm(re)
                row += m
            end
            # Free tables are copied unchanged
            for t in st.neblocks+1:jst.ntables
                M, C = jst.table_nrows[t], jst.table_ncols[t]
                Tf = reshape(ws.factored[jst.raw_offsets[t]:jst.raw_offsets[t+1]-1], M, C - 1)
                @test Tf == reshape(J.data[jst.raw_offsets[t]:jst.raw_offsets[t+1]-1], M, C - 1)
                @test ws.fres[jst.residual_offsets[t]:jst.residual_offsets[t+1]-1] == J.r[jst.residual_offsets[t]:jst.residual_offsets[t+1]-1]   # not narrowed
            end
        end
    end
end

# The reduced system and back-substitution of the pseudo-inverse elimination (improvements.md item 42), from the dense
# tables in Float64: per eliminated block, its damped rows [E; √(λ s_e)] and P the projection onto their range, less the
# directions of squared singular value at most singular_tol(T) times the largest
function pinv_reference(J::SchurBlockJacobian{T}, sc_e, lambda, x_r) where T
    jst = J.structure
    st = jst.schur
    nr = st.nr
    Jd, rd = Float64.(qr_dense(J)), Float64.(qr_dense_r(J))
    S, g, x_e = zeros(nr, nr), zeros(nr), zeros(size(Jd, 2) - nr)
    row = 0
    for t in 1:jst.ntables
        m = t <= st.neblocks ? jst.e_rows[t] : jst.free_rows[t - st.neblocks]
        rows = row+1:row+m
        row += m
        Ct, rt = Jd[rows, 1:nr], rd[rows]
        if t <= st.neblocks
            ecols = st.boffsets_e[t] .+ (0:Int(st.e_dims[t])-1)
            de = length(ecols)
            E = [Jd[rows, nr .+ ecols]; Diagonal(sqrt.(lambda .* Float64.(sc_e[ecols])))]
            Ct, rt = [Ct; zeros(de, nr)], [rt; zeros(de)]
            Ep = pinv(E; rtol = sqrt(BlockLinearSystems.singular_tol(T)))
            x_e[ecols] = Ep * (rt - Ct * x_r)
            Ct, rt = Ct - E * (Ep * Ct), rt - E * (Ep * rt)
        end
        S += Ct' * Ct
        g += Ct' * rt
    end
    return S, g, x_e
end

@testset "Rank-deficient blocks: the pseudo-inverse; non-finite ones fail, naming the block (E4, item 42)" begin
    for T in (Float64, Float32), de in (1, 2, 6, 12)
        rng = Random.Xoshiro(de)
        tol = T === Float64 ? 1e-10 : 2e-4
        r_dims, e_dims, couplings = [6, 6], [de, de, de], [[1, 2], [1], [2]]
        cases = (
            ("under-determined", [2de + 2, de + 2, max(de - 1, 1)], (J, e) -> nothing, de > 1),
            ("duplicated column", [2de + 2, de + 2, de + 3], (J, e) -> (E = eliminated_block(J, e); E[:, end] .= E[:, 1]), de > 1),
            ("zero block", [2de + 2, de + 2, de + 3], (J, e) -> (eliminated_block(J, e) .= 0), true),
        )
        for (name, e_rows, spoil!, applicable) in cases
            applicable || continue
            p = QRTestProblem(name, rng, T, r_dims, e_dims, couplings, e_rows)
            J = p.J
            jst = J.structure
            spoil!(J, 3)
            n = size(p.Jf, 2)
            ws = QRReductionWorkspace(J)
            Jt, rt = zeros(T, reduced_nrows(jst), 12), zeros(reduced_nrows(jst))
            x_r, x_e = randn(rng, 12), zeros(n - 12)
            # Undamped, and damped with a zero scaling on some of block 3's entries
            sc0 = ones(T, n - 12)
            sc0[2de .+ (1:2:de)] .= 0
            for (sc_e, lambda) in ((ones(T, n - 12), 0.0), (sc0, 0.1))
                @test reduce_qr!(ws, J, sc_e, lambda)
                @test ws.failed_block[] == 0
                # (damped, only the zero block stays rank deficient: the other two have damping on enough columns)
                @test ws.pinv == [false, false, lambda == 0 || name == "zero block"]
                reduced_jacobian!(Jt, rt, ws)
                S, g, xref = pinv_reference(J, sc_e, lambda, x_r)
                @test norm(Float64.(Jt)' * Jt - S) <= tol * norm(S)
                @test norm(Float64.(Jt)' * rt - g) <= tol * norm(Jt) * norm(rt)
                backsubstitute!(x_e, x_r, ws)
                @test norm(x_e - xref) <= tol * norm(xref)
                # The factored tables are still an orthogonal transform of the original: the gradient is unchanged
                @test BlockLinearSystems.jtr!(zeros(n), ws) ≈ BlockLinearSystems.jtr!(zeros(n), J) rtol = tol
            end
            # A damping too small to tell from rounding, on a rank-deficient block: its reduced rows would not fit
            if name == "duplicated column"
                @test !reduce_qr!(ws, J, ones(T, n - 12), 1e-40)
                @test ws.failed_block[] == 3
            end
            # No allocation, the fallback included
            @test (@allocated reduce_qr!(ws, J, sc0, 0.1)) == 0
            @test (@allocated backsubstitute!(x_e, x_r, ws)) == 0
        end
        # A NaN or Inf anywhere in one table fails that block, damped or not; the lowest failing block wins
        for bad in (T(NaN), T(Inf))
            p = QRTestProblem("non-finite", rng, T, r_dims, e_dims, couplings, [2de + 2, de + 2, de + 3])
            coupling_block(p.J, coupling_entry(p.J.structure, 3, 2))[1, 1] = bad
            ws = QRReductionWorkspace(p.J)
            @test !reduce_qr!(ws, p.J, ones(T, 3de), 0.5)
            @test ws.failed_block[] == 3
            eliminated_block(p.J, 2)[1, 1] = bad
            @test !reduce_qr!(ws, p.J, ones(T, 3de), 0)
            @test ws.failed_block[] == 2
            # and a finite one whose square overflows
            eliminated_block(p.J, 1)[1, 1] = floatmax(T)
            @test !reduce_qr!(ws, p.J, ones(T, 3de), 0)
            @test ws.failed_block[] == 1
        end
    end
end

@testset "reduce_qr! checks its arguments (E2)" begin
    p = qr_problems(Float64)[2]
    n_e = size(p.Jf, 2) - p.J.structure.schur.nr
    ws = QRReductionWorkspace(p.J)
    other = SchurBlockJacobian{Float64, Matrix{Float64}}(SchurJacobianStructure(p.J.structure.schur, p.J.structure.e_rows))
    @test_throws ArgumentError reduce_qr!(ws, other, ones(n_e), 0.1)
    @test_throws DimensionMismatch reduce_qr!(ws, p.J, ones(n_e + 1), 0.1)
    @test reduce_qr!(ws, p.J, ones(n_e), 1)              # any real λ
    # λ and the scaling must be finite and non-negative; they are checked before any table is written (AB5)
    for (sc, lambda) in ((ones(n_e), -0.1), (ones(n_e), NaN), (ones(n_e), Inf),
                         ([fill(1.0, n_e - 1); -1.0], 0.1), ([NaN; ones(n_e - 1)], 0.1), ([ones(n_e - 1); Inf], 0.1))
        fill!(ws.factored, 7.0)
        @test_throws ArgumentError reduce_qr!(ws, p.J, sc, lambda)
        @test all(==(7.0), ws.factored)
    end
    @test reduce_qr!(ws, p.J, zeros(n_e), 0.0)           # zero is allowed
end

reduce_allocs(ws, J, sc, lambda) = @allocated reduce_qr!(ws, J, sc, lambda)

@testset "Re-reduction with a sequence of λ equals fresh reductions, without allocating (E2)" begin
    for T in (Float64, Float32), p in qr_problems(T)
        rng = Random.Xoshiro(11)
        J = p.J
        jst = J.structure
        nr, n = jst.schur.nr, size(p.Jf, 2)
        sc_e = qr_scaling(p, rng)[nr+1:n]
        raw, rawr = copy(J.data), copy(J.r)
        ws = QRReductionWorkspace(J)
        reduce_qr!(ws, J, sc_e, T(0.1))                       # warm-up
        for lambda in T.((2.0, 0.0, 0.5, 1e-3))
            reduce_qr!(ws, J, sc_e, lambda)
            fresh = QRReductionWorkspace(J)
            @test reduce_qr!(fresh, J, sc_e, lambda)
            @test ws.factored == fresh.factored && ws.fres == fresh.fres
        end
        @test J.data == raw && J.r == rawr                    # the raw tables are kept
        # No allocation, serial or threaded (R2; bounded when threaded on Julia 1.10)
        for minwork in (typemax(Int), 0)
            Jm = with_min_work(J, minwork)
            wsm = QRReductionWorkspace(Jm)
            reduce_allocs(wsm, Jm, sc_e, T(0.3))
            @test threaded_allocs_ok(reduce_allocs(wsm, Jm, sc_e, T(0.3)), minwork == 0 && Threads.nthreads() > 1)
        end
        @test @inferred(reduce_qr!(ws, J, sc_e, T(0.1))) isa Bool
    end
end

@testset "Threaded reduction equals serial; trial workspaces share only scratch (E2)" begin
    for T in (Float64, Float32), k in 1:5
        p1, p4 = qr_problems(T; nchunks=1, min_work=typemax(Int))[k], qr_problems(T; nchunks=4, min_work=0)[k]
        nr, n = p1.J.structure.schur.nr, size(p1.Jf, 2)
        sc_e = qr_scaling(p1, Random.Xoshiro(3))[nr+1:n]
        ws1 = QRReductionWorkspace(p1.J)
        @test reduce_qr!(ws1, p1.J, sc_e, 0.2)
        ws4 = QRReductionWorkspace(p4.J)
        @test reduce_qr!(ws4, p4.J, sc_e, 0.2)
        @test ws4.factored == ws1.factored && ws4.fres == ws1.fres
    end
    p = qr_problems(Float64)[2]
    ws = QRReductionWorkspace(p.J)
    tw = trial_workspace(ws)
    @test tw.structure === ws.structure && tw.scratch === ws.scratch && tw.pscratch === ws.pscratch && tw.pscratch64 === ws.pscratch64
    @test tw.factored !== ws.factored && tw.fres !== ws.fres && tw.failed_block !== ws.failed_block && tw.pinv !== ws.pinv
    n_e = size(p.Jf, 2) - p.J.structure.schur.nr
    @test reduce_qr!(ws, p.J, ones(n_e), 0.1)
    before, beforer = copy(ws.factored), copy(ws.fres)
    J2 = copy_structure(p.J)
    eliminated_block(J2, 1)[1, 1] = NaN               # fails at block 1
    @test !reduce_qr!(tw, J2, ones(n_e), 0.0)
    @test tw.failed_block[] == 1 && ws.failed_block[] == 0 && ws.factored == before && ws.fres == beforer
end

@testset "Memory estimate matches the allocation (E2)" begin
    for T in (Float64, Float32), p in qr_problems(T)
        jst = p.J.structure
        ws = QRReductionWorkspace(p.J)
        @test schur_jacobian_bytes(jst, T) == sizeof(p.J.data) + sizeof(p.J.r) + sizeof(ws.factored) + sizeof(ws.fres) + sum(sizeof, ws.scratch) +
                                                sum(sizeof, ws.pscratch) + sum(sizeof, ws.pscratch64) + sizeof(ws.pinv)
        @test schur_jacobian_bytes(jst, T; workspace=false) == sizeof(p.J.data) + sizeof(p.J.r)
    end
    # The estimate needs only the structure, and grows with couplings times rows
    big = SchurJacobianStructure(fill(6, 10), fill(3, 1000), [collect(1:10) for _ in 1:1000], fill(40, 1000))
    @test schur_jacobian_bytes(big) == 2 * 8 * 1000 * (40 + 3) * (60 + 3 + 1) +
                                       BlockLinearSystems.qr_nscratch(big) * (3 * 7 + 3) * 8 + 1000   # the fallback's scratch and flags
end
