# Block Matrix Assembly & Indexing

In factor-graph and nonlinear least squares problems, variables are naturally grouped into blocks $\mathbf{x}_1, \dots, \mathbf{x}_K$ of dimensions $d_1, \dots, d_K$, and each cost factor contributes derivatives to a small subset of block pairs $(i, j)$.

`BlockLinearSystems.jl` provides a unified interface across [`DenseBlockLinearSystem`](@ref) and [`SparseBlockLinearSystem`](@ref) so assembly code can remain agnostic to whether the underlying storage is dense or sparse.

## Constructing a `DenseBlockLinearSystem`

A [`DenseBlockLinearSystem`](@ref) automatically allocates a full dense `Matrix{T}` partitioned into given block dimensions:

```julia
using BlockLinearSystems, Static, StaticArrays

# Construct a block-square dense system with blocks of sizes 2, 3, 2
bdm = DenseBlockLinearSystem{Float64}([2, 3, 2])

# Or specify distinct row and column block sizes:
bdm_rect = DenseBlockLinearSystem{Float64}([2, 3], [3, 2])
```

If you already have precomputed 1-based start offsets, you can pass the explicit `offsets` keyword:
```julia
bdm_offsets = DenseBlockLinearSystem{Float64}(; offsets=[1, 3, 6, 8])
```

## Constructing a `SparseBlockLinearSystem`

A [`SparseBlockLinearSystem`](@ref) stores only the structurally non-zero blocks in a contiguous `Vector{T}`.

You can construct it using standard natural orientation sparsity patterns or coordinate lists:

```julia
using BlockLinearSystems, SparseArrays

# Option A: Natural orientation lower-triangular pattern
sparsity = sparse([
    true  false false;
    true  true  false;
    false true  true
])
bsm = SparseBlockLinearSystem{Float64}(sparsity, [2, 3, 2])

# Option B: Block coordinate list [(row, col), ...]
coords = [(1, 1), (2, 1), (2, 2), (3, 2), (3, 3)]
bsm_coords = SparseBlockLinearSystem{Float64}(coords, [2, 3, 2])

# Option C: Pre-transposed pattern (fast path for performance-critical pipelines)
sparsity_t = TransposedPattern(sparse(sparsity'))
bsm_fast = SparseBlockLinearSystem{Float64}(sparsity_t, [2, 3, 2])
```

## Indexing Blocks with `block`

Use [`block`](@ref) to obtain a mutable view into block $(i, j)$:

- **Dynamic dimensions:** `block(M, i, j)` or `block(M, i, j, rows, cols)` returns a `SubArray` or `ReshapedArray` view.
- **Static dimensions:** `block(M, i, j, Val(R), Val(C))` or `block(M, i, j, static(R), static(C))` returns a `StaticArrays.SizedMatrix{R, C}` view, allowing unrolled SIMD addition `.+=` with `SMatrix{R, C}`.
- **Hybrid dimensions:** `block(M, i, j, Val(R), cols)` or `block(M, i, j, rows, Val(C))` returns a `HybridArrays.HybridArray` view when one dimension is known at compile time and the other is dynamic.

```julia
H_11 = @SMatrix [2.0 0.5; 0.5 3.0]
block(bsm, 1, 1, Val(2), Val(2)) .+= H_11
```

## Products with a `SparseBlockLinearSystem`

A [`SparseBlockLinearSystem`](@ref) multiplies by its **stored blocks**: `mul!(y, A, x)` gives `y = A x` and
`mul!(g, A', r)` gives `g = Aᵀ r`, the products an iterative least-squares solver needs from a Jacobian. A system
holding a Hessian stores its block lower triangle, so for it these are products with that triangle, not with the
symmetric matrix. Here a rectangular system: four row blocks of 2 rows (residuals), two column blocks of 3
(variables).

```@example products
using BlockLinearSystems, LinearAlgebra
coords = [(1, 1), (2, 1), (2, 2), (3, 2), (4, 1), (4, 2)]
J = SparseBlockLinearSystem{Float64}(coords, [2, 2, 2, 2], [3, 3])
J.data .= 1:length(J.data)
x = [1.0, 0, 0, 0, 0, 1]
y = mul!(zeros(8), J, x)
```

```@example products
r = ones(8)
g = mul!(zeros(6), J', r)          # J' (or transpose(J)) is a wrapper, not a copy
g ≈ Matrix(J)' * r
```

The five-argument form accumulates, `y = α A x + β y`; with `β = 0` the old `y` is not read:

```@example products
mul!(y, J, x, 2.0, 1.0)            # y = 2 J x + y
```

The first product builds the system's product plan and stores it in the system (shared by its
[`copy_structure`](@ref) copies); later products allocate nothing. With Polyester loaded, the products thread
over the system's `nchunks` chunks when more than one thread is available and the system stores at least `min_work`
entries; both are keywords of the constructor:

```@example products
using Polyester
J4 = SparseBlockLinearSystem{Float64}(coords, [2, 2, 2, 2], [3, 3]; nchunks=4, min_work=0)
J4.data .= J.data
mul!(zeros(8), J4, x) ≈ mul!(zeros(8), J, x)
```

## Reusing Structure Across Threads

When parallelizing Hessian assembly across threads, [`copy_structure`](@ref) creates a lightweight clone that shares the immutable index arrays (`indices`, `indicestransposed`, `rowblocksizes`, `columnblocksizes`) while allocating a separate `data` vector per thread:

```julia
bsm_thread2 = copy_structure(bsm)
zero!(bsm_thread2)
```
After thread-local accumulation, the flat buffers can be reduced directly via `bsm.data .+= bsm_thread2.data`.
