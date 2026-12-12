# Problems for the block products of a SparseBlockLinearSystem (test/products.jl, test/products_threaded.jl): block
# patterns and sizes, each filled with random values. Loaded once per session into Main by fixtures/load.jl.
module ProductFixtures

using BlockLinearSystems, Random, LinearAlgebra

export product_patterns, shared_variable_pattern, random_system, rel_ok, product_rtol, gram_reference, masked_ok

# A system with the given stored block coordinates and sizes, filled with random values
function random_system(rng::AbstractRNG, coords, rs, cs; T::Type=Float64, kw...)
    A = SparseBlockLinearSystem{T}(coords, rs, cs; kw...)
    A.data .= randn(rng, T, length(A.data))
    return A
end

# Each block stored with probability f
random_coords(rng, nr, nc, f) = [(i, j) for i in 1:nr for j in 1:nc if rand(rng) < f]

# Relative tolerance of a product against the dense reference (static and run-time kernels round differently)
product_rtol(::Type{Float64}) = 1e-12
product_rtol(::Type{Float32}) = 1f-5
rel_ok(a, b, T) = norm(a - b) <= product_rtol(T) * max(norm(b), floatmin(T))

# The block diagonal `Dm` from a masked call: each selected block the block of `D` to rounding (the masked and
# unmasked calls are compiled apart, so a CPU may fuse or vectorize them differently), each other block still `fill`
# throughout
function masked_ok(Dm, D, cs, mask, fill=NaN)
    o = 0
    for (d, b) in zip(cs, mask)
        r = o + 1:o + d^2
        (b ? rel_ok(Dm[r], D[r], eltype(Dm)) : all(isequal(fill), Dm[r])) || return false
        o += d^2
    end
    return o == length(Dm)
end

# The diagonal blocks of Matrix(A)' * Matrix(A), in Float64, flat as gram_diagonal_blocks! stores them
function gram_reference(A)
    M = Matrix{Float64}(Matrix(A))
    G = M' * M
    D = Float64[]
    o = 0
    for d in A.columnblocksizes
        append!(D, vec(G[o + 1:o + d, o + 1:o + d]))
        o += d
    end
    return D
end

# The block patterns: (name, row block sizes, column block sizes, stored block coordinates)
function product_patterns(rng::AbstractRNG=Xoshiro(7))
    p = Tuple{String, Vector{Int}, Vector{Int}, Vector{Tuple{Int, Int}}}[]
    push!(p, ("uniform", fill(3, 12), fill(3, 10), random_coords(rng, 12, 10, 0.4)))
    push!(p, ("two sizes in long runs", [fill(2, 10); fill(5, 10)], [fill(6, 8); fill(3, 8)], random_coords(rng, 20, 16, 0.5)))
    rs, cs = shuffle(rng, repeat([1, 2, 4, 5], 8)), shuffle(rng, repeat([2, 3, 6], 6))
    push!(p, ("shuffled sizes", rs, cs, random_coords(rng, length(rs), length(cs), 0.3)))
    # The Jacobian shape: row blocks of 2, column blocks of 6 then of 3; each row block has one of each
    nr, n6, n3 = 60, 5, 20
    push!(p, ("Jacobian", fill(2, nr), [fill(6, n6); fill(3, n3)],
              [c for i in 1:nr for c in ((i, mod1(i, n6)), (i, n6 + mod1(3i, n3)))]))
    # Row block 3 and column block 4 store nothing
    coords = [c for c in random_coords(rng, 8, 7, 0.6) if c[1] != 3 && c[2] != 4]
    push!(p, ("a row block and a column block with no stored block", [2, 3, 2, 2, 3, 3, 3, 3], fill(2, 7), coords))
    push!(p, ("1 × 1 blocks", fill(1, 15), fill(1, 12), random_coords(rng, 15, 12, 0.3)))
    rs, cs = [fill(9, 5); fill(16, 5); fill(32, 4)], [fill(12, 4); fill(24, 4); fill(32, 4)]
    push!(p, ("sizes 9 to 32", rs, cs, random_coords(rng, length(rs), length(cs), 0.5)))
    rs, cs = [fill(3, 6); fill(40, 5)], [fill(33, 5); fill(2, 6)]
    push!(p, ("a size above 32", rs, cs, random_coords(rng, length(rs), length(cs), 0.5)))
    push!(p, ("one row block", [5], [3, 3, 6, 1, 2], [(1, j) for j in 1:5]))
    push!(p, ("one column block", [2, 2, 3, 1, 4], [4], [(i, 1) for i in 1:5]))
    push!(p, ("full block pattern", [2, 2, 3, 3, 3], [3, 3, 1, 1], [(i, j) for i in 1:5 for j in 1:4]))
    # Short row runs, each column block stored in every row block: its stored blocks cross every row run
    rs = repeat([2, 2, 2, 3, 3, 3, 1, 1, 1], 4)
    push!(p, ("columns crossing several row runs", rs, [4, 4, 6, 6], [(i, j) for i in 1:length(rs) for j in 1:4]))
    # Square, the block lower triangle stored with its diagonal (as a Hessian is): the product is of the stored blocks
    sz = [3, 3, 3, 6, 6, 2, 2, 2, 2]
    tri = [(i, j) for i in 1:length(sz) for j in 1:i if i == j || rand(rng) < 0.5]
    push!(p, ("block lower triangle", sz, sz, tri))
    return p
end

# The Jacobian shape with a shared variable: a column block of 4 (the last) stored in every row block
function shared_variable_pattern(nr::Int=200, n6::Int=10, n3::Int=40)
    coords = [c for i in 1:nr for c in ((i, mod1(i, n6)), (i, n6 + mod1(3i, n3)), (i, n6 + n3 + 1))]
    return ("shared variable", fill(2, nr), [fill(6, n6); fill(3, n3); 4], coords)
end

end # module ProductFixtures
