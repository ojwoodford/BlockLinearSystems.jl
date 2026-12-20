# Threading helpers shared by the Schur and QR-elimination kernels.
#
# Threading uses Polyester (the mechanism NLLSModel.jl uses for assembly, so the two never compete for threads), a
# dependency. A loop is threaded only when more than one thread is available *and* there is enough work to be worth
# splitting. Polyester was a weak dependency, with the threaded `batch_foreach` in an extension; the extension's more
# specific method invalidated everything compiled against the serial one whenever Polyester loaded (593 instances of
# this package, and more in DampedLinearSolve and SIRBSDispatch), and the precompile workload had to run twice.

# batch_foreach(f, n)
# `f(i)` for `i in 1:n`, threaded through Polyester. Callers decide first whether to thread (`use_threads`).
# Kept out of line so that the serial path does not pay for the closure Polyester builds. `f` (a closure over the
# kernel's arrays and structures) reaches the threads as `threadargs(f)`, an isbits value, so the launch allocates
# nothing; each iteration rebuilds `f` from it. On Julia 1.10 the rebuilt closure allocates when it calls a closure
# it captured (every kernel wraps its own closure in `foreach_range`, `foreach_retained` or `dispatch_dim`), a few
# hundred bytes per chunk; later versions do not.
@noinline function batch_foreach(f::F, n::Integer) where F
    args = threadargs(f)
    GC.@preserve f begin
        Polyester.@batch for i in 1:Int(n)
            # Bound to a local: the curried `fromthreadargs(args)(i)` made the first threaded call of a session fail
            # in Polyester ("cfunction: closures are not supported"), on Julia 1.13 (later calls succeeded)
            f_ = fromthreadargs(args)
            f_(i)
        end
    end
    return nothing
end

# Arguments of a `@batch` loop, passed by address. Polyester hands the threads an isbits value as it is, but boxes any
# other captured value, one allocation per loop, even a mutable object or an array of mutable objects. `threadargs`
# rewrites a value of type `T` as an isbits one, the flat tuple of its leaves: walking through its immutable fields,
# each isbits field stays as it is, and each object held by reference (a mutable object, or the box in a field of
# abstract type) becomes its address. `fromthreadargs` rebuilds the value, of type `T`, inside the loop. The caller
# keeps the original alive with `GC.@preserve` for the duration of the loop.
# Both are generated as one expression for the whole type, and the leaves are a flat tuple, because inference widens
# deeply nested types (a recursion through the fields, or nested wrappers), and the widened code allocates. A field of
# an isbits union type (`Union{Nothing, Int}`) is stored inline, not boxed, so it is passed as it is (it allocates).
# `fromthreadargs` is not forced inline: inlined into the loop body, it took the first call of the threaded Schur
# linearization from 0.9 s to 18 s of compilation.
struct ThreadArgs{T, L<:Tuple}
    leaves::L
end
byvalue(T) = isbitstype(T) || Base.isbitsunion(T)
byaddress(T) = !byvalue(T) && (!isconcretetype(T) || ismutabletype(T))
function threadargs_leaves!(leaves, types, T, ex)
    if byvalue(T)
        push!(leaves, ex); push!(types, T)
    elseif byaddress(T)
        push!(leaves, :(ccall(:jl_value_ptr, Ptr{Cvoid}, (Any,), $ex))); push!(types, Ptr{Cvoid})
    else
        foreach(i -> threadargs_leaves!(leaves, types, fieldtype(T, i), :(getfield($ex, $i))), 1:fieldcount(T))
    end
    return leaves, types
end
function fromthreadargs_expr(T, ex, next::Ref{Int})
    if byvalue(T) || byaddress(T)
        leaf = :(getfield(getfield($ex, :leaves), $(next[] += 1)))
        return byvalue(T) ? leaf : :(unsafe_pointer_to_objref($leaf)::$T)
    end
    fields = [fromthreadargs_expr(fieldtype(T, i), ex, next) for i in 1:fieldcount(T)]
    return T <: Tuple ? :($(Expr(:tuple, fields...))::$T) : Expr(:new, T, fields...)
end
@generated function threadargs(x)
    leaves, types = threadargs_leaves!([], [], x, :x)
    return Expr(:block, Expr(:meta, :inline), :(ThreadArgs{$x, Tuple{$(types...)}}($(Expr(:tuple, leaves...)))))
end
@generated fromthreadargs(a::ThreadArgs{T}) where T = fromthreadargs_expr(T, :a, Ref(0))

# The default work floor of a structure's kernels (its `min_work`), in the kernels' own measure of work: coupling
# entries for the Schur reduction, table entries for QR elimination. A starting value, not measured (rules.md 26).
const DEFAULT_MIN_WORK = 4096

# The check of a structure's threading keywords, `nchunks` and `min_work`
function check_threading_keywords(nchunks::Integer, min_work::Integer)
    nchunks >= 1 || throw(ArgumentError("nchunks must be at least 1, got $nchunks"))
    min_work >= 0 || throw(ArgumentError("min_work must be non-negative, got $min_work"))
    return nothing
end

# Whether a kernel threads over `nitems` items of a structure: more than one item (at most the structure's `nchunks`),
# at least the structure's `min_work`, and more than one thread. The structure carries the decision; nothing global.
@inline use_threads(nitems::Integer, work::Integer, min_work::Integer) = nitems > 1 && work >= min_work && Threads.nthreads() > 1

@inline function foreach_index(f::F, n::Int, threaded::Bool) where F
    if threaded
        batch_foreach(f, n)
    else
        for i in 1:n
            f(i)
        end
    end
    return nothing
end
