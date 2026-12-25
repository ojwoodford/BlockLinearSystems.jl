# A linear system with a right-hand side `b`, a solution `x` and a damping, for tests that solve one problem several
# times: `damp!` sets the damping of the solves that follow, and `solve!(p, linsolver)` solves into `p.x`. Any other
# property is the system's, and the contract's queries take the problem as they take its system.
module SystemFixtures

using BlockLinearSystems, DampedLinearSolve, Static

export Problem, damp!, schurparts

mutable struct Problem{S}
    const ls::S
    const b::Vector{Float64}
    const x::Vector{Float64}
    lambda::Float64
    scaling::Union{Nothing, Vector{Float64}}
end
Problem(ls, b = zerovector(ls)) = Problem(ls, b, zero(b), 0.0, nothing)
Base.getproperty(p::Problem, f::Symbol) = f in (:ls, :b, :x, :lambda, :scaling) ? getfield(p, f) : getproperty(getfield(p, :ls), f)
damp!(p::Problem, lambda, scaling = nothing) = (p.lambda = lambda; p.scaling = scaling; p)

DampedLinearSolve.solve!(p::Problem, s::Symbol) = solve!(p, static(s))
DampedLinearSolve.solve!(p::Problem, s::StaticSymbol = static(:auto)) = solve!(p.x, p.ls, p.b, s, p.lambda, p.scaling)
for f in (:getA, :max_diag, :isfinitesystem, :systemeltype, :dampingfloor)
    @eval DampedLinearSolve.$f(p::Problem) = DampedLinearSolve.$f(p.ls)
end
DampedLinearSolve.getdiag!(d, p::Problem) = DampedLinearSolve.getdiag!(d, p.ls)
DampedLinearSolve.quadratic_model_change(p::Problem, dx) = DampedLinearSolve.quadratic_model_change(p.ls, p.b, dx)
DampedLinearSolve.copy_structure(p::Problem) = Problem(DampedLinearSolve.copy_structure(p.ls))

# The problem's vectors and damping split into retained and eliminated parts, as a Schur solve splits them
schurparts(p::Problem) = BlockLinearSystems.SchurSolve(p.ls, p.x, p.b, p.lambda, something(p.scaling, p.ls.ones))

end # module SystemFixtures
