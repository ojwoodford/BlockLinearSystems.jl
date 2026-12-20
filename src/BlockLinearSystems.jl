module BlockLinearSystems

using Static, StaticArrays, HybridArrays, SparseArrays, LinearAlgebra
using SIRBSDispatch: sirbsdispatch
# The linear-system contract of DampedLinearSolve, implemented for the Schur-complement systems of a SchurBlockHessian
# and the QR-eliminated systems of a SchurBlockJacobian. Its own zero! and copy_structure are used qualified.
import DampedLinearSolve
import DampedLinearSolve: AbstractLinearSystem, solve!, dampen!, sharex, getA, getb, getx, getJ, getr, markstale!, SolveStatus, Success, NotPositiveDefinite, Indefinite, makehessiansystem, max_diag
import LDLFactorizations
import LDLFactorizations: ldl_analyze, ldl_factorize!, factorized
using PrecompileTools: @compile_workload
import Polyester

# Public API: exported, documented and listed in docs/src/api.md (test/exports.jl enforces this list).
# Everything else is internal: not exported, not in the API reference.
export SparseBlockLinearSystem, DenseBlockLinearSystem, TransposedPattern, BlockRLE
export block, blocksizes, nblocks, blockrange, zero!, copy_structure, uniformscaling!
export symmetrifyfull, symmetrifyfull!, sparse_with_map, block_sparse_nnz, computestartindices, find_diag_inds
export SchurStructure, SchurJacobianStructure, blockorder, nretained
export SchurBlockHessian, SchurBlockJacobian, build_schur_pattern, schur_complement!, schur_complement_workspace, reduce_block!, reduce_block_workspace
export reduce_block_qr!, reduce_block_qr_workspace, reduced_factor!
export addblock!, blockentry, residual_block
export threadargs, fromthreadargs

include("utils.jl")
include("threading.jl")
include("BlockRLE.jl")
include("DenseBlockLinearSystem.jl")
include("product_plan.jl")
include("SparseBlockLinearSystem.jl")
include("kernels.jl")
include("psd_inverse.jl")
include("products.jl")
include("conditioning.jl")
include("schur_structure.jl")
include("schur_hessian.jl")
include("schur_reduction.jl")
include("linalg.jl")
include("schur_jacobian.jl")
include("schur_description.jl")
include("qr_reduction.jl")
include("qr_reduced.jl")
include("qr_block_reduction.jl")
include("diagonal_blocks.jl")
include("schur_assembly.jl")
include("linear_systems.jl")
include("schur_linear_systems.jl")
include("qr_linear_systems.jl")
include("linear_system_conformance.jl")
include("docstrings.jl")
include("precompile.jl")   # the precompile workload, last (improvements.md item 3)

end # module BlockLinearSystems
