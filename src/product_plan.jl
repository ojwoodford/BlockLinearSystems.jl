# The plan of the block products of a SparseBlockLinearSystem. It is created empty with the system and cached in it;
# `copy_structure` copies share it. Creating it walks nothing: a system that never multiplies (a Hessian) pays
# nothing for it (rules.md 22).
mutable struct ProductPlan end
