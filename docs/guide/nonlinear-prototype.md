# Experimental automatic nonlinear solving

The Python backend can attempt small coupled blocks of scalar arithmetic equalities
that cannot be extracted as linear systems. No solver or starting values are
specified by the model. For example, relations `x*x*x + y == p` and
`y - x == q` determine `x = 2` and `y = 4` for `p = 12, q = 2`.

The prototype compiles the original equation sides, tries deterministic
starting points (including values scaled by the supplied inputs), uses
finite-difference Newton steps with backtracking, and checks the original
equation residuals before returning. It returns the first verified real root;
it neither establishes uniqueness nor selects a physically meaningful branch.
The positive uniform seed is tried first. No convergence is guaranteed.
A failed numerical search is a runtime error, not proof that no solution exists.

Scope: at most eight real scalar unknowns, primitive arithmetic equalities,
local coupled blocks, Python backend, single-output planning. Existing
symbolic isolation and linear solves retain priority. Tensor nonlinear
operations, cross-boundary nonlinear blocks, JAX compilation, inequalities,
physical bounds, and general nonlinear or global solving are outside scope.
The numerical tolerance and budgets are implementation details, not API.
