# Assess numerical linear solutions (preview)

A successful linear solve is not necessarily an accurate answer. Bilt can
report numerical evidence for an assembled square system $Ax=b$, without
running a solver or altering its equations.

## Assess a candidate solution

```python exec="off"
from bilt.verification import assess_linear_solution

epsilon = 1e-8
report = assess_linear_solution(
    [[1, 1], [1, 1 + epsilon]],
    [2, 2 + epsilon],
    [2, 0],
    preview=True,
)
print(report.systems[0])
```

The exact solution of the mathematical example is $(1,1)$. The candidate
$(2,0)$ has a small residual but a large solution error. The condition
estimate warns that a small residual is insufficient to establish accuracy.

## Interpret the evidence

Let $r=b-A\hat x$. Each report contains one entry per batch coordinate:

| Field | Meaning |
| --- | --- |
| `residual_inf` | $\lVert r\rVert_\infty$, in the supplied numerical coordinates |
| `backward_error_inf` | $\lVert r\rVert_\infty/(\lVert A\rVert_\infty\lVert\hat x\rVert_\infty+\lVert b\rVert_\infty)$ |
| `componentwise_backward_error` | $\max_i \lvert r_i\rvert/(\lvert A\rvert\lvert\hat x\rvert+\lvert b\rvert)_i$, invariant to positive row scaling in exact arithmetic |
| `condition_2_estimate` | Floating-point estimate of the 2-norm condition number; `None` if unavailable |

Zero over zero contributes zero; a nonzero numerator over zero contributes
infinity. A large or infinite condition estimate is not an exact rank proof.
Neither a small backward error nor a zero computed residual is a rigorous
forward-error certificate. The condition estimate and normwise backward error
use different norms; do not multiply them to claim a forward-error bound.

Use physically meaningful nondimensionalisation for mixed-unit systems.
The checker does not infer characteristic scales from units or assign a
universal pass/fail tolerance. Componentwise backward error is useful for
differently scaled rows but is not a physical domain check.

## Capture actual Bilt solves

```python exec="off"
from bilt.verification import capture_linear_solves

with capture_linear_solves(preview=True) as reports:
    # Construct and evaluate a model using the Python backend here.
    # Each executed linear block contributes one report.
    pass
```

Capture works at the NumPy linear-solve boundary, after pointwise or joint
matrix assembly and before solution projection. Nested capture scopes
collect separately. Only actual solves are recorded, not cached values.
The standalone checker can also assess arrays returned by other solvers.

## Scope and limitations

- Opt-in only; ordinary solves do not calculate diagnostic norms or condition
  numbers.
- Real or complex nonempty square systems and batches; finite numerical data
  promoted to at least double precision.
- The evidence concerns the assembled floating-point matrix and right-hand
  side, not the original IR, indexing, omitted equations, or physical model.
- Overflow during residual assessment fails explicitly. Diagnostics are
  themselves floating-point computations and may suffer from rounding or
  underflow. They do not establish a certified error bound or uniqueness.
- Dense condition estimation adds potentially substantial cost. Automatic
  capture does not yet support JAX execution.
- Future work: source-equation residuals, assembly equivalence, dimensioned
  tolerances, symbolic rank certificates and independently checkable rigorous
  error bounds.
