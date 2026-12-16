# Discover physical structure (preview)

Mathematical verification starts from an expected law. Structure discovery
instead searches a declared model for exact differential relationships, without
assuming that a particular physical theory applies.

## Discover an energy–momentum relationship

The example model uses anonymous fields, with only their dimensions declared.
Its two equations are

$$
a=\frac12bc^2,\qquad d=bc.
$$

Supply the independent boundary, rather than asking the compiler to infer
physical independence from solvability.

```python exec="on" source="above" session="physical-structure"
from examples.physical_structure import anonymous_particle
from bilt.verification import infer_structure, infer_physics, reconstruct_potential
from bilt.physics.mechanics import newtonian_mechanics, linear_elasticity

report = infer_structure(
    anonymous_particle(),
    independent=frozenset({"b", "c"}),
    assumptions={"b": "nonnegative"},
    preview=True,
)
structure = next(s for s in report.derivatives if (s.quantity, s.wrt) == ("a", "c"))
assert structure.quadratic
assert structure.matches == ("d",)
assert structure.response_matches == ("b",)
print("Gradient matches:", structure.matches)
print("Response matches:", structure.response_matches)
print("Response sign:", structure.response_sign.sign)

theories = (newtonian_mechanics, linear_elasticity)
(candidate,) = infer_physics(report, theories=theories, preview=True)
print(candidate.theory.name)
for kind, field in candidate.bindings:
    print(kind.name, field)
for condition in candidate.theory.conditions:
    print("Unresolved:", condition.description)
```

The exact coefficient comparison discovers the first derivative and the
second derivative, checks dimensions and retains the source equations.
It recognises a homogeneous quadratic in the selected coordinate:

$$
\frac{\partial a}{\partial c}=d,\qquad
\frac{\partial d}{\partial c}=b.
$$

The interpretation as kinetic energy, velocity, momentum and mass is a
candidate, not a semantic assertion. The physical entity, regime and frame
still require independent contextual information. Nonnegative mass is a
caller-supplied assumption rather than a discovered physical fact.

## Discover missing quantities and reconstruct a potential

A nonzero derivative is reported even when no declared field matches it.
The derivative coefficients and its dimension describe a candidate new
quantity without adding any equations to the model.

Scalar conjugate integration also reconstructs a polynomial potential,
choosing a zero reference at the selected coordinate's origin. This is a
formal reference convention, not a proof that the reference state is physical.

```python exec="on" source="above" session="physical-structure"
from fractions import Fraction

potential = reconstruct_potential(report, conjugate="d", wrt="c", preview=True)
assert potential.coefficients == {("b", "c", "c"): Fraction(1, 2)}
```

## The same structure in elasticity

```python exec="on" source="above" session="physical-structure"
from examples.elastic_element import elastic_element

elastic = infer_structure(
    elastic_element(),
    independent=frozenset({"extension", "stiffness"}),
    preview=True,
)
(candidate,) = infer_physics(elastic, theories=theories, preview=True)
assert candidate.theory == linear_elasticity
print(candidate.theory.name)
```

The same mathematics discovers an energy–extension–force–stiffness chain.
The known dimensions distinguish the two candidate interpretations.

## Detect a misleading mathematical similarity

Replacing the kinetic energy coefficient by one preserves dimensions,
parity and quadratic homogeneity, but breaks the momentum identity.
Discovery still reports the derivative; it no longer matches the declared
momentum or mass and the theory candidate is not returned.

```python exec="on" source="above" session="physical-structure"
wrong = infer_structure(
    anonymous_particle(incorrect=True),
    independent=frozenset({"b", "c"}),
    preview=True,
)
assert not infer_physics(wrong, theories=theories, preview=True)
```

## Scope and limitations

- Exact rational polynomial expansion on a caller-selected scalar boundary,
  reusing the existing conservative constant-coefficient isolation and
  gradient-source checks. Unsupported expansions are recorded in `skipped`.
- Every nonzero first derivative is returned with dimensions, all matching
  fields, coordinate degrees, second derivative and a sufficient sign
  assessment. Zero derivatives are excluded to avoid trivial matches.
- Polynomial coefficients refer to coherent magnitudes. The quadratic flag
  describes degree exactly two in one coordinate with others held fixed.
  It is not a strict convexity certificate.
- The initial physical matcher supports a quadratic potential, a named
  dependent conjugate and a named independent response coefficient in a
  two-coordinate boundary. It respects existing quantity kinds, retains
  ambiguous candidates and makes no assumptions from field names.
- Other theory properties and applicability conditions are not discharged
  by a candidate. The model is not modified, solved or automatically annotated.
- Integration is scalar and polynomial only; multivariate integrability,
  Legendre transformations, general tensor variational structure and
  automatic physical ontology search remain future work.

See [physical theories](physical-theories.md) for explicit physical
verification and [engineering verification](engineering-verification.md)
for constitutive synthesis from independently supplied laws.
