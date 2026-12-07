# Migrate to Bilt 0.5

Bilt 0.5 simplifies the quantity and tensor API. Existing scientific relationships
usually do not need to change. The migration command handles common source edits;
you remain responsible for the intended units, shapes and numerical behaviour.
See the [0.5 release notes](release-notes-0.5.md) for an overview of changes and
supported capabilities.

## What changes

| Shape | Unit-bearing | Unitless |
| --- | --- | --- |
| Scalar or tensor | `Quantity` | `Number` |
| Tensor only | `QuantityTensor` | `Tensor` |

Import these names from `bilt`. They are annotations, not constructors. A
`QuantityTensor` satisfies `Quantity`; `Number` is `float | Tensor`.
The `Tensor` protocol is now unitless. There is no scalar-only quantity
annotation. In particular, an existing `Annotated[Quantity, DIM]` system
field now accepts dimensionally compatible tensors as well as scalar quantities.

Prefer a shared dimensional alias on fields and relationships:

```python exec="off"
from typing import Annotated

from bilt import Quantity
from bilt.units.dimensions import MASS

Mass = Annotated[Quantity, MASS]
```

The older `Quantity | QuantityTensor` and `float | Tensor` annotations
remain accepted. Simplifying the aliases is recommended, not a requirement
for compatibility. Use `QuantityTensor` with a physical dimension when the
relationship requires named tensor operations or a tensor-only port.

## Upgrade a project

Start from a clean checkout or a dedicated branch. Keep a copy of the original
dependency lock and run the original tests to establish a baseline. Upgrade
the Bilt dependency using the project's normal dependency source and lockfile
workflow. If testing a release candidate, pin the exact prerelease version.
See the [installation instructions](first-model.md#1-set-up-a-project) for the package source.

Preview before writing:

```shell
uv run bilt migrate . --format
uv run bilt migrate . --format --write
```

Use `--format` only when Ruff is installed in the environment. It formats
changed files while preserving the parsed AST. By default, project discovery
skips directories such as tests and scripts. Explicitly select any excluded
directories you intend to migrate, for example:

```shell
uv run bilt migrate tests --format
uv run bilt migrate tests --format --write
uv run bilt migrate examples --format --write
```

Choose targets that actually exist in your project. For selection, configuration
and scope limitations see [Check model definitions](../check.md).

The preview prints a diff without editing files; write mode applies supported
rewrites. Exit code 0 indicates no reported errors or review items, 1 indicates
source errors or remaining review items, and 2 indicates invalid invocation or
target. A nonzero exit in write mode does not mean all files were left unchanged.
Inspect the diff and review messages before proceeding.

## Construction changes

| Earlier expression | Preferred expression |
| --- | --- |
| `Quantity(value, unit)` | `value * unit` |
| `Tensor.scalar(value)` | `tensor(value)` |
| `Tensor.scalar(value, unit=unit)` | `tensor(value, unit=unit)` |
| `Tensor(values, domain)` | `tensor(values, domain=domain)` |
| `QuantityTensor(values, domain, unit)` | `tensor(values, domain=domain, unit=unit)` |
| `Annotated[Tensor, DIM]` (physical dimension) | `Annotated[QuantityTensor, DIM]` |

Here `DIM` stands for the physical dimension. The last change assumes the
original field really requires a tensor of quantities. Unsupported calls
including `Number(...)` need manual review; choose a plain float or
`tensor(...)` according to the intended shape.

The migration preserves argument evaluation order and leaves ambiguous
expressions, shadowed names and protected comments for review rather than
guessing. It may retain imports that cannot safely be removed.

## Tensor axes rather than dimensions

Bilt distinguishes named tensor axes from physical unit dimensions. Axis names,
ordering, coordinates and broadcasting semantics are unchanged.

| Earlier API | New API |
| --- | --- |
| `Dim` / `dim(name)` | `Axis` / `axis(name)` |
| `Domain(dims=...)` | `Domain(axes=...)` |
| `domain.dims` | `domain.axes` |
| `CoordinateAxis.dimension` | `CoordinateAxis.axis` |
| `CoordinateAxis(dimension=..., coordinates=...)` | `CoordinateAxis(axis=..., coordinates=...)` |
| `coordinate_axis(dimension=..., coordinates=...)` | `coordinate_axis(axis=..., coordinates=...)` |
| Named reduction/selection argument `dim` | Positional arguments, e.g. `x.sum(time)` or `x.isel(time, 0)` |

The migration rewrites confidently recognised Bilt references; it does not
rename unrelated attributes or arbitrary local variables. It may preserve
an old local name as an alias, for example `from bilt import axis as dim`,
when changing that binding is not safe. Simple retained aliases are separated
from ordinary imports. Direct tensor type assertions and guards provide
local type evidence; unresolved `.domain.dims` chains in Bilt-importing files
are flagged for review rather than blindly rewritten. Tensor reduction and selection keywords
are removed only when their order matches the positional signature; otherwise
review the call manually. Review dynamic references, complex
re-exports and accesses on values whose types cannot be established.
`bilt check` reports recognised obsolete names as BILT107. Unit dimensions,
`bilt.units.dimensions`, `Unit.dimension`, and NumPy-style `ndim` are unchanged.

## Check shape-sensitive code

The shape-independent quantity protocol exposes `value` as `Number`.
After converting to the intended unit, narrow the magnitude at an ordinary
Python boundary that truly requires a scalar:

```python exec="off"
from bilt import Quantity
from bilt.units import kilogram


def mass_in_kg(mass: Quantity) -> float:
    magnitude = mass.convert_to(kilogram).value
    if not isinstance(magnitude, float):
        raise TypeError("Expected a scalar mass")
    return magnitude
```

Do not add this restriction to a pointwise model relationship merely to
satisfy a type checker. If a transform intentionally accepts either shape,
use `Number` for its returned magnitude. If you need a tensor, use
`QuantityTensor` or explicitly establish that shape before accessing
`values` or `domain`:

```python exec="off"
from bilt import Quantity, QuantityTensor
from bilt.units import kilogram


def mass_values(mass: Quantity):
    if not isinstance(mass, QuantityTensor):
        raise TypeError("Expected a mass tensor")
    return mass.convert_to(kilogram).values
```

For code inspecting either unitless or unit-bearing tensors, replace the
old broad `isinstance(value, Tensor)` test with
`isinstance(value, (Tensor, QuantityTensor))` where appropriate. The migration
widens checks on unchanged parameters with explicit mixed quantity and tensor
annotations; BILT109 warns about the same pattern. Other checks
remain for manual review. A conditional such as
`x.domain if isinstance(x, Tensor) else Domain.scalar()` does not establish
whether unit-bearing tensors are intended, even if the fallback looks scalar.
Migration reports direct `.domain`, `.shape`, `.ndim` and `.values` dispatch
with a specific review message rather than widening the predicate. Do not
widen a check intended only for unitless tensors.

A scalar quantity and a rank-zero tensor are distinct carriers even when
they represent the same magnitude. Avoid implicit reductions, casts or
unit stripping to silence a typing diagnostic. See the
[quantity annotations reference](../api/quantity-annotations.md) for the
full contracts and domain requirements.

### Examples from a real migration

For code reading an output's domain, establish the actual carrier before using
tensor-only properties:

```python exec="off"
from bilt import Quantity, QuantityTensor


def output_axes(output: Quantity):
    if not isinstance(output, QuantityTensor):
        raise TypeError("Expected a quantity tensor")
    return output.domain.axes
```

For a unitless scalar-or-tensor result, narrow `Number` to `Tensor` instead.
At a genuinely scalar numerical boundary, narrow the converted magnitude to
`float` as above. These checks express the application's expectations; do not
add them to equations that should remain pointwise. In tests, assertions can
document an expected output shape without changing the production model.

For an annotation-only import that is still needed at runtime, Python 3.15
supports a lazy import where appropriate:

```python exec="off"
lazy from bilt import Quantity
```

Use this in a module where the annotation is inspected at runtime and the
import would otherwise be moved under `TYPE_CHECKING`. Verify the type hints
and run the project's lint and typing checks; the migration does not
automatically make this change.

## Validate before merging

1. Review the generated source and lockfile diffs, including all manual
   review diagnostics. Retained imports may need ordinary lint cleanup.
2. Repeat the migration on the same targets; a fully migrated project
   should not require further source edits.
3. Run `uv run bilt check .`, your usual linter and type checker
   (Pyrefly and/or ty).
4. Run numerical regression tests and example scripts with the same
   representative inputs as the baseline. Include scalar and tensor
   inputs, reverse calculations, and any supported backend you use.
5. Compare cold and warm evaluation timings for performance-sensitive
   models using fresh instances.

A zero review count or a successful model check does not prove numerical
equivalence. Type checkers cannot establish physical dimensions, required
named domains or structural solvability.

## What we learned from downstream trials

Two AIA projects were tested against the integrated pre-release implementation
before release packaging:

- CYOF: 65 files changed automatically, six initial manual review items,
  no second-pass edits, 1,030 regression tests passed, all 60 dashboard
  reference scenarios passed. The review items concerned conservative import
  cleanup and explicit scalar boundaries. Source-only typing checks passed;
  pre-existing test and tool typing diagnostics remained.
- bilt-fuels: one shared annotation file changed, no review items,
  104 regression tests and ten examples passed, both type checkers were
  clean, and representative scalar and tensor outputs matched the baseline.

Models that already construct values with units and `tensor(...)`, and
centralise their dimensional annotations, generally need fewer edits.
A later CYOF trial against the integrated RC2-era quantity and axis migration
passed 1,030 regression tests, production typing, lint, model checking and
representative dashboard parity checks. Four manual interventions remained:
explicitly narrow a quantity-tensor output, narrow unitless tensor route
indices, narrow a scalar magnitude and retain an annotation-only import at
runtime using a lazy import. The first three changes were in tests; the fourth
was in application code. The scientific equations, inputs and numerical
reference data were unchanged. Repeating migration produced no edits and one
conservative review item for an intentionally unitless tensor guard. The trial
used a pre-release source revision, not an independently installed published wheel.

These are observations from two specific projects, not a guarantee for
every model or migration.
