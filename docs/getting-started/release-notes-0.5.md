# Bilt 0.5 release notes

Bilt 0.5 focuses on a clearer public quantity and tensor API, safer upgrades
of existing models and more reliable structural planning for nested systems.
This page summarises the 0.5 series relative to 0.4.1, including the release
candidates. Consult the documentation channel and
[GitHub releases](https://github.com/bilt-framework/bilt/releases) for the
currently published package versions.

## At a glance

- A single quantity annotation supports both scalar and tensor-valued physical quantities.
- Tensor axes have distinct names from physical unit dimensions.
- `bilt migrate` handles common source upgrades and reports ambiguous changes for review.
- Structural planning reuses more validated information across interacting subsystems.
- Pre-release wheels and version-matched documentation make testing upgrades easier.

For existing models, begin with the [migration guide](migrate-0.5.md). Most
scientific relationships can stay the same; review changes to runtime shape
checks, construction and type annotations carefully.

## Public API and breaking changes

### Quantities and tensors

| Shape | Unit-bearing | Unitless |
| --- | --- | --- |
| Scalar or tensor | `Quantity` | `Number` |
| Tensor only | `QuantityTensor` | `Tensor` |

The public names describe typing contracts rather than concrete constructors.
`QuantityTensor` satisfies `Quantity`; `Number` is `float | Tensor`.
In particular, `Annotated[Quantity, DIM]` on a system field now accepts
dimensionally compatible tensors as well as scalars. There is no scalar-only
quantity annotation. An annotation requiring named tensor operations should
use the tensor-specific carrier.

- Construct quantities with `value * unit`, and tensors with `tensor(...)`.
  Replace direct calls to the old quantity/tensor constructors, including
  `Tensor.scalar(...)`.
- The `Tensor` protocol is now unitless; use `QuantityTensor` for unit-bearing
  tensor-only parameters and ports.
- Review runtime `isinstance(..., Tensor)` predicates that previously matched
  both carriers. Widen them to `(Tensor, QuantityTensor)` only when both are intended.
- A general quantity's converted magnitude can be either a float or a unitless
  tensor. Narrow the shape at ordinary Python boundaries that require it;
  avoid implicit reductions or unit stripping.
- Existing `Quantity | QuantityTensor` and `float | Tensor` annotations remain
  accepted. Simplification is recommended, not mandatory.

The [quantity annotations reference](../api/quantity-annotations.md) defines
the precise contracts and the [tensor API](../api/tensors.md) describes
construction and supported named operations.

### Named axes

| Earlier API | 0.5 API |
| --- | --- |
| `Dim`, `dim(name)` | `Axis`, `axis(name)` |
| `Domain(dims=...)`, `domain.dims` | `Domain(axes=...)`, `domain.axes` |
| `CoordinateAxis.dimension` | `CoordinateAxis.axis` |
| Coordinate-axis constructor keyword `dimension` | `axis` |
| Named reduction/selection keyword `dim` | Positional axis argument |

Axis ordering and broadcasting semantics are unchanged. Physical unit
dimensions, `bilt.units.dimensions` and `Unit.dimension` retain their existing
meaning.

## Migration and checking

The new `bilt migrate` command previews source edits and can apply them with
`--write`. It works without importing or executing the consumer code. Optional
`--format` uses Ruff when installed. Migration is intentionally conservative:
ambiguous shape decisions, unresolved receivers and unsafe rewrites remain
review items.

`bilt check` and migration share source-analysis infrastructure, including
recognition of obsolete constructors, axes, runtime checks and simple
cross-module references. BILT107 reports recognised obsolete axis names;
BILT108 and BILT109 warn about unresolved legacy domain access and mixed
quantity/tensor runtime checks respectively. A successful model check does not
establish numerical equivalence or solvability.

The [migration guide](migrate-0.5.md) documents the upgrade workflow and
downstream trial results. Those trials used pre-release source revisions;
they are not claims of validation against the final published wheel.

## Structural planning and internal implementation

The 0.5 development cycle improves nested subsystem boundary selection,
reuses safe settlement visits and validated producer preferences, and
consolidates dependency closure and ordered block construction.
Structural regression cases, including reverse water-gas shift models, are
now checked against bounded structural-work budgets.

These improvements are internal: model developers still define relationships
and request outputs through system instances. They do not introduce a new
solver API, guarantee a speedup for every model, or extend the supported
class of coupled equations.

## Installation and documentation

The pre-built wheel distribution introduced in 0.4.1 now includes published
release candidates. Supported platforms remain Linux x86-64 (glibc 2.28+),
macOS (Apple Silicon and Intel) and Windows x86-64. Python 3.15 or newer is
required. Supported wheels do not require a local Rust toolchain.

Follow the [first-model installation instructions](first-model.md) for the
documentation channel you are using. The root documentation follows the
latest stable release, the preview channel follows a newer published
pre-release when available, and development follows `main`. Pin the exact
version when testing a release candidate, including when adding the
[JAX extra](../guide/backends.md#install-the-jax-backend).

The README, worked examples and modelling skill are checked against the
public API and executable documentation tests. The new release verification
also exercises exact-version and default stable wheel installation.

## Supported scope and known limitations

- Bilt supports coupled blocks that are linear in the unknowns being solved
  together. Individual relationships may be nonlinear where supported; general
  nonlinear coupled solving is not part of 0.5.
- Named tensor operations and coordinate-axis descriptions are supported as
  documented, but public coordinate-label binding is not yet available.
  Use positional selection after resolving a label to an index.
- Concrete tensors returned from evaluation do not provide general eager
  tensor arithmetic; use their numerical arrays and explicit units/domains
  for post-processing.
- JAX is optional and requires compatible relationships and transforms;
  arbitrary Python code cannot be compiled automatically.
- Automatic conservation-law discovery, graph-based connector/network
  assembly and a general model differentiation API are not part of this release.

See the [coupled systems guide](../guide/coupled-systems.md), [tensor reference](../api/tensors.md)
and [backend guide](../guide/backends.md) for the supported contracts.

## Explore examples

The [worked examples catalogue](../index.md#worked-examples) groups tutorials
and engineering examples by capability, from basic inverse calculations to
coupled thermodynamic models, named-axis uncertainty analysis and JAX compilation.

For the detailed development history, see the
[changes since 0.4.1](https://github.com/bilt-framework/bilt/compare/0.4.1...main)
and the individual release notes on GitHub.
