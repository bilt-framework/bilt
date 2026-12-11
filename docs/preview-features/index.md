# Preview features

Bilt can ship selected experimental capabilities in an ordinary stable package
release. Preview features are disabled by default and require explicit opt-in.
This is separate from a release candidate and the documentation site's preview
channel.

## Available features

| Feature name | APIs | Scope and examples |
| --- | --- | --- |
| `coordinate_connectivity` | Mapping-based `tensor`, coordinate metadata, label alignment, tensor-valued `sel`, grouped `sum`, explicit axis bindings, relative coordinate offsets, partial tensor construction | [Coordinate connectivity](coordinate-connectivity.md) |
| `mathematical_verification` | `discover_conservation`, `verify_conservation`, `assess_expected_conservation` | [Scalar conservation verification](conservation-verification.md) |
| `symbolic_differentiation` | `grad`, `jacobian`, `hessian` | [Local symbolic partial derivatives](symbolic-derivatives.md) |

Inert [mathematical property declarations](property-declarations.md) are
also available in the experimental verification namespace. Constructing these
objects does not enable verification or modify model solving.

See the [verified elastic rod worked example](verified-elastic-rod.md) for a
combined spatial modelling and mathematical verification demonstration.

## Opting in

The public `bilt.preview(*features: str)` context manager enables named
features. Individual preview APIs may also expose a keyword-only
`preview: bool = False` parameter.

See the [symbolic differentiation reference](symbolic-derivatives.md) for
runnable examples. The following illustrate the opt-in syntax with symbolic
parameters in an equation.

```python exec="off"
result = grad(x**2, wrt=x, preview=True)
```

```python exec="off"
from bilt import equation, grad, preview

with preview("symbolic_differentiation"):

    @equation
    def slope(x: float, result: float) -> bool:
        return result == grad(x**2, wrt=x)
```

For an API supporting both mechanisms, either is sufficient: the default
`preview=False` does not override an active feature context. A context can
enable multiple names, nested contexts combine their names, and exiting
restores the previous state, including when an exception is raised.
An empty context enables nothing additional; there is no enable-all shortcut.
Unknown names raise `bilt.errors.BiltPreviewError` before entering a context.
Calling a guarded preview API without opt-in raises the same exception.

State is context-local, not a process-wide setting. It follows Python's
`ContextVar` inheritance rules: newly created asynchronous tasks inherit
their creation context; thread inheritance depends on how the thread is
created. Changes in a separate context do not modify its parent's state.

Enable a feature where its API is used. Equations are traced at definition
time, so a preview symbolic operation must be enabled at that point. A
feature that changes planning or execution must define how its settings are
captured and applied; an ambient context must not silently change an existing
implementation's behaviour.

## Compatibility and validation

Preview APIs may change or be withdrawn before graduation. Opt-in does not
indicate that a physical model has been validated. Preview implementations
must pass normal CI, document supported cases and limitations, and explicitly
reject unsupported cases. Existing supported modelling behaviour should not
change when previews are disabled.

A feature graduates by an explicit release decision, not automatically when
a particular version is reached. At graduation the ordinary API no longer
requires opt-in. Where applicable, the old keyword argument and named context
remain accepted for a documented transition period; the release notes explain
when they may be removed. An abandoned feature may be removed with release
notes identifying the change.

## Documentation lifecycle

Keep experimental API signatures, opt-in examples, limitations and worked
examples in this section, not in the stable API reference or user guide.
Stable pages may link to this section without documenting experimental
behaviour. This section is present in each versioned documentation channel
and is separate from the release candidate site at `/preview/`.

When a feature graduates, move its validated documentation and examples into
the stable sections, update navigation and links, remove obsolete opt-in
instructions, and document any transition compatibility. When a feature is
withdrawn, remove its page, overview entry, navigation entry, and incoming
references in the same change. Do not remove or rewrite stable API material
unless that API itself changes. Update references to the new documentation
location directly; do not retain placeholder pages. Run the normal documentation checks
and strict build for either transition.
