# Static dimensional typing experiment

Try Pyrefly's signed integer arithmetic on real Bilt equations, without changing Bilt's runtime API, dependencies or compiler checks.

The input is an ordinary Bilt alias such as `type Speed = Annotated[Quantity, LENGTH / TIME]`. The generator reads the actual Dimension object and emits a sibling stub with `type Speed = Quantity[0, 1, -1, 0, 0, 0, 0, 0]`. The eight exponents use Bilt's actual order. Python executes the original aliases; Pyrefly sees the generated types. Unit constants are derived from their runtime dimensions too.

The experiment checks compatible arithmetic, negative exponents, integer powers, conversion and a real decorated equation:

```python
@equation
def kinetic_energy(energy: Energy, mass: Mass, speed: Speed) -> bool:
    calculated: Energy = 0.5 * mass * speed**2
    return energy == calculated
```

The typed local is deliberate: Python equality is generally allowed between unrelated types. The negative fixture probes bare equality separately rather than assuming it is rejected. The bad energy equation (mass * speed) should fail both Pyrefly's assignment check and Bilt's runtime dimensional check.

## Try it

From a synced Bilt checkout, install the checker and its experimental extensions into the dev environment (not a Bilt runtime dependency):

```sh
uv pip install --no-config --python .venv/bin/python pyrefly==1.5.3 pyrefly-shape-extensions==1.4.0
uv run --no-sync python experiments/static_dimensions/prepare.py.txt /tmp/bilt-static-dimensions --check
```

The explicitly pinned experimental checker installation uses `--no-config` to avoid the workspace's dependency cooldown; normal Bilt dependency resolution is unchanged. Use a fresh output directory each time. Open the generated directory in a Pyrefly-enabled editor to try diagnostics interactively. The fixture templates use .txt to keep this opt-in experiment out of the ordinary type checkers. CI has a separate job to run it.

## Scope

This is a static projection of a small set of ordinary, untagged, relative quantity aliases and unit constants, not a drop-in replacement for Bilt's full typing API. It retains pointwise quantity semantics but doesn't infer tensor domains or distinguish scalar and tensor magnitudes. Absolute units, tags, unknown or fractional powers, arbitrary alias modules and equation equality integration are not covered. The runtime compiler remains authoritative and conservation checking is unchanged. The generator executes the trusted local alias module; it is not intended for untrusted source.
