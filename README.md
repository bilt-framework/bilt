<h1>Bilt<br><sub>Scientific and engineering modelling through equations, composition, symbolic analysis and mathematical verification</sub></h1>

[Documentation](https://bilt-framework.github.io/bilt/) · [First model](https://bilt-framework.github.io/bilt/getting-started/first-model/) · [Worked examples](https://bilt-framework.github.io/bilt/#worked-examples) · [Discussions](https://github.com/bilt-framework/bilt/discussions)

![Python 3.15+](https://img.shields.io/badge/python-3.15%2B-blue)
[![MIT License](https://img.shields.io/badge/license-MIT-green)](LICENSE)

Bilt is a Python framework for scientific and engineering models built from equations and reusable systems. Describe how quantities relate, supply what you know, and ask for the value you need.

Rather than prescribing a calculation sequence, Bilt analyses the mathematical structure of a model to plan supported computations. The same approach underpins composition, dimensional checking and experimental mathematical verification.

## Quick start

Bilt requires **Python 3.15 or newer** and [uv](https://docs.astral.sh/uv/). Install a released wheel from the Bilt package index:

```sh
uv init --python 3.15 my-bilt-project
cd my-bilt-project
uv add bilt --index bilt=https://bilt-framework.github.io/bilt/packages/ --no-build-package bilt
```

Replace `main.py` with this model:

```python
from bilt import Implementation, Interface, equation, field, system


@system
class Converter(metaclass=Interface):
    energy_in: float = field()
    energy_out: float = field()
    efficiency: float = field()


@equation
def energy_balance(energy_in: float, energy_out: float, efficiency: float) -> bool:
    return energy_out == energy_in * efficiency


model = Implementation(Converter, [energy_balance])

with model:
    print(Converter(energy_in=100.0, efficiency=0.4).energy_out)  # 40.0
    print(Converter(energy_out=40.0, efficiency=0.4).energy_in)  # 100.0
```

Run it with `uv run python main.py`. Both requests use the **same equation**; only the known values and the requested output change.

[Build your first model step by step](https://bilt-framework.github.io/bilt/getting-started/first-model/)

<details>
<summary>Installation alternatives and supported platforms</summary>

No Rust toolchain is required for released wheels on supported platforms. The index targets Linux x86-64 (glibc 2.28+), macOS (Apple Silicon and Intel) and Windows x86-64. It serves both stable releases and published prereleases. Normal uv resolution prefers stable releases; to test a release candidate, pin its exact version once published (replace the example version below as appropriate):

```sh
uv add "bilt==0.5.0" --index bilt=https://bilt-framework.github.io/bilt/packages/ --no-build-package bilt
```

For unreleased changes or an unsupported platform, install from GitHub with a [Rust toolchain](https://www.rust-lang.org/tools/install):

```sh
uv add "git+https://github.com/bilt-framework/bilt.git"
```

If your existing project uses Bilt from its previous GitHub location, run the appropriate `uv add` command above to update the dependency source. The named index keeps Bilt tied to its own package source rather than a similarly named package on PyPI.

</details>

## Why Bilt?

<table>
<tr>
<td width="50%" valign="top">
<h3>One model, different questions</h3>
<img src=".github/assets/bilt-multiple-questions.svg" alt="Energy balance model evaluated in three directions: forward, inverse and parameter identification." width="100%">
<p>The same relationships can be used for forward calculations, inverse questions or parameter identification where supported. You do not need to write a separate function for each direction.</p>
<p><a href="https://bilt-framework.github.io/bilt/guide/equations-and-acausal-modelling/">Equations and acausal modelling</a></p>
</td>
<td width="50%" valign="top">
<h3>Reusable systems and coupled equations</h3>
<img src=".github/assets/bilt-systems-of-systems.svg" alt="Two reusable spring systems connected by parent equations, with Bilt solving a coupled linear block across both subsystem boundaries." width="100%">
<p>Build larger models from reusable systems. Bilt can solve supported coupled linear equations across subsystem boundaries without requiring you to flatten the model or assemble the matrix yourself.</p>
<p><a href="https://bilt-framework.github.io/bilt/worked_examples/two-springs-in-series/">Two springs in series</a> · <a href="https://bilt-framework.github.io/bilt/guide/coupled-systems/">Coupled systems</a></p>
</td>
</tr>
<tr>
<td width="50%" valign="top">
<h3>Physical quantities and dimensional analysis</h3>
<img src=".github/assets/bilt-dimensional-analysis.svg" alt="Unit conversion from 36 km/h to 10 m/s, followed by a five-second distance calculation giving 50 m, with valid and invalid dimensional relationships." width="100%">
<p>Declare physical dimensions on model fields. Bilt checks equation dimensions and converts compatible units during evaluation.</p>
<p><a href="https://bilt-framework.github.io/bilt/guide/units/">Units in models</a> · <a href="https://bilt-framework.github.io/bilt/api/quantity-annotations/">Quantity annotations</a></p>
</td>
<td width="50%" valign="top">
<h3>Named tensors and uncertainty propagation</h3>
<img src=".github/assets/bilt-uncertainty-propagation.svg" alt="Output-energy uncertainty propagates to efficiency for a fixed route; named axes align samples and routes." width="100%">
<p>Supply values over named axes such as samples, scenarios and routes. Bilt aligns and broadcasts those axes, allowing the same relationships to be evaluated across many cases. Propagating samples is not the same as fitting a statistical model or estimating a Bayesian posterior.</p>
<p><a href="https://bilt-framework.github.io/bilt/worked_examples/battery-electric-mission-model-with-quasi-monte-carlo-broadcasting/">Battery-electric mission uncertainty analysis</a></p>
</td>
</tr>
</table>

### Additional modelling and execution capabilities

- **[Directed transforms](https://bilt-framework.github.io/bilt/guide/transforms-and-implementations/)** — combine equations with fixed-direction calculations, such as performance correlations and numerical routines.
- **[Conditional equations](https://bilt-framework.github.io/bilt/guide/equations-and-acausal-modelling/)** — express piecewise relationships and different operating regimes using `if/else` and `match/case`.
- **[Python and JAX backends](https://bilt-framework.github.io/bilt/guide/backends/)** — separate model definitions from execution, with optional JAX compilation for compatible computations.
- **[Model checking](https://bilt-framework.github.io/bilt/check/)** — run `bilt check .` to detect supported model-definition and API errors without numerical inputs, locally or in CI.

## Experimental preview features

These opt-in capabilities are under active research and may change.

<table>
<tr>
<td width="50%" valign="top">
<h3>Derive equations</h3>
<img src=".github/assets/bilt-symbolic-differentiation.svg" alt="A spring energy law differentiated to obtain tensile force and tangent stiffness." width="100%">
<p>Symbolic differentiation derives relationships from energy functions and other physical expressions.</p>
<p><a href="https://bilt-framework.github.io/bilt/dev/preview-features/symbolic-derivatives/">Symbolic differentiation guide</a></p>
</td>
<td width="50%" valign="top">
<h3>Model spatial and connected systems</h3>
<img src=".github/assets/bilt-coordinate-connectivity.svg" alt="Three elastic rod cells connect four displacement nodes through left and right coordinate mappings, with a prescribed left displacement and applied right force." width="100%">
<p>Named coordinates express grid and network connectivity, including partially prescribed boundary conditions.</p>
<p><a href="https://bilt-framework.github.io/bilt/dev/preview-features/verified-elastic-rod/">Energy-based elastic rod</a></p>
</td>
</tr>
</table>

### Verify mathematical properties and identify constitutive laws

![An incorrect kinetic energy equation passes dimensional checking but fails an independently specified energy–momentum identity; correcting the coefficient establishes the identity.](.github/assets/bilt-mathematical-verification.svg)

Check conservation, derivative identities, signs and symmetry; search for validated counterexamples; determine which constitutive coefficients follow from physical laws and generate bounded dimensionally compatible candidates.

Verification is conditional on the equations, assumptions and supported scalar mathematical fragment. It is not a proof of complete physical validity.

[Preview feature guide](https://bilt-framework.github.io/bilt/dev/preview-features/) · [Engineering theory notes](https://bilt-framework.github.io/bilt/dev/preview-features/verification-theory/) · [Computer science and implementation notes](https://bilt-framework.github.io/bilt/dev/preview-features/verification-implementation/) · [Engineering examples](https://bilt-framework.github.io/bilt/dev/preview-features/engineering-verification/)


## Documentation and examples

Choose documentation matching your installed version: [stable](https://bilt-framework.github.io/bilt/) (latest release), [release candidate](https://bilt-framework.github.io/bilt/preview/) (when available), or [development](https://bilt-framework.github.io/bilt/dev/) (main). Older versions are available via Git tags. Development APIs may not yet be in stable wheels.

- [User guide and API reference](https://bilt-framework.github.io/bilt/) — modelling, units, tensors, composition and backends.
- [Worked examples](https://bilt-framework.github.io/bilt/#worked-examples) — springs, gas turbines, mission uncertainty and JAX.
- [Model checking](https://bilt-framework.github.io/bilt/check/) — check model definitions locally or in CI.
- [Migration guide](https://bilt-framework.github.io/bilt/dev/getting-started/migrate-0.5/) and [engineering example workspace](packages/examples/README.md).

### Coding-assistant support

The optional [Bilt modelling skill](.agents/skills/bilt/SKILL.md) provides coding assistants with instructions for building models using Bilt's public API.

```sh
npx skills add bilt-framework/bilt --skill bilt
```

This installs assistant instructions, not the Python package.

## Research and collaboration

Bilt is developed by the [Aviation Impact Accelerator](https://aiazero.org/) at the Whittle Laboratory, University of Cambridge. Although developed in the context of sustainable aviation, Bilt is designed as a general-purpose framework for scientific and engineering modelling across application domains. Research focuses on symbolic and structural analysis of equation-oriented models, mathematical verification, physics-constrained constitutive identification and reusable, reproducible engineering models.

We welcome collaboration with engineers and scientists applying Bilt to real-world modelling problems, as well as researchers exploring numerical methods, symbolic computation, programming languages and formal methods. We are particularly interested in new engineering applications, challenging modelling problems and opportunities for joint research.

Share your ideas or get in touch through [GitHub discussions](https://github.com/bilt-framework/bilt/discussions).

### Project status

The API is under active development. Not every equation can be rearranged; coupled blocks currently need to be linear in the jointly solved unknowns. General nonlinear coupled solving and statistical calibration are not yet supported.

## Contributing

Contributions to the framework, documentation and engineering examples are welcome. Report bugs in [GitHub issues](https://github.com/bilt-framework/bilt/issues) or ask questions and share ideas in [discussions](https://github.com/bilt-framework/bilt/discussions).

See the [contributing guide](CONTRIBUTING.md) for development setup and repository conventions.

## Maintainers and licence

Maintained by [James Emberton](https://github.com/j-emberton) and [Sam Brockie](https://github.com/brocksam). Released under the [MIT licence](LICENSE).
