<h1>Bilt<br><sub>Scientific and engineering modelling through equations, composition, symbolic analysis and mathematical verification</sub></h1>

[Documentation](https://bilt-framework.github.io/bilt/) · [First model](https://bilt-framework.github.io/bilt/getting-started/first-model/) · [Worked examples](https://bilt-framework.github.io/bilt/#worked-examples) · [Discussions](https://github.com/bilt-framework/bilt/discussions)

![Python 3.15+](https://img.shields.io/badge/python-3.15%2B-blue)
[![MIT License](https://img.shields.io/badge/license-MIT-green)](LICENSE)

Bilt is a Python framework for scientific and engineering models built from equations and reusable systems. Describe how quantities relate, supply what you know, and ask for the value you need. Bilt analyses the mathematical structure of the model to determine a supported calculation instead of requiring a fixed sequence of computations. Experimental verification tools also check mathematical properties of model equations.

## Quick start

Bilt requires **Python 3.15 or newer** and [uv](https://docs.astral.sh/uv/). Released wheels are available from the Bilt package index once the complete release has been published and the package index refreshed. No Rust toolchain is needed for a supported platform:

```sh
uv init --python 3.15 my-bilt-project
cd my-bilt-project
uv add bilt --index bilt=https://bilt-framework.github.io/bilt/packages/ --no-build-package bilt
```

The index targets Linux x86-64 (glibc 2.28+), macOS (Apple Silicon and Intel) and Windows x86-64. It serves both stable releases and published prereleases. Normal uv resolution prefers stable releases; to test a release candidate, pin its exact version once published (for example, `0.5.0`):

```sh
uv add "bilt==0.5.0" --index bilt=https://bilt-framework.github.io/bilt/packages/ --no-build-package bilt
```

For unreleased changes or an unsupported platform, install from GitHub with a [Rust toolchain](https://www.rust-lang.org/tools/install):

```sh
uv add "git+https://github.com/bilt-framework/bilt.git"
```

If your existing project uses Bilt from its previous GitHub location, run the appropriate `uv add` command above to update the dependency source. The named index keeps Bilt tied to its own package source rather than a similarly named package on PyPI.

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
<img src=".github/assets/bilt-uncertainty-propagation.svg" alt="Samples of uncertain output energy mapped through the same inverse relationship to an inferred efficiency distribution." width="100%">
<p>Supply values over named axes such as samples, scenarios and routes. Bilt aligns and broadcasts those axes, allowing the same relationships to be evaluated across many cases. Propagating samples is not the same as fitting a statistical model or estimating a Bayesian posterior.</p>
<p><a href="https://bilt-framework.github.io/bilt/worked_examples/battery-electric-mission-model-with-quasi-monte-carlo-broadcasting/">Battery-electric mission uncertainty analysis</a></p>
</td>
</tr>
</table>

Bilt also supports directed transforms, conditional equations, Python and JAX execution backends, and a `bilt check .` command for model definitions.

## Experimental preview features

The development version includes opt-in capabilities for:

- **Symbolic differentiation** — derive equations from energy or other physical relationships.
- **Spatial and network modelling** — describe connectivity using named coordinates, including partially prescribed boundary values.
- **Mathematical verification** — check conservation, differential identities, signs, symmetry and other properties; search for counterexamples; identify constitutive coefficients and generate bounded dimensionally compatible candidate laws.

These features are disabled by default and may change. Verification is conditional on the supplied model, physical assumptions and supported scalar mathematical fragment; it does not establish complete physical validity.

[Preview feature guide](https://bilt-framework.github.io/bilt/dev/preview-features/) · [Engineering theory notes](https://bilt-framework.github.io/bilt/dev/preview-features/verification-theory/) · [Computer science and implementation notes](https://bilt-framework.github.io/bilt/dev/preview-features/verification-implementation/) · [Engineering examples](https://bilt-framework.github.io/bilt/dev/preview-features/engineering-verification/) · [Energy-based elastic rod](https://bilt-framework.github.io/bilt/dev/preview-features/verified-elastic-rod/)

## Where next?

Match the documentation to the installed package: [stable](https://bilt-framework.github.io/bilt/) follows the latest stable release, [preview](https://bilt-framework.github.io/bilt/preview/) is available when a newer release candidate is published, and [development](https://bilt-framework.github.io/bilt/dev/) follows `main`. For older versions, consult the corresponding Git tag. The README on `main` describes development APIs; they may not yet be available in the stable wheel.

- **[First model](https://bilt-framework.github.io/bilt/getting-started/first-model/)** — a guided introduction, from a system to forward and inverse evaluation.
- **[User guide](https://bilt-framework.github.io/bilt/)** — systems, equations, units, tensors, backends and model composition.
- **[Worked examples](https://bilt-framework.github.io/bilt/#worked-examples)** — two springs, a two-shaft gas turbine, mission uncertainty and JAX.
- **[API reference](https://bilt-framework.github.io/bilt/#api-reference)** — signatures, supported operations and limitations.
- **[Model checking](https://bilt-framework.github.io/bilt/check/)** — validate model definitions locally or in CI.
- **[Migration guide](docs/getting-started/migrate-0.5.md)** — upgrade procedure for existing models.
- **[Engineering example workspace](packages/examples/README.md)** — repository-based component prototypes and instructions for running example tests.

## Development and project status

Bilt is developed at the [Aviation Impact Accelerator, University of Cambridge](https://aiazero.org/) and remains under active development. The API may change. Not every equation can be rearranged; coupled blocks currently need to be linear in the unknowns solved together. General nonlinear coupled solving and statistical calibration are not yet supported.

To contribute:

```sh
git clone https://github.com/bilt-framework/bilt.git
cd bilt
uv sync
```

For an existing checkout, update the remote with `git remote set-url origin https://github.com/bilt-framework/bilt.git`.

Questions and suggestions are welcome in [issues](https://github.com/bilt-framework/bilt/issues) and [discussions](https://github.com/bilt-framework/bilt/discussions).

Bilt provides optional coding-assistant skills: [`bilt`](.agents/skills/bilt/SKILL.md) for users and [`bilt-development`](.agents/skills/bilt-development/SKILL.md) for contributors. Install the user skill with `npx skills add bilt-framework/bilt --skill bilt`. Skills provide instructions for assistants; they do not install the Python package.

The README figures are generated from [`scripts/readme_figures.json`](scripts/readme_figures.json) with [`scripts/generate_readme_svgs.py`](scripts/generate_readme_svgs.py). Run `python scripts/generate_readme_svgs.py --check` to verify them.

### Publishing a release (maintainers)

Update the package version, merge the release changes to `main`, and push the matching Git tag (for example `0.5.1` or `0.6.0rc1`). Do not manually publish a GitHub release before the wheel workflow runs. A draft with custom release notes may be prepared in advance.

The release workflow builds and smoke-tests wheels on all four supported platforms, attaches the complete immutable wheel set to a draft, then publishes it. It automatically deploys the documentation and package index, verifies the exact version can be installed from that public index on all four platforms, and only then promotes a new stable release to the GitHub Latest badge. Wait for the release workflow to succeed before announcing the release. Public release assets must be accessible before the index can be verified, so the release may be visible before verification finishes.

To retry publication or repair an existing published release, dispatch the **release wheels** workflow from `main` with the existing tag. Existing assets are never overwritten; identical assets are reused.

```sh
gh workflow run release-wheels.yml --ref main --field tag=0.5.1
```

Maintained by [James Emberton](https://github.com/j-emberton) and [Sam Brockie](https://github.com/brocksam). [MIT license](LICENSE).
