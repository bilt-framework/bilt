# Contributing to Bilt

Questions and suggestions are welcome in [issues](https://github.com/bilt-framework/bilt/issues) and [discussions](https://github.com/bilt-framework/bilt/discussions).

## Development setup

```sh
git clone https://github.com/bilt-framework/bilt.git
cd bilt
uv sync --locked --all-extras --all-groups
```

For an existing checkout, update the remote with `git remote set-url origin https://github.com/bilt-framework/bilt.git`.

Run `uv run pytest` for the test suite and consult the [developer skill](.agents/skills/bilt-development/SKILL.md) for repository conventions. Keep experimental features and documentation explicitly separated from stable APIs.

### Coding-assistant support

The optional [bilt-development skill](.agents/skills/bilt-development/SKILL.md) provides repository-specific instructions for coding assistants working on Bilt itself. The [bilt modelling skill](.agents/skills/bilt/SKILL.md) is intended for users building models with the public API.

## Native compiler development

See the [native compiler conventions](rust/README.md) and [benchmark baseline procedure](benchmarks/README.md#native-compiler-migration-baseline) before migrating compiler components to Rust.

The editable build cache tracks Rust sources, Cargo manifests and lockfile, and the Rust toolchain file. After pulling changes or switching branches, use `uv sync` or `uv run` to rebuild the native extension when those inputs change. Unchanged builds remain cached; ordinary edits to Python source do not require a native rebuild.

If a checkout already has a stale native extension or you change build settings outside those tracked inputs, force a rebuild with:

```sh
uv sync --locked --all-extras --all-groups --reinstall-package bilt --refresh-package bilt
```

## README figures

The README figures are generated from [`scripts/readme_figures.json`](scripts/readme_figures.json) with [`scripts/generate_readme_svgs.py`](scripts/generate_readme_svgs.py). Run `python scripts/generate_readme_svgs.py --check` to verify them.

## Publishing a release (maintainers)

Update the package version, merge the release changes to `main`, and push the matching Git tag (for example `0.5.1` or `0.6.0rc1`). Do not manually publish a GitHub release before the wheel workflow runs. A draft with custom release notes may be prepared in advance.

The release workflow builds and smoke-tests wheels on all four supported platforms, attaches the complete immutable wheel set to a draft, then publishes it. It automatically deploys the documentation and package index, verifies the exact version can be installed from that public index on all four platforms, and only then promotes a new stable release to the GitHub Latest badge. Wait for the release workflow to succeed before announcing the release. Public release assets must be accessible before the index can be verified, so the release may be visible before verification finishes.

To retry publication or repair an existing published release, dispatch the **release wheels** workflow from `main` with the existing tag. Existing assets are never overwritten; identical assets are reused.

```sh
gh workflow run release-wheels.yml --ref main --field tag=0.5.1
```

### Validating a published release candidate

After the release workflow has published and verified the candidate, dispatch
the **Published wheel validation** workflow with the exact version, for example:

```sh
gh workflow run validate-published-wheels.yml --ref main -f version=0.6.0rc1
```

The workflow installs only binary distributions from the Bilt package index on
the four release platforms. It exercises the nonlinear and ODE extras in
separate environments, and JAX on Linux. It also compares the candidate with
0.5.0 in one dependency environment on a single Linux runner; the uploaded
artifact contains the dependency list and fresh-process timing samples.
This is a numerical smoke test and a performance signal, not a benchmark
guarantee. During pull request checks the workflow instead tests the already
published 0.5.0 wheel; it does not claim to validate an unpublished candidate.
