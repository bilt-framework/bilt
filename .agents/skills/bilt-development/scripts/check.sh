#!/usr/bin/env bash
set -euo pipefail

# Run the checks used by Bilt's pull-request CI from any working directory.
repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)"
cd "$repo_root"

if [[ ! -f pyproject.toml || ! -f prek.toml ]]; then
  printf 'Expected a Bilt checkout at %s\n' "$repo_root" >&2
  exit 1
fi

collect_failures=false
failed_checks=()
last_status=0

run() {
  printf '\n> '
  printf '%q ' "$@"
  printf '\n'
  last_status=0
  "$@" || last_status=$?
  if (( last_status != 0 )); then
    if [[ "$collect_failures" == false ]]; then
      return "$last_status"
    fi
    failed_checks+=("$* (exit $last_status)")
  fi
  return 0
}

# Match CI's locked environment and point PyO3 at uv's Python.
export UV_LOCKED=1
run uv sync --all-extras --all-groups
export PYO3_PYTHON
PYO3_PYTHON="$(uv run python -c 'import sys; print(sys.executable)')"
if [[ "$(uname -s)" == "Linux" ]]; then
  python_library_dir="$(uv run python -c 'import sysconfig; print(sysconfig.get_config_var("LIBDIR") or "")')"
  if [[ -z "$python_library_dir" ]]; then
    printf 'Could not determine the Python shared-library directory.\n' >&2
    exit 1
  fi
  export LD_LIBRARY_PATH="$python_library_dir${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi
collect_failures=true

run uv run python scripts/generate_readme_svgs.py --check
run uv run ruff check
run uv run ruff format --check
run uv run pyrefly check
run uv run ty check
run uv run pytest --durations=100 --durations-min=0.01

# Exercise the structural-planning regression checks used in CI.
run uv run --with pytest-benchmark==5.3.1 pytest benchmarks/test_nested_coupled_plan_search.py benchmarks/test_subsystem_boundary_search.py benchmarks/test_recycle_settlement.py --benchmark-disable --search-rounds=1 --timeout=30
run uv run --with pytest-benchmark==5.3.1 pytest benchmarks/test_coupled_group_planning.py --benchmark-disable --search-rounds=1 --timeout=30
run uv run --with pytest-benchmark==5.3.1 pytest benchmarks/test_coupled_linear_analysis.py benchmarks/test_coupled_linear_evaluation.py benchmarks/test_linear_benchmark.py --benchmark-disable --search-rounds=1 --timeout=30
run uv run --with pytest-benchmark==5.3.1 pytest benchmarks/test_compact_incidence.py benchmarks/test_symbolic_compiler.py --benchmark-disable --search-rounds=1 --timeout=30

# Bounded transfer-inclusive timings, without performance thresholds.
run uv run --with pytest-benchmark==5.3.1 pytest benchmarks/test_coupled_linear_analysis.py benchmarks/test_symbolic_compiler.py benchmarks/test_coupled_group_planning.py -k 'test_native_block_compilation or test_affine_block_boundary or test_tensor_block_boundary or test_native_dependency_planning or test_native_incidence_scope or test_native_dm_decomposition or test_native_candidate_matching or test_native_coupling_proof or test_native_producer_hints' --benchmark-only --search-rounds=5 --timeout=30

run uv run --with pytest-benchmark==5.3.1 pytest benchmarks/test_symbolic_compiler.py -k 'test_native_affine_isolation or test_scalar_affine_compilation or test_native_inverse_isolation or test_scalar_inverse_compilation or test_symbolic_forest_reuse' --benchmark-only --search-rounds=10 --timeout=30
run uv run pytest benchmarks/test_physical_verification.py benchmarks/test_adversarial_verification.py benchmarks/test_verification_metrics.py benchmarks/test_verification_report.py --benchmark-disable --timeout=30

run cargo fmt --all -- --check
run cargo clippy --all-targets --all-features -- -D warnings
run cargo test --all-targets --all-features
run uv run python scripts/build_docs.py
if (( last_status == 0 )); then
  run uv run python scripts/check_docs_rendering.py
  run node .github/scripts/check-docs-execution.mjs site
else
  printf '\nSkipping rendered documentation checks because the build failed.\n'
fi
run uv run prek run --all-files

if (( ${#failed_checks[@]} > 0 )); then
  printf '\nFailed Bilt development checks:\n' >&2
  printf '  %s\n' "${failed_checks[@]}" >&2
  exit 1
fi

printf '\nAll Bilt development checks passed.\n'
