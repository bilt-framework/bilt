"""Exercise generic mathematical workflows in a fresh process without physics templates."""

import subprocess
import sys
from pathlib import Path


def test_generic_workflows_without_physics_imports() -> None:
    root = Path(__file__).resolve().parents[1]
    script = """
import sys
sys.modules["bilt.physics"] = None
import pytest
raise SystemExit(pytest.main(sys.argv[1:]))
"""
    result = subprocess.run(  # noqa: S603 - fixed interpreter and repository test paths
        [
            sys.executable,
            "-c",
            script,
            "-q",
            "tests/api/test_verify_properties.py",
            "tests/api/test_constitutive_identification.py",
            "tests/api/test_constitutive_synthesis.py",
            "tests/api/test_theory_independent_workflow.py",
            "packages/examples/tests/test_engineering_verification.py",
            "packages/examples/tests/test_engineering_models.py",
        ],
        cwd=root,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
