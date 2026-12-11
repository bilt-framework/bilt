"""Check the strict documentation entry point without launching a build."""

import os
import runpy
import sys
from pathlib import Path
from unittest.mock import Mock

import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "build_docs.py"


def test_strict_build_exec(monkeypatch: pytest.MonkeyPatch) -> None:
    execute = Mock()
    monkeypatch.setattr(os, "execv", execute)
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setenv("MPLBACKEND", "svg")
    runpy.run_path(str(SCRIPT), run_name="__main__")
    execute.assert_called_once_with(
        sys.executable, [sys.executable, "-m", "zensical.main", "build", "--clean", "--strict"]
    )
    assert os.environ["MPLBACKEND"] == "Agg"


@pytest.mark.skipif(sys.platform != "linux", reason="Linux process affinity")
def test_build_uses_one_available_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    set_affinity = Mock()
    monkeypatch.setattr(os, "sched_getaffinity", lambda _: {2, 4})
    monkeypatch.setattr(os, "sched_setaffinity", set_affinity)
    monkeypatch.setattr(os, "execv", Mock())
    monkeypatch.setenv("MPLBACKEND", "svg")
    runpy.run_path(str(SCRIPT), run_name="__main__")
    set_affinity.assert_called_once_with(0, {2})
