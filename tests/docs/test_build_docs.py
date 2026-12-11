"""Check the strict documentation entry point without launching a build."""

import sys
from unittest.mock import Mock

import pytest

from scripts import build_docs


def test_strict_build_exec(monkeypatch: pytest.MonkeyPatch) -> None:
    execute = Mock()
    monkeypatch.setattr(build_docs.os, "execv", execute)
    monkeypatch.setattr(build_docs.sys, "platform", "darwin")
    build_docs.main()
    execute.assert_called_once_with(
        sys.executable, [sys.executable, "-m", "zensical.main", "build", "--clean", "--strict"]
    )


@pytest.mark.skipif(sys.platform != "linux", reason="Linux process affinity")
def test_build_uses_one_available_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    set_affinity = Mock()
    monkeypatch.setattr(build_docs.os, "sched_getaffinity", lambda _: {2, 4})
    monkeypatch.setattr(build_docs.os, "sched_setaffinity", set_affinity)
    monkeypatch.setattr(build_docs.os, "execv", Mock())
    build_docs.main()
    set_affinity.assert_called_once_with(0, {2})
