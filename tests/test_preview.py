import asyncio
from concurrent.futures import ThreadPoolExecutor
from contextvars import Context

import pytest

from bilt import preview
from bilt._preview import _registry, require_preview
from bilt.errors import BiltPreviewError

FIRST = "test_first"
SECOND = "test_second"
GRADUATED = "test_graduated"


@pytest.fixture(autouse=True)
def register_test_features(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(_registry, "_FEATURES", {FIRST: "preview", SECOND: "preview", GRADUATED: "graduated"})


def _assert_disabled(feature: str = FIRST) -> None:
    with pytest.raises(BiltPreviewError, match="is a preview feature") as caught:
        require_preview(feature)
    assert caught.value.feature == feature
    assert caught.value.known


def test_default_disabled_and_explicit_opt_in() -> None:
    _assert_disabled()
    require_preview(FIRST, enabled=True)
    _assert_disabled()


def test_context_is_feature_specific_and_false_is_not_a_veto() -> None:
    with preview(FIRST):
        require_preview(FIRST)
        require_preview(FIRST, enabled=False)
        _assert_disabled(SECOND)
    _assert_disabled()


def test_nested_and_duplicate_features_restore_previous_scope() -> None:
    with preview(FIRST, FIRST):
        with preview(SECOND, FIRST):
            require_preview(FIRST)
            require_preview(SECOND)
        require_preview(FIRST)
        _assert_disabled(SECOND)
    _assert_disabled()
    _assert_disabled(SECOND)


def test_empty_scope_does_not_enable_all_features() -> None:
    with preview():
        _assert_disabled()
    with preview(FIRST), preview():
        require_preview(FIRST)
        _assert_disabled(SECOND)


def test_exception_restores_context() -> None:
    message = "example failure"
    with pytest.raises(RuntimeError, match=message), preview(FIRST):
        raise RuntimeError(message)
    _assert_disabled()


def test_unknown_feature_is_rejected_even_with_explicit_opt_in() -> None:
    with pytest.raises(BiltPreviewError, match="Unknown preview feature") as caught:
        require_preview("missing", enabled=True)
    assert caught.value.feature == "missing"
    assert not caught.value.known


def test_invalid_context_does_not_enable_any_features() -> None:
    with preview(SECOND):
        with pytest.raises(BiltPreviewError, match="Unknown preview feature"), preview(FIRST, "missing"):
            pytest.fail("Invalid context must not be entered.")
        _assert_disabled()
        require_preview(SECOND)
    _assert_disabled(SECOND)


def test_graduated_feature_accepts_old_and_new_usage() -> None:
    require_preview(GRADUATED)
    require_preview(GRADUATED, enabled=True)
    with preview(GRADUATED):
        require_preview(GRADUATED)
        _assert_disabled()


def test_independent_thread_context() -> None:
    with ThreadPoolExecutor(max_workers=1) as executor, preview(FIRST):
        executor.submit(Context().run, _assert_disabled).result()
        require_preview(FIRST)
    _assert_disabled()


def test_async_tasks_inherit_and_isolate_context() -> None:
    async def check_enabled() -> None:
        await asyncio.sleep(0)
        require_preview(FIRST)
        with preview(SECOND):
            await asyncio.sleep(0)
            require_preview(SECOND)
        _assert_disabled(SECOND)

    async def check_disabled() -> None:
        await asyncio.sleep(0)
        _assert_disabled()
        _assert_disabled(SECOND)

    async def run() -> None:
        outside = asyncio.create_task(check_disabled())
        with preview(FIRST):
            inside = asyncio.create_task(check_enabled())
            await asyncio.gather(outside, inside)
            require_preview(FIRST)
            _assert_disabled(SECOND)
        _assert_disabled()

    asyncio.run(run())
