"""Context-local preview opt-in and a common API entry-point guard."""

import contextlib
import contextvars
import typing

from bilt._preview._errors import BiltPreviewError
from bilt._preview._registry import feature_status

if typing.TYPE_CHECKING:
    import collections.abc

_enabled_features: contextvars.ContextVar[frozenset[str]] = contextvars.ContextVar(
    "bilt_preview_features", default=frozenset()
)


@contextlib.contextmanager
def preview(*features: str) -> collections.abc.Generator[None]:
    """Enable named preview features within the current context.

    Nested scopes combine features; exit restores the previous state even
    on exceptions. An empty scope enables nothing additional.
    """
    for feature in features:
        feature_status(feature)

    token = _enabled_features.set(_enabled_features.get() | frozenset(features))
    try:
        yield
    finally:
        _enabled_features.reset(token)


def preview_enabled(feature: str) -> bool:
    """Check an implemented feature without raising for an inactive preview."""
    return feature_status(feature) == "graduated" or feature in _enabled_features.get()


def require_preview(feature: str, *, enabled: bool = False) -> None:
    """Allow a registered feature if graduated or explicitly opted into."""
    if preview_enabled(feature) or enabled is True:
        return
    raise BiltPreviewError(feature, known=True)
