"""Errors for preview feature access."""

__all__ = ["BiltPreviewError"]

from bilt._base_error import BiltError


class BiltPreviewError(BiltError):
    """A feature is unknown or requires explicit preview opt-in."""

    def __init__(self, feature: str, *, known: bool) -> None:
        self.feature = feature
        self.known = known
        if known:
            message = (
                f"{feature!r} is a preview feature. Enable it with preview=True where supported, "
                f"or use with bilt.preview({feature!r}): around the API call. "
                "Preview APIs and behaviour may change in future releases."
            )
        else:
            message = (
                f"Unknown preview feature {feature!r}. Check the preview feature documentation for your Bilt version."
            )
        super().__init__(message)
