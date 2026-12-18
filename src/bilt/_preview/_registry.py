"""Registry of implemented preview features and graduated compatibility names."""

from typing import Literal

from bilt._preview._errors import BiltPreviewError

type FeatureStatus = Literal["preview", "graduated"]

# Register a name only when the corresponding feature ships. Retain graduated
# names for the documented compatibility period.
_FEATURES: dict[str, FeatureStatus] = {
    "coordinate_connectivity": "preview",
    "ode_solves": "preview",
    "mathematical_verification": "preview",
    "nonlinear_solving": "preview",
    "symbolic_differentiation": "preview",
}


def feature_status(feature: str) -> FeatureStatus:
    """Return the registered status or reject an unknown feature."""
    try:
        return _FEATURES[feature]
    except KeyError:
        raise BiltPreviewError(feature, known=False) from None
