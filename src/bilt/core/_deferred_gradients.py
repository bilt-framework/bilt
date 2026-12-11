"""Prevent unresolved derivative nodes from entering ordinary execution planning."""

import typing

from bilt.core._equation import BasicEquation
from bilt.core._errors import BiltDefinitionError
from bilt.symbolic._differential import has_deferred_gradient

if typing.TYPE_CHECKING:
    import collections.abc

    from bilt.core._model_constituent import BiltModelConstituent


def resolve_deferred_gradients(
    components: collections.abc.Mapping[str, BiltModelConstituent],
) -> dict[str, BiltModelConstituent]:
    """Reject unresolved derivatives until a supported model resolver is available."""
    for component in components.values():
        if isinstance(component, BasicEquation) and has_deferred_gradient(component.__bilt_equation_tree__):
            msg = f"Equation {component.__bilt_name__!r} contains an unresolved deferred gradient."
            raise BiltDefinitionError(msg)
    return dict(components)
