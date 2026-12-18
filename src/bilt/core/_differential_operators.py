"""Point conditions on symbolic model quantities."""

from bilt._preview import require_preview
from bilt.core._equation_tracing import is_tracing_equation
from bilt.core._errors import BiltDefinitionError
from bilt.symbolic._differential import AT
from bilt.symbolic._expressions import Expr, as_tree
from bilt.symbolic._tree import Tree


def _state_and_coordinate(value: object, wrt: object) -> tuple[Tree, Tree]:
    if not is_tracing_equation():
        msg = "Differential operators must be used inside an @equation."
        raise BiltDefinitionError(msg)
    if not isinstance(value, Expr) or not value.is_symbol or not isinstance(wrt, Expr) or not wrt.is_symbol:
        msg = "Differential operators require named state and independent coordinate ports."
        raise BiltDefinitionError(msg)
    if value.tree is wrt.tree:
        msg = "The state and independent coordinate must be different ports."
        raise BiltDefinitionError(msg)
    return value.tree, wrt.tree


def at(value: object, *, wrt: object, where: object, preview: bool = False) -> Expr:
    """Declare a state value at a specified independent coordinate."""
    require_preview("ode_solves", enabled=preview)
    return Expr(Tree(AT, (*_state_and_coordinate(value, wrt), as_tree(where))))
