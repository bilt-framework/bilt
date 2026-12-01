"""Shared recognition of obsolete public constructors."""

import ast
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from bilt._tooling.source.lexical import LexicalVisitor

QUANTITY_TYPES = frozenset({"bilt.Quantity", "bilt.units.Quantity"})
QUANTITY_TENSOR = "bilt.QuantityTensor"
TENSOR = "bilt.Tensor"
QUANTITY_KINDS = QUANTITY_TYPES | {QUANTITY_TENSOR}

CONSTRUCTORS = {
    "bilt.Quantity": "multiply a number by a unit, e.g. 2.0 * meter",
    "bilt.units.Quantity": "multiply a number by a unit, e.g. 2.0 * meter",
    "bilt.QuantityTensor": "use tensor(..., unit=...)",
    "bilt.Tensor": "use tensor(...)",
    "bilt.Number": "use a plain number or tensor(...)",
    "bilt.Tensor.scalar": "use tensor(value), or tensor(value, unit=...)",
}


def obsolete_constructor(node: ast.expr, context: LexicalVisitor) -> str | None:
    """Resolve constructor references without inferring the types of values."""
    if not isinstance(node, ast.Call):
        return None
    kind = context.resolve(node.func)
    return kind if kind in CONSTRUCTORS else None


def constructor_message(kind: str) -> str:
    return f"Obsolete constructor {kind}; {CONSTRUCTORS[kind]} instead."
