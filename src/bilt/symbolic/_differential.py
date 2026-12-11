"""Symbolic operations whose derivatives require model dependency information."""

import typing

from bilt.symbolic._atoms import Atom, OpType
from bilt.symbolic._walk import subtrees

if typing.TYPE_CHECKING:
    from bilt.symbolic._tree import Tree

DEFERRED_GRAD = Atom(OpType, "deferred_grad")


def has_deferred_gradient(tree: Tree) -> bool:
    """Return whether a tree contains an unresolved model derivative."""
    return any(node.head is DEFERRED_GRAD for node in subtrees(tree))
