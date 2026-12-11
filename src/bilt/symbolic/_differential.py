"""Symbolic operations whose derivatives require model dependency information."""

from bilt.symbolic._atoms import Atom, OpType
from bilt.symbolic._tree import Tree
from bilt.symbolic._walk import subtrees

DEFERRED_GRAD = Atom(OpType, "deferred_grad")


def has_deferred_gradient(tree: Tree) -> bool:
    """Return whether a tree contains an unresolved model derivative."""
    return any(node.head is DEFERRED_GRAD for node in subtrees(tree))
