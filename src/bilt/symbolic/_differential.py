"""Symbolic operations whose derivatives require model dependency information."""

import typing

from bilt.symbolic._atoms import Atom, OpType
from bilt.symbolic._walk import subtrees

if typing.TYPE_CHECKING:
    from bilt.symbolic._tree import Tree

AT = Atom(OpType, "at")

DEFERRED_GRAD = Atom(OpType, "deferred_grad")
_AUTOMATIC_ARGUMENT_COUNT = 2


def is_automatic_gradient(tree: Tree) -> bool:
    """A deferred node without explicit independent selectors."""
    return tree.head is DEFERRED_GRAD and len(tree.args) == _AUTOMATIC_ARGUMENT_COUNT


def has_automatic_gradient(tree: Tree) -> bool:
    """Whether the tree needs a request-specific independent boundary."""
    return any(is_automatic_gradient(node) for node in subtrees(tree))


def has_deferred_gradient(tree: Tree) -> bool:
    """Return whether a tree contains an unresolved model derivative."""
    return any(node.head is DEFERRED_GRAD for node in subtrees(tree))
