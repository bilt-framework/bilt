__all__ = ["IsolatedTree"]

import typing
from dataclasses import dataclass

from bilt.symbolic._tree import Tree

if typing.TYPE_CHECKING:
    from bilt.symbolic._atoms import Atom
    from bilt.symbolic._expressions import Expr


@dataclass(frozen=True, slots=True)
class IsolatedTree:
    relation_head: Atom
    target: Expr
    rhs: Expr

    def as_tree(self) -> Tree:
        return Tree(self.relation_head, (self.target.rep, self.rhs.rep))
