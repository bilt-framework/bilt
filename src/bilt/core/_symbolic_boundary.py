"""Expand scalar symbolic expressions over an explicitly independent model boundary."""

import typing

from bilt._backend._python import PYTHON_BACKEND
from bilt._native import NativePlanningSession
from bilt.core._equation import BasicEquation
from bilt.core._errors import BiltDefinitionError
from bilt.core._structural_analysis._causalization_block_solver._planning import plan_blocks
from bilt.core._structural_analysis._causalization_block_solver._search import (
    SessionCandidates,
    candidate_assignments,
    start_local_search,
)
from bilt.core._structural_analysis._causalization_block_solver._structural_validation import validate_request_structure
from bilt.symbolic._atoms import SymbolType
from bilt.symbolic._expressions import Expr, TensorExpr
from bilt.symbolic._isolation._isolate import isolate
from bilt.symbolic._tree import Tree, symbol_tree
from bilt.symbolic._walk import subtrees

if typing.TYPE_CHECKING:
    import collections.abc

    from bilt.core._structural_analysis._causalization_block_solver._full_incidence_graph import FullIncidenceGraph


def symbol_name(tree: Tree) -> str:
    return typing.cast("str", tree.head.value)


def symbol_names(tree: Tree) -> set[str]:
    return {symbol_name(node) for node in subtrees(tree) if node.head.atom_type is SymbolType}


def substitute_symbols(tree: Tree, expressions: collections.abc.Mapping[str, Tree]) -> Tree:
    """Substitute simultaneously, retaining shared immutable subtrees."""
    cache: dict[Tree, Tree] = {}

    def visit(node: Tree) -> Tree:
        if node in cache:
            return cache[node]
        if node.head.atom_type is SymbolType:
            result = expressions.get(symbol_name(node), node)
        elif node.is_leaf:
            result = node
        else:
            result = Tree(node.head, tuple(visit(child) for child in node.args))
        cache[node] = result
        return result

    return visit(tree)


class BoundaryResolver:
    """Use the existing structural validator and matching for a fixed symbolic boundary."""

    def __init__(self, incidence: FullIncidenceGraph, boundary: set[str]) -> None:
        self.incidence = incidence
        self.boundary = boundary
        self.session = NativePlanningSession(incidence.native, list(boundary))
        candidates = start_local_search(incidence, boundary, None, SessionCandidates(self.session, preferred=False))
        self.assignments = next(candidate_assignments(incidence, candidates, {}))
        self.expanded = {name: symbol_tree(name) for name in boundary}
        self._sources: dict[str, frozenset[str]] = {name: frozenset() for name in boundary}

    def expand(self, tree: Tree) -> Tree:
        for target in sorted(symbol_names(tree) - self.boundary):
            self._expand_target(target)
        return substitute_symbols(tree, self.expanded)

    def expand_with_sources(self, tree: Tree) -> tuple[Tree, frozenset[str]]:
        """Return an expansion and only the source equations needed for it."""
        result = self.expand(tree)
        sources = frozenset(name for symbol in symbol_names(tree) for name in self._sources[symbol])
        return result, sources

    def _expand_target(self, target: str) -> None:
        if target in self.expanded:
            return
        if target not in self.incidence.attribute_nodes:
            msg = f"No ordinary equation defines {target!r} from the independent boundary."
            raise BiltDefinitionError(msg)
        validate_request_structure(self.incidence, self.boundary, target, session=self.session)
        blocks = plan_blocks(self.assignments, self.boundary, target, backend=PYTHON_BACKEND)
        for block in blocks:
            if block.is_cyclic:
                msg = "Deferred gradient resolution does not support coupled equation blocks."
                raise BiltDefinitionError(msg)
            step = block.steps[0]
            equation = step.operation
            if not isinstance(equation, BasicEquation) or not equation.__bilt_equation_tree__.is_equality:
                msg = "Deferred gradient resolution requires ordinary scalar equalities."
                raise BiltDefinitionError(msg)
            if any(isinstance(symbol, TensorExpr) for symbol in equation.__bilt_equation_symbols__.values()):
                msg = "Deferred gradient resolution does not support explicit tensor equations."
                raise BiltDefinitionError(msg)
            rhs = isolate(equation.__bilt_equation_tree__, Expr.symbol(step.output)).rhs.tree
            if not symbol_names(rhs) <= self.expanded.keys():
                msg = f"Unresolved dependencies while expanding {step.output!r}."
                raise BiltDefinitionError(msg)
            self.expanded[step.output] = substitute_symbols(rhs, self.expanded)
            self._sources[step.output] = frozenset({equation.__bilt_name__}).union(
                *(self._sources[name] for name in symbol_names(rhs))
            )
