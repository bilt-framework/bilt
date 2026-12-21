"""Transfer existing symbolic expressions to native compiler-owned storage.

The Python model remains the source of symbolic identities during migration.
The sidecar retains exact source atoms and trees for provenance and for
payloads not yet interpreted by the native compiler.
"""

import dataclasses
import struct
import typing

from bilt._native import NativeDag
from bilt.symbolic import _atoms as ops
from bilt.symbolic._differential import AT, DEFERRED_GRAD
from bilt.symbolic._errors import BiltSymbolicError
from bilt.symbolic._tree import Tree, int_tree

if typing.TYPE_CHECKING:
    from collections.abc import Iterable


# Recognise operators by identity, just as the existing symbolic passes do.
# An arbitrary AtomType or an atom with the same printed name is not an op.
_OPERATORS = frozenset(
    (
        ops.ADD,
        ops.MUL,
        ops.POW,
        ops.NEG,
        ops.INV,
        ops.CONDITIONAL,
        ops.WHERE,
        ops.MASK_AND,
        ops.MASK_OR,
        ops.MASK_NOT,
        ops.MEAN,
        ops.SUM,
        ops.GROUP_SUM,
        ops.MIN,
        ops.MAX,
        ops.PROD,
        ops.ISEL,
        ops.SEL,
        ops.EQUALS,
        ops.NOT_EQUALS,
        ops.LESS_THAN,
        ops.LESS_THAN_OR_EQUALS,
        ops.GREATER_THAN,
        ops.GREATER_THAN_OR_EQUALS,
        AT,
        DEFERRED_GRAD,
    )
)


def _symbol_specification(value: object) -> tuple[str, str]:
    if type(value) is not str:
        return "opaque_symbol", ""
    try:
        value.encode("utf-8")
    except UnicodeEncodeError:
        # A Python string may contain lone surrogates; preserve it in
        # the sidecar rather than changing it or passing invalid UTF-8.
        return "opaque_symbol", ""
    return "symbol", value


def _atom_specification(atom: ops.Atom) -> tuple[str, str]:  # noqa: PLR0911 - explicit atom dispatch
    if atom in _OPERATORS:
        return "operator", str(atom.value)

    value = atom.value
    # Exact built-in types avoid coercing arbitrary hashable Python objects
    # (including custom numeric subclasses) into a different value.
    if atom.atom_type is ops.SymbolType:
        return _symbol_specification(value)
    if atom.atom_type is ops.IntType:
        return ("integer", hex(value)) if type(value) is int else ("opaque_integer", "")
    if atom.atom_type is ops.FloatType and type(value) is float:
        return "float", struct.pack(">d", value).hex()
    if atom.atom_type is ops.AxisType and type(value) is int:
        return "axis_index", hex(value)
    if atom.atom_type is ops.NamedAxisType:
        return "named_axis", ""
    if atom.atom_type is ops.CoordinateType:
        return "coordinate", ""
    if atom.atom_type is ops.QuantityType:
        return "quantity", ""
    return "opaque", ""


@dataclasses.dataclass(frozen=True, slots=True)
class NativeExpressionGraph:
    """Native graph and exact source identity tables, scoped to one import.

    IDs are graph-local indices, never Python memory addresses or persistent
    identifiers. Use the native graph for operations, not per-node Python
    callbacks. The source tables are only for translation back to Python and
    metadata/provenance.
    """

    dag: NativeDag
    atoms: tuple[ops.Atom, ...]
    trees: tuple[Tree, ...]

    @classmethod
    def from_trees(cls, roots: Iterable[Tree]) -> typing.Self:
        """Import a forest in one FFI call with a shared, postorder node table."""
        return cls._import(roots)

    @classmethod
    def _import(cls, roots: Iterable[Tree], *, prefix: NativeExpressionGraph | None = None) -> typing.Self:
        requested = tuple(roots)
        atoms = list(prefix.atoms) if prefix is not None else []
        trees = list(prefix.trees) if prefix is not None else []
        first_new_atom = len(atoms)
        atom_ids = {atom: index for index, atom in enumerate(atoms)}
        node_ids = {tree: index for index, tree in enumerate(trees)}
        rows: list[tuple[int, list[int]]] = []
        pending = [(root, False) for root in reversed(requested)]
        visiting: set[Tree] = set()

        # Iterative postorder supports deep shared DAGs without recursion or
        # repeatedly exporting a common subtree for different parents/roots.
        while pending:
            tree, expanded = pending.pop()
            if tree in node_ids:
                continue
            if not expanded:
                if tree in visiting:
                    message = "Cyclic expression cannot be imported into the native symbolic DAG."
                    raise BiltSymbolicError(message)
                visiting.add(tree)
                pending.append((tree, True))
                pending.extend((child, False) for child in reversed(tree.args))
                continue

            visiting.remove(tree)
            if tree.head not in atom_ids:
                atom_ids[tree.head] = len(atoms)
                atoms.append(tree.head)
            node_ids[tree] = len(trees)
            trees.append(tree)
            rows.append((atom_ids[tree.head], [node_ids[child] for child in tree.args]))

        encoded_atoms = [_atom_specification(atom) for atom in atoms[first_new_atom:]]
        root_ids = [node_ids[root] for root in requested]
        dag = (
            NativeDag(encoded_atoms, rows, root_ids)
            if prefix is None
            else prefix.dag.extend(encoded_atoms, rows, root_ids)
        )
        return cls(dag, tuple(atoms), tuple(trees))

    def extend_roots(self, roots: Iterable[Tree]) -> NativeExpressionGraph:
        """Reuse the immutable source prefix, transferring only newly reached nodes."""
        return self._import(roots, prefix=self)

    def project(self, roots: list[int]) -> NativeExpressionGraph:
        """Select native expression IDs and retain their exact source objects."""
        dag, atoms, trees = self.dag.project(roots)
        return NativeExpressionGraph(
            dag, tuple(self.atoms[index] for index in atoms), tuple(self.trees[index] for index in trees)
        )

    def symbol_dependencies(self) -> tuple[frozenset[str], ...]:
        """Return syntactic symbol names per root in the original request order.

        Return the original values, including opaque symbol payloads, rather
        than conflating atom identity with name equality inside the native DAG.
        """
        return tuple(
            frozenset(typing.cast("str", self.atoms[index].value) for index in indices)
            for indices in self.dag.root_symbol_atoms()
        )

    def occurrence_counts(self, target: Tree) -> tuple[int, ...]:
        """Count occurrences of the exact target in each root, without truncation."""
        try:
            target_id = self.trees.index(target)
        except ValueError:
            return (0,) * len(self.dag.roots)

        native_counts = self.dag.occurrence_counts(target_id)
        if None not in native_counts:
            return tuple(typing.cast("list[int]", native_counts))

        # Rare overflow: retain Python's arbitrary precision without expanding
        # the DAG into an exponentially large tree or crossing FFI per node.
        exact: dict[Tree, int] = {}
        for tree in self.trees:
            exact[tree] = 1 if tree is target else sum(exact[child] for child in tree.args)
        return tuple(exact[self.trees[root]] for root in self.dag.roots)

    def _selected_symbols(self, symbols: frozenset[str]) -> list[int]:
        return [
            index for index, atom in enumerate(self.atoms) if atom.atom_type is ops.SymbolType and atom.value in symbols
        ]

    def operator_errors(
        self,
        symbols: frozenset[str],
        *,
        roots: list[int] | None = None,
        equalities: bool = False,
    ) -> tuple[OperatorFailure | None, ...]:
        """Check all roots with one native dependency and operator pass.

        Select symbol atoms using Python name equality, retaining custom atom
        identities without requiring the native compiler to interpret them.
        """
        errors = self.dag.operator_errors(
            self._selected_symbols(symbols), self.dag.roots if roots is None else roots, equalities=equalities
        )
        return tuple((error[0], self.trees[error[1]]) if error is not None else None for error in errors)

    def leaf_dependencies(self, symbols: frozenset[str]) -> dict[Tree, bool]:
        """Map every imported expression to its syntactic leaf dependency.

        Unlike symbol_dependencies, this matches affine analysis: only leaf
        symbol atoms count, and the original Python name equality applies.
        """
        return dict(zip(self.trees, self.dag.leaf_dependency_mask(self._selected_symbols(symbols)), strict=True))


type AffineRows = tuple[tuple[tuple[Tree, ...], ...], tuple[Tree, ...]]
type OperatorFailure = tuple[str, Tree]
type AffineFailure = tuple[str, Tree]


@dataclasses.dataclass(frozen=True, slots=True)
class NativeBlockClassification:
    """Native mathematical verdicts in the current source row order."""

    affine: AffineRows | None
    affine_failures: tuple[AffineFailure | None, ...]
    operator_errors: tuple[OperatorFailure | None, ...]

    def reordered(self, indices: tuple[int, ...]) -> NativeBlockClassification:
        affine = None
        if self.affine is not None:
            coefficients, rhs = self.affine
            affine = tuple(coefficients[index] for index in indices), tuple(rhs[index] for index in indices)
        return NativeBlockClassification(
            affine,
            tuple(self.affine_failures[index] for index in indices),
            tuple(self.operator_errors[index] for index in indices) if self.operator_errors else (),
        )


@dataclasses.dataclass(frozen=True, slots=True)
class NativeEquationForest:
    """One imported equation forest for block classification or scalar isolation.

    Source rows precede the canonical arithmetic atoms and constants in the
    native graph's root table. The pass classifies tensor operations and
    constructs affine expressions without Python callbacks, returning source
    references and only the reachable generated nodes.
    """

    graph: NativeExpressionGraph
    zero: Tree
    supported_payloads: bool

    @classmethod
    def from_equations(cls, equations: Iterable[Tree]) -> typing.Self:
        zero, one = int_tree(0), int_tree(1)
        graph = NativeExpressionGraph.from_trees(
            (*equations, zero, one, *(Tree(op) for op in (ops.ADD, ops.MUL, ops.NEG, ops.INV)))
        )
        return cls._from_graph(graph, zero)

    @classmethod
    def _from_graph(cls, graph: NativeExpressionGraph, zero: Tree) -> typing.Self:
        # Custom numeric and symbol payloads may have Python-specific equality
        # or string conversion. Let the original extractor interpret them.
        supported_payloads = not any(
            (atom.atom_type is ops.IntType and type(atom.value) is not int)
            or (atom.atom_type is ops.FloatType and type(atom.value) is not float)
            or (atom.atom_type is ops.SymbolType and type(atom.value) is not str)
            for atom in graph.atoms
        )
        return cls(graph, zero, supported_payloads)

    def project_rows(self, indices: tuple[int, ...]) -> NativeEquationForest:
        """Compact selected source rows, retaining the arithmetic sentinels."""
        roots = self.graph.dag.roots
        source, arithmetic = roots[:-6], roots[-6:]
        return self._from_graph(self.graph.project([*(source[index] for index in indices), *arithmetic]), self.zero)

    def extend_equations(self, equations: tuple[Tree, ...]) -> NativeEquationForest:
        """Extend a compact prefix with new source rows in the requested order."""
        arithmetic = tuple(self.graph.trees[index] for index in self.graph.dag.roots[-6:])
        return self._from_graph(self.graph.extend_roots((*equations, *arithmetic)), self.zero)

    def operator_errors(self, unknowns: tuple[str, ...]) -> tuple[OperatorFailure | None, ...]:
        """Check tensor operators even when affine construction needs Python replay."""
        return self.graph.operator_errors(frozenset(unknowns), roots=self.graph.dag.roots[:-6], equalities=True)

    def _columns(self, columns: dict[str, int]) -> list[int | None]:
        return [
            columns.get(typing.cast("str", atom.value)) if atom.atom_type is ops.SymbolType else None
            for atom in self.graph.atoms
        ]

    def isolate_inverse(self, target: Tree, *, swap_sides: bool) -> tuple[Tree, str] | None:
        """Return the isolated RHS or the unsupported intermediate expression."""
        try:
            target_id = self.graph.trees.index(target)
        except ValueError:
            return None
        result = self.graph.dag.isolate_inverse(target_id, swap_sides=swap_sides)
        if result is None:
            return None
        generated, expression, verdict = result
        return _decode_nodes(self.graph, generated)[expression], verdict

    def isolate_affine(self, symbol: str) -> Tree | AffineFailure | None:
        """Isolate a single target or return a source-specific rejection or fallback."""
        if not self.supported_payloads:
            return None
        result = self.graph.dag.isolate_affine(self._columns({symbol: 0}))
        if result is None:
            return None
        isolated, failure = result
        if isolated is not None:
            generated, rhs = isolated
            return _decode_nodes(self.graph, generated)[rhs]
        if failure is not None:
            return failure[0], self.graph.trees[failure[1]]
        message = "Native affine isolation returned neither an expression nor a rejection."
        raise RuntimeError(message)

    def classify(self, unknowns: tuple[str, ...]) -> NativeBlockClassification | None:
        """Classify rows in import order, or request Python fallback."""
        if not self.supported_payloads:
            return None
        columns = {name: index for index, name in enumerate(unknowns)}
        if len(columns) != len(unknowns):
            return None
        result = self.graph.dag.classify_rows(self._columns(columns))
        if result is None:
            return None
        affine, failures, errors = result
        return NativeBlockClassification(
            _decode_affine_rows(self.graph, affine, len(unknowns), self.zero) if affine is not None else None,
            tuple((failure[0], self.graph.trees[failure[1]]) if failure is not None else None for failure in failures),
            tuple((error[0], self.graph.trees[error[1]]) if error is not None else None for error in errors),
        )


def _decode_nodes(graph: NativeExpressionGraph, generated: list[tuple[int, list[int]]]) -> list[Tree]:
    trees = list(graph.trees)
    for head, children in generated:
        trees.append(Tree(graph.atoms[head], tuple(trees[child] for child in children)))
    return trees


def _decode_affine_rows(
    graph: NativeExpressionGraph,
    result: tuple[list[tuple[int, list[int]]], list[tuple[list[tuple[int, int]], int]]],
    column_count: int,
    zero: Tree,
) -> AffineRows:
    generated, rows = result
    trees = _decode_nodes(graph, generated)
    coefficients = []
    rhs = []
    for entries, constant in rows:
        row = [zero] * column_count
        for column, index in entries:
            row[column] = trees[index]
        coefficients.append(tuple(row))
        rhs.append(trees[constant])
    return tuple(coefficients), tuple(rhs)
