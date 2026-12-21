import datetime as dt
import gc
import struct
import weakref
from unittest.mock import patch

import pytest

from bilt._native import NativeDag
from bilt.core._symbolic_boundary import symbol_names
from bilt.symbolic import _atoms as ops
from bilt.symbolic import _native_ir
from bilt.symbolic import _tree as trees
from bilt.symbolic._axes import axis
from bilt.symbolic._differential import AT, DEFERRED_GRAD
from bilt.symbolic._native_ir import NativeExpressionGraph
from bilt.symbolic._walk import contains, count_occurrences, subtrees
from bilt.units.dimensions import LENGTH


def test_shared_dag_and_multiple_roots_preserve_source_identity() -> None:
    x, y = trees.symbol_tree("native_x"), trees.symbol_tree("native_y")
    product = trees.Tree(ops.MUL, (x, y))
    root = trees.Tree(ops.ADD, (product, product, x))
    graph = NativeExpressionGraph.from_trees((root, product, root))

    expected_nodes = 4
    expected_atoms = 4
    assert graph.dag.node_count == expected_nodes
    assert graph.dag.atom_count == expected_atoms
    assert tuple(graph.trees[index] for index in graph.dag.roots) == (root, product, root)

    for index, tree in enumerate(graph.trees):
        head, children = graph.dag.node(index)
        assert graph.atoms[head] is tree.head
        assert tuple(graph.trees[child] for child in children) == tree.args
        assert all(child < index for child in children)

    _, children = graph.dag.node(graph.dag.roots[0])
    assert children[0] == children[1]
    assert graph.trees[children[0]] is product


def test_distinct_atom_types_with_the_same_name_remain_distinct() -> None:
    builtin = trees.symbol_tree("native_x")
    custom1 = trees.Tree(ops.AtomType("Symbol")("native_x"))
    custom2 = trees.Tree(ops.AtomType("Symbol")("native_x"))
    graph = NativeExpressionGraph.from_trees((builtin, custom1, custom2))

    expected_atoms = 3
    assert graph.dag.atom_count == expected_atoms
    assert graph.dag.roots == [0, 1, 2]
    assert graph.dag.atom(0) == ("symbol", "native_x")
    assert graph.dag.atom(1) == graph.dag.atom(2) == ("opaque", "")
    assert graph.atoms[1] is custom1.head
    assert graph.atoms[2] is custom2.head
    assert graph.atoms[1] is not graph.atoms[2]


def test_equal_payload_does_not_merge_atom_identities_after_cache_reset(monkeypatch: pytest.MonkeyPatch) -> None:
    first = trees.symbol_tree("native_retained")
    monkeypatch.setattr(ops, "_atom_cache", weakref.WeakValueDictionary())
    second = trees.symbol_tree("native_retained")
    graph = NativeExpressionGraph.from_trees((first, second))

    assert first is not second
    expected_atoms = 2
    assert graph.dag.atom_count == expected_atoms
    assert graph.dag.atom(0) == graph.dag.atom(1)
    assert graph.dag.roots == [0, 1]


def test_operator_spelling_does_not_replace_operator_identity(monkeypatch: pytest.MonkeyPatch) -> None:
    original = trees.Tree(ops.ADD)
    monkeypatch.setattr(ops, "_atom_cache", weakref.WeakValueDictionary())
    imitator = trees.Tree(ops.Atom(ops.OpType, "add"))
    graph = NativeExpressionGraph.from_trees((original, imitator))

    assert original.head is not imitator.head
    assert graph.dag.atom(0) == ("operator", "add")
    assert graph.dag.atom(1) == ("opaque", "")


def test_equal_node_rows_do_not_merge_source_tree_identities(monkeypatch: pytest.MonkeyPatch) -> None:
    first = trees.symbol_tree("native_retained_tree")
    monkeypatch.setattr(trees, "_tree_cache", weakref.WeakValueDictionary())
    second = trees.Tree(first.head)
    graph = NativeExpressionGraph.from_trees((first, second))

    assert first is not second
    assert graph.dag.atom_count == 1
    assert graph.dag.node(0) == graph.dag.node(1)
    assert graph.dag.roots == [0, 1]


def test_payloads_are_lossless_or_explicitly_opaque(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(ops, "_atom_cache", weakref.WeakValueDictionary())
    large = -(2**20_000)
    bits = "7ff800000000002a"
    nan = struct.unpack(">d", bytes.fromhex(bits))[0]
    reference = dt.date(2026, 12, 20)
    source = (
        trees.int_tree(large),
        trees.float_tree(-0.0),
        trees.float_tree(nan),
        trees.axis_tree(1),
        trees.named_axis_tree(axis("native_time")),
        trees.coordinate_tree(reference),
        trees.quantity_tree(2.5, LENGTH, absolute=False),
        trees.symbol_tree("\ud800"),
        trees.Tree(AT),
        trees.Tree(DEFERRED_GRAD),
        trees.Tree(ops.Atom(ops.OpType, "custom")),
        trees.Tree(ops.AtomType("Custom")(("arbitrary", 3))),
    )
    graph = NativeExpressionGraph.from_trees(source)
    assert tuple(graph.dag.atom(index) for index in range(graph.dag.atom_count)) == (
        ("integer", hex(large)),
        ("float", "8000000000000000"),
        ("float", bits),
        ("axis_index", "0x1"),
        ("named_axis", ""),
        ("coordinate", ""),
        ("quantity", ""),
        ("opaque_symbol", ""),
        ("operator", "at"),
        ("operator", "deferred_grad"),
        ("opaque", ""),
        ("opaque", ""),
    )
    assert all(graph.atoms[index] is tree.head for index, tree in enumerate(source))


def test_import_is_iterative_for_deep_trees() -> None:
    tree = trees.symbol_tree("native_deep")
    depth = 2000
    for _ in range(depth):
        tree = trees.Tree(ops.NEG, (tree,))

    graph = NativeExpressionGraph.from_trees((tree,))
    assert graph.dag.node_count == depth + 1
    assert graph.dag.roots == [depth]
    # Retain source nodes while releasing the snapshot so destruction is
    # independent of expression depth.
    source = list(graph.trees)
    del graph, tree
    while source:
        source.pop()


def test_snapshot_lifetime_does_not_install_a_global_cache() -> None:
    atom = ops.AtomType("NativeLifetime")("value")
    tree = trees.Tree(atom)
    atom_ref, tree_ref = weakref.ref(atom), weakref.ref(tree)
    graph = NativeExpressionGraph.from_trees((tree,))

    del atom, tree
    assert atom_ref() is graph.atoms[0]
    assert tree_ref() is graph.trees[0]
    del graph
    gc.collect()
    assert atom_ref() is None
    assert tree_ref() is None


def test_empty_forest() -> None:
    graph = NativeExpressionGraph.from_trees(())
    assert graph.dag.atom_count == graph.dag.node_count == 0
    assert graph.dag.roots == []


@pytest.mark.parametrize(
    ("atoms", "nodes", "roots", "message"),
    (
        ([("operator", "bad")], [], [], "Unknown native operator"),
        ([("integer", "0x01")], [], [], "Invalid native atom"),
        ([], [(0, [])], [0], "absent atom"),
        ([("opaque", "")], [(0, [0])], [0], "must precede"),
        ([("opaque", "")], [(0, [1]), (0, [])], [0], "must precede"),
        ([], [], [0], "Absent root"),
    ),
)
def test_native_boundary_rejects_invalid_tables(
    atoms: list[tuple[str, str]], nodes: list[tuple[int, list[int]]], roots: list[int], message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        NativeDag(atoms, nodes, roots)


def test_native_inspection_bounds_and_immutability() -> None:
    dag = NativeDag([("symbol", "x")], [(0, [])], [0])
    with pytest.raises(IndexError, match="Atom index"):
        dag.atom(1)
    with pytest.raises(IndexError, match="Expression index"):
        dag.node(1)
    with pytest.raises(AttributeError):
        setattr(dag, "node_count", 2)  # noqa: B010 - intentional runtime immutability check
    roots = dag.roots
    roots.clear()
    assert dag.roots == [0]


def test_native_queries_match_python_on_shared_forest() -> None:
    # Include an isolated root, repeated children and roots, a non-leaf
    # symbol (the Python symbol query recognises heads, not only leaves),
    # and a custom atom that happens to have the name Symbol.
    x = trees.symbol_tree("native_query_x")
    y = trees.symbol_tree("native_query_y")
    custom = trees.Tree(ops.AtomType("Symbol")("native_query_custom"))
    opaque = trees.symbol_tree("\ud800")
    nodes = [x, y, custom, opaque, trees.Tree(x.head, (y,))]
    for index in range(10):
        nodes.append(trees.Tree(ops.ADD, (nodes[index], nodes[-1], nodes[index])))
    roots = (nodes[-1], custom, nodes[7], nodes[-1], opaque)
    graph = NativeExpressionGraph.from_trees(roots)

    assert graph.symbol_dependencies() == tuple(frozenset(symbol_names(root)) for root in roots)
    for root_id, root in zip(graph.dag.roots, roots, strict=True):
        assert {graph.trees[index] for index in graph.dag.subtrees(root_id)} == subtrees(root)
        for target_id, target in enumerate(graph.trees):
            assert graph.dag.contains(root_id, target_id) == contains(root, target)
    for target in (*graph.trees, trees.symbol_tree("native_query_absent")):
        assert graph.occurrence_counts(target) == tuple(count_occurrences(root, target) for root in roots)


def test_native_queries_preserve_distinct_equal_payload_identities(monkeypatch: pytest.MonkeyPatch) -> None:
    first = trees.symbol_tree("native_query_equal")
    monkeypatch.setattr(ops, "_atom_cache", weakref.WeakValueDictionary())
    second = trees.symbol_tree("native_query_equal")
    root = trees.Tree(ops.ADD, (first, first, second))
    graph = NativeExpressionGraph.from_trees((root, first, second))
    first_id = graph.trees.index(first)
    second_id = graph.trees.index(second)

    assert graph.occurrence_counts(first) == (2, 1, 0)
    assert graph.occurrence_counts(second) == (1, 0, 1)
    assert not graph.dag.contains(first_id, second_id)
    expected_atoms = 2
    assert len(graph.dag.root_symbol_atoms()[0]) == expected_atoms
    assert graph.symbol_dependencies() == tuple(frozenset(symbol_names(node)) for node in (root, first, second))


def test_native_dependency_preserves_nonstandard_symbol_payload() -> None:
    class Label(str):
        __slots__ = ()

    root = trees.Tree(ops.Atom(ops.SymbolType, Label("native_label")))
    graph = NativeExpressionGraph.from_trees((root,))
    assert graph.dag.atom(0) == ("opaque_symbol", "")
    assert graph.dag.root_symbol_atoms() == [[0]]
    assert graph.symbol_dependencies() == (frozenset(symbol_names(root)),)
    assert next(iter(graph.symbol_dependencies()[0])) is root.head.value


def test_occurrence_count_overflow_is_exact_without_expanding_dag() -> None:
    target = trees.symbol_tree("native_overflow")
    root = target
    depth = 100
    for _ in range(depth):
        root = trees.Tree(ops.ADD, (root, root))
    other = trees.symbol_tree("native_overflow_other")
    graph = NativeExpressionGraph.from_trees((root, other, target))
    assert graph.dag.occurrence_counts(graph.trees.index(target)) == [None, 0, 1]
    assert graph.occurrence_counts(target) == (2**depth, 0, 1)
    assert graph.occurrence_counts(other) == (0, 1, 0)


def test_native_empty_queries_and_invalid_ids() -> None:
    graph = NativeExpressionGraph.from_trees(())
    assert graph.symbol_dependencies() == ()
    assert graph.occurrence_counts(trees.symbol_tree("native_empty")) == ()
    dag = NativeDag([("symbol", "x")], [(0, [])], [0])
    with pytest.raises(IndexError, match="Expression index"):
        dag.subtrees(1)
    with pytest.raises(IndexError, match="Expression index"):
        dag.contains(0, 1)
    with pytest.raises(IndexError, match="Expression index"):
        dag.contains(1, 0)
    with pytest.raises(IndexError, match="Expression index"):
        dag.occurrence_counts(1)


def test_native_leaf_dependency_table_matches_affine_semantics(monkeypatch: pytest.MonkeyPatch) -> None:
    first = trees.symbol_tree("native_leaf_x")
    monkeypatch.setattr(ops, "_atom_cache", weakref.WeakValueDictionary())
    second = trees.symbol_tree("native_leaf_x")
    unrelated = trees.symbol_tree("native_leaf_y")
    opaque = trees.symbol_tree("\ud800")
    custom = trees.Tree(ops.AtomType("Symbol")("native_leaf_x"))
    non_leaf = trees.Tree(first.head, (unrelated,))
    combined = trees.Tree(ops.ADD, (first, second, opaque, custom, non_leaf))
    graph = NativeExpressionGraph.from_trees((combined, non_leaf, unrelated))
    dependencies = graph.leaf_dependencies(frozenset({"native_leaf_x", "\ud800"}))
    assert dependencies == {
        first: True,
        second: True,
        unrelated: False,
        opaque: True,
        custom: False,
        non_leaf: False,
        combined: True,
    }
    assert graph.leaf_dependencies(frozenset()) == dict.fromkeys(graph.trees, False)
    with pytest.raises(IndexError, match="Atom index"):
        graph.dag.leaf_dependency_mask([graph.dag.atom_count])
    with pytest.raises(KeyError):
        dependencies[trees.symbol_tree("not_in_the_forest")]


def test_project_and_extend_native_forest_preserves_original_identities(monkeypatch: pytest.MonkeyPatch) -> None:
    first = trees.symbol_tree("projection_x")
    monkeypatch.setattr(ops, "_atom_cache", weakref.WeakValueDictionary())
    second = trees.symbol_tree("projection_x")
    unused = trees.Tree(ops.AtomType("Unrelated")("payload"))
    common = trees.Tree(ops.ADD, (first, first, second))
    original = NativeExpressionGraph.from_trees((unused, common, first))
    projected = original.project([original.dag.roots[2], original.dag.roots[1], original.dag.roots[1]])
    assert tuple(projected.trees[root] for root in projected.dag.roots) == (first, common, common)
    assert unused not in projected.trees
    assert projected.occurrence_counts(first) == (1, 2, 2)
    assert projected.occurrence_counts(second) == (0, 1, 1)

    new_leaf = trees.symbol_tree("projection_y")
    new_root = trees.Tree(ops.ADD, (common, new_leaf))
    with patch.object(_native_ir, "_atom_specification", wraps=_native_ir._atom_specification) as encode:  # noqa: SLF001 - observe transferred atoms
        extended = projected.extend_roots((new_root, common, new_root))
    encode.assert_called_once_with(new_leaf.head)
    assert extended.atoms[: len(projected.atoms)] == projected.atoms
    assert extended.trees[: len(projected.trees)] == projected.trees
    assert tuple(extended.trees[root] for root in extended.dag.roots) == (new_root, common, new_root)
    assert extended.occurrence_counts(first) == (2, 2, 2)
    assert extended.occurrence_counts(second) == (1, 1, 1)
    assert projected.occurrence_counts(first) == (1, 2, 2)
    assert original.occurrence_counts(first) == (0, 2, 1)


def test_native_projection_and_extension_validate_indices() -> None:
    original = NativeDag([("symbol", "x")], [(0, [])], [0])
    with pytest.raises(IndexError, match="Expression index"):
        original.project([1])
    with pytest.raises(ValueError, match="must precede"):
        original.extend([], [(0, [1])], [1])
    with pytest.raises(ValueError, match="Absent root"):
        original.extend([], [], [1])
    empty, atoms, nodes = original.project([])
    assert empty.roots == atoms == nodes == []
    assert original.roots == [0]
