"""Python traversal supports isolation shortcuts and the reference compiler."""

from bilt.symbolic._atoms import ADD, MUL, NEG
from bilt.symbolic._tree import Tree, symbol_tree
from bilt.symbolic._walk import contains, count_occurrences, subtrees


def test_leaf_membership_uses_interned_identity() -> None:
    x = symbol_tree("x")
    assert contains(x, x)
    assert contains(x, symbol_tree("x"))
    assert not contains(x, symbol_tree("y"))


def test_membership_and_subtrees_agree_on_nested_expressions() -> None:
    x, y, z = (symbol_tree(name) for name in ("x", "y", "z"))
    product = Tree(MUL, (y, z))
    root = Tree(ADD, (x, product))

    expected = {root, x, product, y, z}
    assert subtrees(root) == expected
    assert all(contains(root, node) for node in expected)
    assert not contains(root, symbol_tree("missing"))
    assert not contains(root, Tree(MUL, (z, y)))


def test_shared_subtree_is_unique_but_both_occurrences_count() -> None:
    x = symbol_tree("x")
    shared = Tree(NEG, (x,))
    root = Tree(ADD, (shared, Tree(NEG, (symbol_tree("x"),))))

    assert root.args[0] is root.args[1]
    assert subtrees(root) == {root, shared, x}
    assert contains(root, Tree(NEG, (x,)))
    assert contains(root, x)
    assert count_occurrences(root, shared) == len(root.args)
    assert count_occurrences(root, x) == len(root.args)
