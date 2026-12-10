"""Backend-independent symbolic directional derivatives of scalar expressions."""

__all__ = ["jvp_tree"]

import typing

from bilt.symbolic._algebra._expr_ops import add, divide, is_zero, multiply, multiply_many, negate, zero
from bilt.symbolic._atoms import ADD, INV, MUL, NEG, POW, FloatType, IntType, QuantityType, SymbolType
from bilt.symbolic._errors import BiltSymbolicError
from bilt.symbolic._tree import Tree, int_tree

if typing.TYPE_CHECKING:
    from collections.abc import Mapping


def _power(base: Tree, exponent: int) -> Tree:
    if exponent == 0:
        return int_tree(1)
    if exponent == 1:
        return base
    return Tree(POW, (base, int_tree(exponent)))


def _leaf_tangent(node: Tree, tangents: Mapping[str, Tree]) -> Tree:
    if node.head.atom_type is SymbolType:
        return tangents.get(typing.cast("str", node.head.value), zero())
    if node.head.atom_type in (IntType, FloatType, QuantityType):
        return zero()
    message = f"Unsupported differentiable leaf: {node.head!r}."
    raise BiltSymbolicError(message)


def jvp_tree(tree: Tree, tangents: Mapping[str, Tree]) -> Tree:  # noqa: C901
    """Build a formal directional derivative in the existing symbolic IR.

    The caller supplies scalar tangent expressions for symbols; absent symbols
    have zero tangent. Supplied tangents are inserted simultaneously, not
    differentiated again. Their dimensions and the scalar domain are the
    caller's responsibility. Differentiate an equality's residual, not the
    Boolean relation itself.

    Preserve literal coefficients and integer powers without floating-point
    folding. Use existing trivial algebraic simplifications, not a general
    canonical polynomial normal form. The derivative is valid where the
    original expression is differentiable and defined; this routine does not
    establish that domain. Non-integer powers, conditionals and tensor
    operations are deliberately unsupported in this scalar slice.
    """
    cache: dict[Tree, Tree] = {}

    def tangent(node: Tree) -> Tree:  # noqa: C901, PLR0912
        if node in cache:
            return cache[node]
        if node.is_leaf:
            result = _leaf_tangent(node, tangents)
        elif node.head is ADD:
            result = zero()
            for child in node.args:
                result = add(result, tangent(child))
        elif node.head is NEG:
            result = negate(tangent(node.args[0]))
        elif node.head is MUL:
            result = zero()
            for index, child in enumerate(node.args):
                derivative = tangent(child)
                if not is_zero(derivative):
                    factors = (derivative if i == index else factor for i, factor in enumerate(node.args))
                    result = add(result, multiply_many(factors))
        elif node.head is INV:
            child = node.args[0]
            derivative = tangent(child)
            result = divide(negate(derivative), _power(child, 2))
        elif node.head is POW:
            base, exponent = node.args
            if not exponent.is_leaf or exponent.head.atom_type is not IntType:
                message = "Symbolic differentiation currently requires integer literal exponents."
                raise BiltSymbolicError(message)
            power = typing.cast("int", exponent.head.value)
            derivative = tangent(base)
            if power == 0 or is_zero(derivative):
                result = zero()
            else:
                result = multiply_many((exponent, _power(base, power - 1), derivative))
        else:
            message = f"Unsupported differentiable operation: {node.head}."
            raise BiltSymbolicError(message)
        cache[node] = result
        return result

    return tangent(tree)
