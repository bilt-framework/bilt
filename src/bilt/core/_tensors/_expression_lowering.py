__all__ = [
    "LoweredExpression",
    "lower_expression",
    "reduce_axis",
]

import dataclasses
import typing

from bilt.core._canonical_ordering import canonicalized
from bilt.core._evaluation_context import current_evaluation
from bilt.core._tensors._errors import BiltSymbolicLoweringError, BiltTensorDomainError
from bilt.symbolic._atoms import (
    ADD,
    CONDITIONAL,
    GROUP_SUM,
    INV,
    ISEL,
    MASK_AND,
    MASK_NOT,
    MASK_OR,
    MUL,
    NEG,
    POW,
    ROLL,
    SEL,
    WHERE,
    Atom,
    AxisType,
    CoordinateType,
    FloatType,
    IndexOpType,
    IntType,
    NamedAxisType,
    QuantityType,
    ReductionOpType,
    RelationOpType,
    SymbolType,
)
from bilt.symbolic._axes import CoordinateSelection
from bilt.symbolic._coordinate_operators import CoordinateOperator
from bilt.symbolic._domains import Domain
from bilt.symbolic._operator_semantics import describe_operator, without_axis
from bilt.symbolic._tree import Tree, axis_tree, int_tree, where_tree

if typing.TYPE_CHECKING:
    from collections.abc import Mapping

    from bilt.symbolic._axes import Axis
    from bilt.symbolic._expressions import Expr


@dataclasses.dataclass(frozen=True, slots=True)
class LoweredExpression:
    """A tensor expression with named axes lowered to positional axes."""

    tree: Tree
    domain: Domain

    def __post_init__(self) -> None:
        if _contains_atom_type(self.tree, NamedAxisType):
            message = "Lowered expressions cannot contain symbolic axes."
            raise BiltSymbolicLoweringError(message)


def lower_expression(
    expression: Expr,
    *,
    symbol_domains: Mapping[str, Domain],
    canonical_order: Domain,
) -> LoweredExpression:
    """Lower a symbolic expression into positional tensor operations."""
    if _contains_atom_type(expression.rep, AxisType):
        message = "Symbolic expressions cannot contain positional axes."
        raise BiltSymbolicLoweringError(message)

    return _lower_tree(
        expression.rep,
        symbol_domains=symbol_domains,
        canonical_order=canonical_order,
    )


def reduce_axis(
    value_domain: Domain,
    named_axis: Axis,
    *,
    canonical_order: Domain,
) -> tuple[Domain, int]:
    """Return the output domain and positional axis for a named reduction."""
    if named_axis not in value_domain.axes:
        message = f"Cannot reduce axis {named_axis!s}; it is not present in domain {value_domain!s}."
        raise BiltTensorDomainError(message)

    return _remove_axis(
        value_domain,
        named_axis,
        canonical_order=canonical_order,
    )


def _remove_axis(
    value_domain: Domain,
    named_axis: Axis,
    *,
    canonical_order: Domain,
) -> tuple[Domain, int]:
    try:
        axis = canonical_order.axes.index(named_axis)
    except ValueError:
        message = f"Axis {named_axis!s} is not present in canonical order {canonical_order!s}."
        raise BiltTensorDomainError(message) from None

    output_domain = without_axis(value_domain, named_axis)

    return output_domain, axis


def _lower_tree(
    tree: Tree,
    *,
    symbol_domains: Mapping[str, Domain],
    canonical_order: Domain,
) -> LoweredExpression:
    if tree.is_leaf:
        return _lower_leaf(tree, symbol_domains)

    if tree.head in (CONDITIONAL, WHERE, MASK_AND, MASK_OR, MASK_NOT) or tree.head.atom_type is RelationOpType:
        return _lower_predicate_or_conditional(tree, symbol_domains=symbol_domains, canonical_order=canonical_order)

    if tree.head.atom_type is ReductionOpType:
        return _lower_reduction(
            tree,
            symbol_domains=symbol_domains,
            canonical_order=canonical_order,
        )

    if tree.head.atom_type is IndexOpType:
        return _lower_index(
            tree,
            symbol_domains=symbol_domains,
            canonical_order=canonical_order,
        )

    if tree.head in (NEG, INV):
        child = _lower_tree(
            tree.args[0],
            symbol_domains=symbol_domains,
            canonical_order=canonical_order,
        )

        return LoweredExpression(
            tree=Tree(tree.head, (child.tree,)),
            domain=describe_operator(tree, (child.domain,)).output_domain,
        )

    if tree.head in (ADD, MUL, POW):
        children = tuple(
            _lower_tree(
                child,
                symbol_domains=symbol_domains,
                canonical_order=canonical_order,
            )
            for child in tree.args
        )

        output_domain = canonicalized(
            describe_operator(tree, tuple(child.domain for child in children)).output_domain,
            canonical_order,
        ).domain

        return LoweredExpression(
            tree=Tree(
                tree.head,
                tuple(child.tree for child in children),
            ),
            domain=output_domain,
        )

    message = f"Cannot lower symbolic operation {tree.head!r}."
    raise NotImplementedError(message)


_RELATION_ARITY = 2


def _lower_predicate_or_conditional(
    tree: Tree,
    *,
    symbol_domains: Mapping[str, Domain],
    canonical_order: Domain,
) -> LoweredExpression:
    if tree.head is CONDITIONAL:
        return _lower_conditional(tree, symbol_domains=symbol_domains, canonical_order=canonical_order)
    if tree.head in (WHERE, MASK_AND, MASK_OR, MASK_NOT):
        return _lower_mask_operation(tree, symbol_domains=symbol_domains, canonical_order=canonical_order)
    return _lower_relation(tree, symbol_domains=symbol_domains, canonical_order=canonical_order)


def _lower_relation(
    tree: Tree,
    *,
    symbol_domains: Mapping[str, Domain],
    canonical_order: Domain,
) -> LoweredExpression:
    operands = tuple(
        _lower_tree(child, symbol_domains=symbol_domains, canonical_order=canonical_order) for child in tree.args
    )
    if len(operands) != _RELATION_ARITY:
        message = "Symbolic comparisons require two operands."
        raise BiltTensorDomainError(message)
    output_domain = canonicalized(
        describe_operator(tree, tuple(operand.domain for operand in operands)).output_domain,
        canonical_order,
    ).domain
    return LoweredExpression(Tree(tree.head, tuple(operand.tree for operand in operands)), output_domain)


def _lower_mask_operation(
    tree: Tree,
    *,
    symbol_domains: Mapping[str, Domain],
    canonical_order: Domain,
) -> LoweredExpression:
    operands = tuple(
        _lower_tree(child, symbol_domains=symbol_domains, canonical_order=canonical_order) for child in tree.args
    )
    output_domain = canonicalized(
        describe_operator(tree, tuple(operand.domain for operand in operands)).output_domain,
        canonical_order,
    ).domain
    return LoweredExpression(Tree(tree.head, tuple(operand.tree for operand in operands)), output_domain)


def _lower_conditional(
    tree: Tree,
    *,
    symbol_domains: Mapping[str, Domain],
    canonical_order: Domain,
) -> LoweredExpression:
    predicate, when_true, when_false = (
        _lower_tree(child, symbol_domains=symbol_domains, canonical_order=canonical_order) for child in tree.args
    )
    if not tree.args[0].is_mask:
        message = "Conditional predicates must be symbolic Boolean masks."
        raise BiltTensorDomainError(message)
    output_domain = canonicalized(
        describe_operator(tree, (predicate.domain, when_true.domain, when_false.domain)).output_domain,
        canonical_order,
    ).domain
    if not predicate.domain.is_scalar or when_true.domain != when_false.domain:
        # Tensor masks select elementwise. A scalar mask with differently shaped
        # branches needs named-domain broadcasting rather than branching.
        return LoweredExpression(where_tree(predicate.tree, when_true.tree, when_false.tree), output_domain)
    return LoweredExpression(
        Tree(CONDITIONAL, (predicate.tree, when_true.tree, when_false.tree)),
        output_domain,
    )


def _lower_leaf(
    tree: Tree,
    symbol_domains: Mapping[str, Domain],
) -> LoweredExpression:
    if tree.head.atom_type is SymbolType:
        name = typing.cast("str", tree.head.value)

        try:
            value_domain = symbol_domains[name]
        except KeyError:
            message = f"No domain is known for symbol {name!r}."
            raise BiltTensorDomainError(message) from None

        return LoweredExpression(
            tree=tree,
            domain=value_domain,
        )

    if tree.head.atom_type in (IntType, FloatType, QuantityType, CoordinateType):
        return LoweredExpression(
            tree=tree,
            domain=Domain.scalar(),
        )

    message = f"Cannot lower symbolic leaf {tree.head!r}."
    raise NotImplementedError(message)


def _lower_reduction(
    tree: Tree,
    *,
    symbol_domains: Mapping[str, Domain],
    canonical_order: Domain,
) -> LoweredExpression:
    value_tree, named_axis_node, *metadata = tree.args

    if not named_axis_node.is_leaf or named_axis_node.head.atom_type is not NamedAxisType:
        message = f"{tree.head} reduction requires a symbolic axis."
        raise BiltTensorDomainError(message)

    named_axis = typing.cast("Axis", named_axis_node.head.value)

    value = _lower_tree(
        value_tree,
        symbol_domains=symbol_domains,
        canonical_order=canonical_order,
    )

    if tree.head is GROUP_SUM:
        mapping = typing.cast("CoordinateSelection", metadata[0].head.value)
        return _lower_grouped_sum(tree, value, named_axis, mapping, canonical_order)

    output_domain, axis = reduce_axis(
        value.domain,
        named_axis,
        canonical_order=canonical_order,
    )
    return LoweredExpression(
        tree=Tree(
            tree.head,
            (
                value.tree,
                axis_tree(axis),
            ),
        ),
        domain=output_domain,
    )


def _lower_index(
    tree: Tree,
    *,
    symbol_domains: Mapping[str, Domain],
    canonical_order: Domain,
) -> LoweredExpression:
    value_tree, named_axis_node, selector_tree = tree.args

    if not named_axis_node.is_leaf or named_axis_node.head.atom_type is not NamedAxisType:
        message = f"{tree.head} requires a symbolic axis."
        raise BiltTensorDomainError(message)

    named_axis = typing.cast("Axis", named_axis_node.head.value)

    value = _lower_tree(
        value_tree,
        symbol_domains=symbol_domains,
        canonical_order=canonical_order,
    )
    selector = _lower_tree(
        selector_tree,
        symbol_domains=symbol_domains,
        canonical_order=canonical_order,
    )

    if not selector.domain.is_scalar:
        message = f"{tree.head} currently requires a scalar selector."
        raise BiltTensorDomainError(message)

    if named_axis not in value.domain.axes:
        message = f"Cannot index axis {named_axis!s}; it is not present in domain {value.domain!s}."
        raise BiltTensorDomainError(message)

    output_domain, axis = _remove_axis(
        value.domain,
        named_axis,
        canonical_order=canonical_order,
    )

    operator = tree.head
    lowered_selector = selector.tree

    if operator is SEL:
        if not selector_tree.is_leaf or selector_tree.head.atom_type is not CoordinateType:
            message = "sel requires a literal coordinate selector."
            raise BiltSymbolicLoweringError(message)

        if isinstance(selector_tree.head.value, CoordinateSelection):
            return _lower_coordinate_map(tree, value, named_axis, selector_tree.head.value, canonical_order)
        position = current_evaluation().domains.position(
            named_axis,
            selector_tree.head.value,
        )
        operator = ISEL
        lowered_selector = int_tree(position)

    return LoweredExpression(
        tree=Tree(
            operator,
            (
                value.tree,
                axis_tree(axis),
                lowered_selector,
            ),
        ),
        domain=output_domain,
    )


def _lower_coordinate_map(
    tree: Tree,
    value: LoweredExpression,
    source: Axis,
    mapping: CoordinateSelection,
    canonical_order: Domain,
) -> LoweredExpression:
    registry = current_evaluation().domains
    if mapping.axis not in canonical_order.axes:
        message = "Coordinate map requires a bound result axis with one reference per coordinate."
        raise BiltTensorDomainError(message)
    if mapping.offset is None and len(mapping.references) != registry.size(mapping.axis):
        message = "Coordinate map requires a bound result axis with one reference per coordinate."
        raise BiltTensorDomainError(message)
    output = describe_operator(tree, (value.domain, Domain.scalar(), Domain.scalar())).output_domain
    # A same-axis gather reads i + offset. Keep the shift symbolic so the
    # compiled function can be reused across unlabelled grid resolutions.
    if mapping.axis == source and mapping.offset is not None:
        return LoweredExpression(
            Tree(ROLL, (value.tree, axis_tree(canonical_order.axes.index(source)), int_tree(-mapping.offset))),
            value.domain,
        )
    operator = CoordinateOperator(source, mapping)
    resolved = registry.resolve_coordinate_operator(operator)
    source_position = canonical_order.axes.index(source)
    target_position = canonical_order.axes.index(mapping.axis)
    # A compact, positional selector is metadata, not a numerical matrix.
    selector = Tree(Atom(CoordinateType, (resolved.positions, target_position)))
    return LoweredExpression(
        Tree(ISEL, (value.tree, axis_tree(source_position), selector)),
        canonicalized(output, canonical_order).domain,
    )


def _lower_grouped_sum(
    tree: Tree,
    value: LoweredExpression,
    source: Axis,
    mapping: CoordinateSelection,
    canonical_order: Domain,
) -> LoweredExpression:
    registry = current_evaluation().domains
    output = describe_operator(tree, (value.domain, Domain.scalar(), Domain.scalar())).output_domain
    # The transpose of a periodic shift is its inverse.
    if mapping.axis == source and mapping.offset is not None:
        return LoweredExpression(
            Tree(ROLL, (value.tree, axis_tree(canonical_order.axes.index(source)), int_tree(mapping.offset))),
            value.domain,
        )
    operator = CoordinateOperator.from_grouping(source, mapping)
    resolved = registry.resolve_coordinate_operator(operator)
    target = canonical_order.axes.index(mapping.axis)
    metadata = Tree(Atom(CoordinateType, (resolved.positions, target, len(resolved.groups))))
    return LoweredExpression(
        Tree(GROUP_SUM, (value.tree, axis_tree(canonical_order.axes.index(source)), metadata)),
        canonicalized(output, canonical_order).domain,
    )


def _contains_atom_type(tree: Tree, atom_type: object) -> bool:
    stack = [tree]

    while stack:
        node = stack.pop()

        if node.head.atom_type is atom_type:
            return True

        stack.extend(node.args)

    return False
