"""Pure named-domain and coordinate-dependency semantics of symbolic operators.

These rules describe possible structural dependencies; they do not decide
linearity, evaluate coefficients, or construct a numerical or matching graph.
Relations can be queried lazily for specific output coordinates.
"""

__all__ = [
    "AxisSelector",
    "BiltOperatorSemanticsError",
    "CoordinateRelation",
    "ExpressionSemantics",
    "OperatorSemantics",
    "SymbolCoordinate",
    "describe_expression",
    "describe_operator",
    "without_axis",
]

import dataclasses
import itertools
import typing

from bilt.symbolic._atoms import (
    ADD,
    CONDITIONAL,
    GROUP_SUM,
    INV,
    ISEL,
    MASK_AND,
    MASK_NOT,
    MASK_OR,
    MAX,
    MEAN,
    MIN,
    MUL,
    NEG,
    POW,
    PROD,
    SEL,
    SUM,
    WHERE,
    CoordinateType,
    FloatType,
    IntType,
    NamedAxisType,
    QuantityType,
    SymbolType,
)
from bilt.symbolic._axes import CoordinateSelection
from bilt.symbolic._domains import Domain, union

if typing.TYPE_CHECKING:
    from collections.abc import Iterator, Mapping

    from bilt.core._domain_registry import DomainRegistry
    from bilt.symbolic._axes import Axis
    from bilt.symbolic._tree import Tree


_CONDITIONAL_ARITY = 3
_BINARY_ARITY = 2


class BiltOperatorSemanticsError(ValueError):
    """An operator's domain or coordinate mapping cannot be described."""


@dataclasses.dataclass(frozen=True, slots=True)
class AxisSelector:
    """A literal position or coordinate label for one named axis."""

    axis: Axis
    kind: typing.Literal["position", "label", "map"]
    value: object

    def position(self, bindings: DomainRegistry, result_position: int | None = None) -> int:
        """Resolve an axis selection without evaluating tensor values."""
        if self.kind == "map":
            mapping = typing.cast("CoordinateSelection", self.value)
            if result_position is None or len(mapping.references) != bindings.size(mapping.axis):
                message = "Coordinate map requires one reference per result coordinate."
                raise BiltOperatorSemanticsError(message)
            if mapping.labels is not None:
                result_position = bindings.alignment_positions(mapping.labels)[result_position]
            return bindings.position(self.axis, mapping.references[result_position])
        if self.kind == "label":
            return bindings.position(self.axis, self.value)
        if not isinstance(self.value, int) or isinstance(self.value, bool):
            message = "A positional selector must be a literal integer."
            raise BiltOperatorSemanticsError(message)
        length = bindings.size(self.axis)
        if not -length <= self.value < length:
            message = f"Index {self.value} is outside axis {self.axis!s} of size {length}."
            raise BiltOperatorSemanticsError(message)
        return self.value % length


@dataclasses.dataclass(frozen=True, slots=True)
class CoordinateRelation:
    """Map one output coordinate to possible coordinates of one operand.

    Unchanged axes retain their positions; a reduction ranges over an axis;
    selection fixes one axis position. A scalar operand has no axes and can
    therefore contribute to every coordinate of a broadcast result.
    """

    operand_domain: Domain
    output_domain: Domain
    reduced_axes: tuple[Axis, ...] = ()
    selector: AxisSelector | None = None
    grouping: AxisSelector | None = None

    def inputs(
        self,
        output_indices: tuple[int, ...],
        bindings: DomainRegistry,
    ) -> Iterator[tuple[int, ...]]:
        """Generate contributing input coordinates, without materialising edges."""
        if len(output_indices) != len(self.output_domain.axes):
            message = "Output coordinate rank does not match the expression domain."
            raise BiltOperatorSemanticsError(message)
        positions = dict(zip(self.output_domain.axes, output_indices, strict=True))
        for named_axis, position in positions.items():
            if not 0 <= position < bindings.size(named_axis):
                message = f"Output position {position} is outside axis {named_axis!s}."
                raise BiltOperatorSemanticsError(message)

        axes: list[tuple[int, ...] | range] = []
        for named_axis in self.operand_domain.axes:
            if self.grouping is not None and named_axis == self.grouping.axis:
                axes.append(self._group_inputs(positions, bindings))
            elif self.selector is not None and named_axis == self.selector.axis:
                mapping = self.selector.value
                result_position = positions[mapping.axis] if isinstance(mapping, CoordinateSelection) else None
                selected = self.selector.position(bindings, result_position)
                axes.append((selected,))
            elif named_axis in positions:
                axes.append((positions[named_axis],))
            elif named_axis in self.reduced_axes:
                axes.append(range(bindings.size(named_axis)))
            else:
                message = f"No coordinate relation for operand axis {named_axis!s}."
                raise BiltOperatorSemanticsError(message)
        yield from itertools.product(*axes)


    def _group_inputs(self, positions: dict[Axis, int], bindings: DomainRegistry) -> tuple[int, ...]:
        assert self.grouping is not None  # noqa: S101
        mapping = typing.cast("CoordinateSelection", self.grouping.value)
        references = bindings.reference_positions(mapping.axis, self.grouping.axis, mapping.references, mapping.labels)
        target = positions[mapping.axis]
        return tuple(index for index, destination in enumerate(references) if destination == target)


@dataclasses.dataclass(frozen=True, slots=True)
class OperatorSemantics:
    """One operator's output domain and relations for its syntactic operands.

    Metadata operands (named axes and literal selectors) have no
    coordinate dependency relation and are represented by None.
    """

    output_domain: Domain
    operand_relations: tuple[CoordinateRelation | None, ...]


@dataclasses.dataclass(frozen=True, slots=True)
class SymbolCoordinate:
    """A symbolic leaf and one of the coordinates that can affect the result."""

    name: str
    indices: tuple[int, ...]


@dataclasses.dataclass(frozen=True, slots=True)
class ExpressionSemantics:
    """An immutable expression tree decorated with operator semantics."""

    tree: Tree
    domain: Domain
    children: tuple[ExpressionSemantics, ...] = ()
    operand_relations: tuple[CoordinateRelation | None, ...] = ()

    def dependencies(
        self,
        output_indices: tuple[int, ...],
        bindings: DomainRegistry,
    ) -> Iterator[SymbolCoordinate]:
        """Lazily trace structural dependencies through nested operations."""
        if self.tree.is_leaf:
            if self.tree.head.atom_type is SymbolType:
                yield SymbolCoordinate(typing.cast("str", self.tree.head.value), output_indices)
            return
        for child, relation in zip(self.children, self.operand_relations, strict=True):
            if relation is None:
                continue
            for indices in relation.inputs(output_indices, bindings):
                yield from child.dependencies(indices, bindings)


def describe_expression(
    tree: Tree,
    symbol_domains: Mapping[str, Domain],
) -> ExpressionSemantics:
    """Describe an expression using only symbolic operators and supplied domains.

    Axis extents are not required until dependencies are enumerated. This
    permits an analyser to retain a compact relation over very large tensors.
    """
    if tree.is_leaf:
        if tree.head.atom_type is SymbolType:
            name = typing.cast("str", tree.head.value)
            try:
                layout = symbol_domains[name]
            except KeyError:
                message = f"No domain supplied for symbol {name!r}."
                raise BiltOperatorSemanticsError(message) from None
            return ExpressionSemantics(tree, layout)
        if tree.head.atom_type in (IntType, FloatType, QuantityType, CoordinateType, NamedAxisType):
            return ExpressionSemantics(tree, Domain.scalar())
        message = f"Unsupported symbolic leaf {tree.head!s}."
        raise BiltOperatorSemanticsError(message)
    children = tuple(describe_expression(child, symbol_domains) for child in tree.args)
    described = describe_operator(tree, tuple(child.domain for child in children))
    return ExpressionSemantics(tree, described.output_domain, children, described.operand_relations)


def describe_operator(
    tree: Tree,
    operand_domains: tuple[Domain, ...],
) -> OperatorSemantics:
    """Return one shared domain and dependency rule for a symbolic operation."""
    if len(tree.args) != len(operand_domains):
        message = "An operator needs one domain for each operand."
        raise BiltOperatorSemanticsError(message)

    if tree.head in (ADD, MUL, POW, NEG, INV):
        return _arithmetic_operator(tree, operand_domains)

    if tree.head in (SUM, MEAN, MIN, MAX, PROD, ISEL, SEL, GROUP_SUM):
        return _axis_semantics(tree, operand_domains)

    if tree.head in (CONDITIONAL, WHERE):
        if len(operand_domains) != _CONDITIONAL_ARITY:
            message = "Conditional selection requires three operands."
            raise BiltOperatorSemanticsError(message)
        # A predicate and both branches may contribute at each output coordinate.
        # Keep conservative dependencies, independent of runtime mask values.
        result = union(*operand_domains)
        return OperatorSemantics(result, tuple(CoordinateRelation(item, result) for item in operand_domains))

    if tree.head in (MASK_AND, MASK_OR, MASK_NOT):
        expected = 1 if tree.head is MASK_NOT else _BINARY_ARITY
        if len(operand_domains) != expected:
            message = f"Mask operation {tree.head!s} requires {expected} operand(s)."
            raise BiltOperatorSemanticsError(message)
        result = union(*operand_domains)
        return OperatorSemantics(result, tuple(CoordinateRelation(item, result) for item in operand_domains))

    if tree.is_relation:
        if len(operand_domains) != _BINARY_ARITY:
            message = "A comparison requires two operands."
            raise BiltOperatorSemanticsError(message)
        result = union(*operand_domains)
        return OperatorSemantics(result, tuple(CoordinateRelation(item, result) for item in operand_domains))

    message = f"Unsupported symbolic operator semantics for {tree.head!s}."
    raise BiltOperatorSemanticsError(message)


def _arithmetic_operator(tree: Tree, operand_domains: tuple[Domain, ...]) -> OperatorSemantics:
    if tree.head in (NEG, INV) and len(operand_domains) != 1:
        message = f"{tree.head!s} must have one operand."
        raise BiltOperatorSemanticsError(message)
    if tree.head is POW and len(operand_domains) != _BINARY_ARITY:
        message = "Power must have two operands."
        raise BiltOperatorSemanticsError(message)
    if tree.head in (ADD, MUL) and not operand_domains:
        message = f"{tree.head!s} needs at least one operand."
        raise BiltOperatorSemanticsError(message)
    result = union(*operand_domains)
    return OperatorSemantics(result, tuple(CoordinateRelation(item, result) for item in operand_domains))


def without_axis(value_domain: Domain, named_axis: Axis) -> Domain:
    """Remove one named axis using the same domain rule as structural analysis.

    This is independent of coordinate bindings or numerical axis positions,
    so expression lowering can use it for both literal and symbolic selectors.
    """
    if named_axis not in value_domain.axes:
        message = f"Axis {named_axis!s} is not present in domain {value_domain!s}."
        raise BiltOperatorSemanticsError(message)
    return Domain(tuple(axis for axis in value_domain.axes if axis != named_axis))


def _axis_semantics(tree: Tree, domains: tuple[Domain, ...]) -> OperatorSemantics:
    return _grouped_sum_operator(tree, domains) if tree.head is GROUP_SUM else _axis_operator(tree, domains)


def _axis_operator(tree: Tree, domains: tuple[Domain, ...]) -> OperatorSemantics:
    count = 3 if tree.head in (ISEL, SEL) else 2
    if len(domains) != count or len(tree.args) != count:
        message = f"Operator {tree.head!s} requires {count} operands."
        raise BiltOperatorSemanticsError(message)

    axis_tree = tree.args[1]
    if not axis_tree.is_leaf or axis_tree.head.atom_type is not NamedAxisType:
        message = f"Operator {tree.head!s} requires a literal named axis."
        raise BiltOperatorSemanticsError(message)
    named_axis = typing.cast("Axis", axis_tree.head.value)
    source = domains[0]
    if named_axis not in source.axes:
        message = f"Cannot apply {tree.head!s} to absent axis {named_axis!s}."
        raise BiltOperatorSemanticsError(message)
    output = without_axis(source, named_axis)

    if tree.head in (ISEL, SEL):
        selector = tree.args[2]
        atom_type = IntType if tree.head is ISEL else CoordinateType
        if not selector.is_leaf or selector.head.atom_type is not atom_type:
            message = f"{tree.head!s} requires a literal selector."
            raise BiltOperatorSemanticsError(message)
        if tree.head is SEL and isinstance(selector.head.value, CoordinateSelection):
            mapping = selector.head.value
            if mapping.axis in source.axes:
                message = "A coordinate map requires a distinct result axis absent from the receiver."
                raise BiltOperatorSemanticsError(message)
            output = union(output, Domain((mapping.axis,)))
            selection = AxisSelector(named_axis, "map", mapping)
        else:
            selection = AxisSelector(named_axis, "position" if tree.head is ISEL else "label", selector.head.value)
        relation = CoordinateRelation(source, output, selector=selection)
    else:
        relation = CoordinateRelation(source, output, reduced_axes=(named_axis,))
    return OperatorSemantics(output, (relation, *(None for _ in range(count - 1))))


def _grouped_sum_operator(tree: Tree, domains: tuple[Domain, ...]) -> OperatorSemantics:
    source = domains[0]
    axis = typing.cast("Axis", tree.args[1].head.value)
    mapping = typing.cast("CoordinateSelection", tree.args[2].head.value)
    if axis not in source.axes or mapping.axis in source.axes:
        message = "Grouped sum requires a present source axis and an absent destination axis."
        raise BiltOperatorSemanticsError(message)
    output = union(without_axis(source, axis), Domain((mapping.axis,)))
    grouping = AxisSelector(axis, "map", mapping)
    return OperatorSemantics(output, (CoordinateRelation(source, output, grouping=grouping), None, None))
