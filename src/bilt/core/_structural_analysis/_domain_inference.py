"""Infer a unique least named-axis layout for a supported joint linear block."""

import collections
import dataclasses
import typing

from bilt.core._structural_analysis._linear_block import BiltLinearBlockError
from bilt.symbolic._atoms import GROUP_SUM, IndexOpType, NamedAxisType, ReductionOpType, SymbolType
from bilt.symbolic._axes import CoordinateSelection
from bilt.symbolic._domains import Domain

if typing.TYPE_CHECKING:
    from collections.abc import Mapping

    from bilt.symbolic._axes import Axis
    from bilt.symbolic._tree import Tree


@dataclasses.dataclass(frozen=True)
class _Presence:
    """An axis is present if fixed or present in any of the masked unknowns."""

    mask: int = 0
    fixed: bool = False

    def combine(self, other: _Presence) -> _Presence:
        return _Presence(self.mask | other.mask, self.fixed or other.fixed)

    def value(self, included: int, excluded: int) -> bool | None:
        if self.fixed or self.mask & included:
            return True
        return None if self.mask & ~excluded else False


@dataclasses.dataclass(frozen=True)
class _Axis:
    unknowns: int
    rows: tuple[_Presence, ...]
    required: tuple[_Presence, ...]

    def propagate(self, included: int, excluded: int) -> tuple[int, int] | None:
        for required in self.required:
            state = required.value(included, excluded)
            if state is False:
                return None
            remaining = required.mask & ~excluded
            if state is None and remaining.bit_count() == 1:
                included |= remaining
        states = [row.value(included, excluded) for row in self.rows]
        row_min = sum(state is True for state in states)
        row_max = sum(state is not False for state in states)
        unknown_min = (self.unknowns & included).bit_count()
        unknown_max = (self.unknowns & ~excluded).bit_count()
        if row_min > unknown_max or unknown_min > row_max:
            return None
        if row_min == unknown_max:
            included |= self.unknowns & ~excluded
        if row_max == unknown_min:
            excluded |= self.unknowns & ~included
        return included, excluded


@dataclasses.dataclass
class _Constraints:
    names: tuple[str, ...]
    named_axes: tuple[Axis, ...]
    axes: tuple[_Axis, ...]

    @property
    def all_bits(self) -> int:
        return (1 << (len(self.names) * len(self.named_axes))) - 1

    def domains(self, included: int) -> dict[str, Domain]:
        width = len(self.names)
        return {
            name: Domain(
                tuple(
                    named_axis
                    for axis, named_axis in enumerate(self.named_axes)
                    if included & (1 << (axis * width + index))
                )
            )
            for index, name in enumerate(self.names)
        }

    def square(self, included: int) -> bool:
        """Compare complete row domains, not only scalar counts per axis."""
        width = len(self.names)
        outputs = [0] * width
        rows = [0] * width
        for axis, constraint in enumerate(self.axes):
            for index, presence in enumerate(constraint.rows):
                if presence.value(included, self.all_bits ^ included):
                    rows[index] |= 1 << axis
                if included & (1 << (axis * width + index)):
                    outputs[index] |= 1 << axis
        return collections.Counter(outputs) == collections.Counter(rows)

    def propagate(self, included: int, excluded: int, omit: int) -> tuple[int, int] | None:
        while True:
            previous = included, excluded
            if omit and not omit & excluded:
                remaining = omit & ~included
                if not remaining:
                    return None
                if remaining.bit_count() == 1:
                    excluded |= remaining
            for axis in self.axes:
                settled = axis.propagate(included, excluded)
                if settled is None:
                    return None
                included, excluded = settled
            if included & excluded:
                return None
            if previous == (included, excluded):
                return included, excluded

    def find(self, included: int, excluded: int, *, omit: int = 0) -> int | None:
        """Find a minimal layout; omit requires at least one named bit to be absent."""
        pending = [(included, excluded)]
        while pending:
            settled = self.propagate(*pending.pop(), omit)
            if settled is None:
                continue
            included, excluded = settled
            # Unassigned axes are absent in the candidate. This commonly proves
            # the least layout directly, without exploring other assignments.
            if self.valid(included, omit):
                return included
            remaining = self.all_bits & ~(included | excluded)
            if remaining:
                bit = remaining & -remaining
                pending.append((included | bit, excluded))
                pending.append((included, excluded | bit))
        return None

    def valid(self, included: int, omit: int) -> bool:
        excluded = self.all_bits ^ included
        return (
            (not omit or included & omit != omit)
            and all(required.value(included, excluded) for axis in self.axes for required in axis.required)
            and self.square(included)
        )


def infer_linear_domains(
    names: tuple[str, ...],
    rows: tuple[tuple[Tree, Tree], ...],
    known: Mapping[str, Domain],
    hints: Mapping[str, Domain],
    canonical: Domain,
) -> dict[str, Domain]:
    """Choose a layout contained in every other supported layout, or request hints.

    The canonical domain identifies available axes. Domain hints are exact.
    Square layouts follow the joint assembler's equation/unknown domain multiset
    rule, independently of coordinate counts and matching row order.
    """
    if any(named_axis not in canonical.axes for hint in hints.values() for named_axis in hint.axes):
        message = "No consistent linear-block domain layout: a Domain hint uses an unbound axis."
        raise BiltLinearBlockError(message)
    constraints = _compile_constraints(names, rows, known, canonical)
    named_axes = constraints.named_axes
    width = len(names)
    included = excluded = 0
    for axis, named_axis in enumerate(named_axes):
        for index, name in enumerate(names):
            if name in hints:
                bit = 1 << (axis * width + index)
                if named_axis in hints[name].axes:
                    included |= bit
                else:
                    excluded |= bit
    settled = constraints.propagate(included, excluded, 0)
    solution = None if settled is None else constraints.find(*settled)
    if solution is None or settled is None:
        message = "No consistent linear-block domain layout satisfies the equations and Domain hints."
        raise BiltLinearBlockError(message)
    # A candidate composed entirely of forced bits is already the least layout.
    alternatives = solution & ~settled[0]
    if alternatives and constraints.find(included, excluded, omit=alternatives) is not None:
        ports = ", ".join(names)
        message = f"Ambiguous linear-block domains for {ports}. Add Domain hints to select a layout."
        raise BiltLinearBlockError(message)
    return constraints.domains(solution)


def _compile_constraints(
    names: tuple[str, ...], rows: tuple[tuple[Tree, Tree], ...], known: Mapping[str, Domain], canonical: Domain
) -> _Constraints:
    available = set(canonical.axes)
    named_axes = canonical.axes
    width = len(names)
    axes = []
    for axis, named_axis in enumerate(named_axes):
        variables = {name: 1 << (axis * width + index) for index, name in enumerate(names)}
        compiler = _AxisCompiler(named_axis, variables, known, available)
        presence = tuple(compiler.presence(left).combine(compiler.presence(right)) for left, right in rows)
        axes.append(_Axis(sum(variables.values()), presence, tuple(compiler.required)))
    if not named_axes:
        # Still inspect operators: an unbound reduction cannot invent an extent.
        compiler = _AxisCompiler(None, {}, known, available)
        for left, right in rows:
            compiler.presence(left)
            compiler.presence(right)
    return _Constraints(names, named_axes, tuple(axes))


@dataclasses.dataclass
class _AxisCompiler:
    named_axis: Axis | None
    variables: Mapping[str, int]
    known: Mapping[str, Domain]
    available: set[Axis]
    required: list[_Presence] = dataclasses.field(default_factory=list)
    cache: dict[Tree, _Presence] = dataclasses.field(default_factory=dict)

    def presence(self, tree: Tree) -> _Presence:
        if tree not in self.cache:
            self.cache[tree] = self._presence(tree)
        return self.cache[tree]

    def _presence(self, tree: Tree) -> _Presence:
        if tree.is_leaf:
            if tree.head.atom_type is SymbolType:
                name = typing.cast("str", tree.head.value)
                if name in self.variables:
                    return _Presence(self.variables[name])
                return _Presence(fixed=name in self.known and self.named_axis in self.known[name].axes)
            return _Presence()
        if tree.head.atom_type in (ReductionOpType, IndexOpType):
            axis = tree.args[1]
            if axis.head.atom_type is not NamedAxisType or axis.head.value not in self.available:
                message = (
                    f"Cannot infer linear-block domains: {tree.head} requires an axis "
                    f"present in the block inputs or bound coordinates (got {axis.head.value})."
                )
                raise BiltLinearBlockError(message)
            value = self.presence(tree.args[0])
            if axis.head.value == self.named_axis:
                self.required.append(value)
                return _Presence()
            return self._selection_presence(tree, value)
        result = _Presence()
        for child in tree.args:
            result = result.combine(self.presence(child))
        return result

    def _selection_presence(self, tree: Tree, value: _Presence) -> _Presence:
        if (tree.head.atom_type is IndexOpType or tree.head is GROUP_SUM) and isinstance(
            tree.args[2].head.value, CoordinateSelection
        ):
            selection = tree.args[2].head.value
            if selection.axis not in self.available:
                message = "Coordinate selection result axis must be present in the block inputs or bound coordinates."
                raise BiltLinearBlockError(message)
            if selection.axis == self.named_axis:
                return _Presence(fixed=True)
        return value
