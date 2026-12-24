__all__ = [
    "DomainRegistry",
]

import typing

import numpy as np

from bilt.core._errors import BiltDomainBindingError, BiltDomainRegistryLockedError
from bilt.symbolic._axes import CoordinateAxis
from bilt.symbolic._coordinate_operators import ResolvedCoordinateOperator

if typing.TYPE_CHECKING:
    import collections.abc

    from bilt.symbolic._axes import Axis, Coordinate
    from bilt.symbolic._coordinate_operators import CoordinateOperator
    from bilt.symbolic._domains import Domain


@typing.runtime_checkable
class _DomainValue(typing.Protocol):
    """A concrete value associated with a domain."""

    @property
    def domain(self) -> Domain: ...

    @property
    def shape(self) -> tuple[int, ...]: ...


class DomainRegistry:
    """Concrete axis bindings for one evaluation.

    Each named axis has one extent and may optionally have a
    coordinate axis.
    """

    def __init__(self) -> None:
        self._bindings: dict[Axis, int | CoordinateAxis] = {}
        self._locked_against_new_axes = False
        self._coordinate_operators: dict[CoordinateOperator, ResolvedCoordinateOperator] = {}

    def bind(self, value: object) -> None:
        """Bind any domain information exposed by a value."""
        if isinstance(value, CoordinateAxis):
            self.bind_axis(value)
        elif isinstance(value, _DomainValue):
            self.bind_value(value)

    def bind_all(
        self,
        values: collections.abc.Iterable[object],
    ) -> None:
        """Bind domain information from multiple values."""
        for value in values:
            self.bind(value)

    def bind_value(self, value: _DomainValue) -> None:
        """Bind the axes discovered from a concrete value."""
        if len(value.domain.axes) != len(value.shape):
            message = f"Value rank {len(value.shape)} does not match domain rank {len(value.domain.axes)}."
            raise BiltDomainBindingError(message)

        coordinates = typing.cast("tuple[CoordinateAxis, ...]", getattr(value, "coordinate_axes", ()))
        for coordinate_axis in coordinates:
            self.bind_tensor_axis(coordinate_axis)

        for named_axis, size in zip(
            value.domain.axes,
            value.shape,
            strict=True,
        ):
            self._bind_size(named_axis, size)

    def bind_axis(self, axis: CoordinateAxis) -> None:
        """Bind concrete coordinates to an axis."""
        existing = self._bindings.get(axis.axis)

        if existing is None:
            if self._locked_against_new_axes:
                raise BiltDomainRegistryLockedError

            self._bindings[axis.axis] = axis
            return

        if isinstance(existing, int):
            if existing != len(axis):
                message = f"Axis {axis.axis!s} has inconsistent sizes: {existing} and {len(axis)}."
                raise BiltDomainBindingError(message)

            if self._locked_against_new_axes:
                raise BiltDomainRegistryLockedError

            self._bindings[axis.axis] = axis
            return

        if existing.coordinates != axis.coordinates:
            message = f"Axis {axis.axis!s} has conflicting coordinate definitions."
            raise BiltDomainBindingError(message)

    def bind_tensor_axis(self, axis: CoordinateAxis) -> None:
        """Bind a labelled tensor; compatible orders are aligned during lowering."""
        existing = self._bindings.get(axis.axis)
        if isinstance(existing, CoordinateAxis):
            self.alignment_positions(axis)
        else:
            self.bind_axis(axis)

    def alignment_positions(self, axis: CoordinateAxis) -> tuple[int, ...]:
        """Return source positions in the evaluation's established label order."""
        target = self.axis(axis.axis)
        positions = {label: index for index, label in enumerate(axis.coordinates)}
        if (
            len(positions) != len(axis)
            or len(set(target.coordinates)) != len(target)
            or positions.keys() != set(target.coordinates)
        ):
            message = f"Axis {axis.axis!s} has incompatible coordinate labels."
            raise BiltDomainBindingError(message)
        return tuple(positions[label] for label in target.coordinates)

    def reference_positions(
        self, source: Axis, reference_axis: Axis, references: tuple[Coordinate, ...], labels: CoordinateAxis | None
    ) -> tuple[int, ...]:
        """Resolve known labels in the reference tensor's evaluation order."""
        if len(references) != self.size(reference_axis):
            message = f"Expected one coordinate reference per element of {reference_axis!s}."
            raise BiltDomainBindingError(message)
        if labels is not None:
            references = tuple(references[index] for index in self.alignment_positions(labels))
        coordinates = self.axis(source).coordinates
        positions = {label: index for index, label in enumerate(coordinates)}
        if len(positions) != len(coordinates):
            message = f"Axis {source!s} has duplicate coordinate labels."
            raise BiltDomainBindingError(message)
        return tuple(positions[label] if label in positions else self.position(source, label) for label in references)

    def resolve_coordinate_operator(self, operator: CoordinateOperator) -> ResolvedCoordinateOperator:
        """Resolve and share gather/scatter connectivity within this evaluation."""
        if operator not in self._coordinate_operators:
            mapping = operator.reference
            positions = (
                self.reference_positions(operator.referenced_axis, mapping.axis, mapping.references, mapping.labels)
                if mapping.offset is None
                else self._offset_positions(
                    operator.referenced_axis, mapping.axis, mapping.offset, periodic=mapping.periodic
                )
            )
            self._coordinate_operators[operator] = ResolvedCoordinateOperator.from_positions(
                positions, self.size(operator.referenced_axis)
            )
        return self._coordinate_operators[operator]

    def _offset_positions(
        self, referenced_axis: Axis, reference_axis: Axis, offset: int, *, periodic: bool
    ) -> tuple[int, ...]:
        # Cross-axis maps embed indices, so both bindings must participate in
        # the compilation signature. Same-axis rolls need only a runtime extent.
        if periodic and referenced_axis == reference_axis:
            count = size = self.size(reference_axis)
        else:
            count = len(self.axis(reference_axis))
            size = len(self.axis(referenced_axis))
        if periodic:
            if not size and count:
                message = f"Cannot wrap references into empty axis {referenced_axis!s}."
                raise BiltDomainBindingError(message)
            return tuple((i + offset) % size for i in range(count))
        if count and (offset < 0 or offset + count > size):
            message = (
                f"Coordinate offset {offset} from {reference_axis!s} (size {count}) "
                f"is outside {referenced_axis!s} (size {size})."
            )
            raise BiltDomainBindingError(message)
        return tuple(range(offset, offset + count))

    def coordinate_axes(self, domain: Domain) -> tuple[CoordinateAxis, ...]:
        """Return the labelled bindings belonging to a tensor domain."""
        return tuple(
            binding
            for named_axis in domain.axes
            if isinstance(binding := self._bindings.get(named_axis), CoordinateAxis)
        )

    def size(self, named_axis: Axis) -> int:
        """Return the size bound to an axis."""
        binding = self._binding(named_axis)

        if isinstance(binding, int):
            return binding

        return len(binding)

    def axis(self, named_axis: Axis) -> CoordinateAxis:
        """Return the coordinate axis bound to an axis."""
        binding = self._binding(named_axis)

        if isinstance(binding, int):
            message = f"Axis {named_axis!s} has no coordinate axis."
            raise BiltDomainBindingError(message)

        return binding

    def position(self, named_axis: Axis, coordinate: object) -> int:
        axis = self.axis(named_axis)

        for position, candidate in enumerate(axis.coordinates):
            if candidate == coordinate:
                return position

            if isinstance(candidate, float) and isinstance(coordinate, float):
                tolerance = 8 * np.finfo(float).eps * max(1.0, abs(candidate), abs(coordinate))
                if abs(candidate - coordinate) <= tolerance:
                    return position

        message = f"Coordinate {coordinate!r} is not present on axis {named_axis!r}."
        raise BiltDomainBindingError(message)

    def coordinate_signature(
        self,
    ) -> tuple[tuple[Axis, tuple[Coordinate, ...]], ...]:
        """Return the coordinate bindings that affect compiled evaluation."""
        return tuple(
            (named_axis, binding.coordinates)
            for named_axis, binding in self._bindings.items()
            if isinstance(binding, CoordinateAxis)
        )

    def lock_against_new_axes(self) -> None:
        self._locked_against_new_axes = True

    def _bind_size(
        self,
        named_axis: Axis,
        size: int,
    ) -> None:
        existing = self._bindings.get(named_axis)

        if existing is None:
            if self._locked_against_new_axes:
                raise BiltDomainRegistryLockedError

            self._bindings[named_axis] = size
            return

        existing_size = existing if isinstance(existing, int) else len(existing)

        if existing_size != size:
            message = f"Axis {named_axis!s} has inconsistent sizes: {existing_size} and {size}."
            raise BiltDomainBindingError(message)

    def _binding(self, named_axis: Axis) -> int | CoordinateAxis:
        try:
            return self._bindings[named_axis]
        except KeyError:
            message = f"Axis {named_axis!s} is not bound."
            raise BiltDomainBindingError(message) from None
