"""Bind mathematical property templates to explicitly scoped semantic quantities."""

from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

from bilt.core._mathematical_properties import (
    BoundaryValue,
    Bounds,
    Conservation,
    Convexity,
    DifferentialIdentity,
    Even,
    Monotonicity,
    NonNegative,
    Odd,
    Symmetry,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

    from bilt.core._port_declaration import PortDeclaration
    from bilt.core._quantity_kind import QuantityKind

type MathematicalProperty[T] = (
    DifferentialIdentity[T]
    | Monotonicity[T]
    | Convexity[T]
    | NonNegative[T]
    | Bounds[T]
    | BoundaryValue[T]
    | Symmetry[T]
    | Even[T]
    | Odd[T]
    | Conservation[T]
)


def map_property[T, U](  # noqa: PLR0911
    template: MathematicalProperty[T], bind: Callable[[T], U]
) -> MathematicalProperty[U]:
    """Replace every selector, preserving the property's mathematical meaning."""
    if isinstance(template, DifferentialIdentity):
        return DifferentialIdentity(
            bind(template.quantity), bind(template.wrt), bind(template.equals), tuple(map(bind, template.held_constant))
        )
    if isinstance(template, Monotonicity):
        return Monotonicity(
            bind(template.quantity), bind(template.wrt), tuple(map(bind, template.held_constant)), template.increasing
        )
    if isinstance(template, Convexity):
        return Convexity(
            bind(template.quantity), tuple(map(bind, template.wrt)), tuple(map(bind, template.held_constant))
        )
    if isinstance(template, NonNegative):
        return NonNegative(bind(template.quantity))
    if isinstance(template, Bounds):
        return Bounds(bind(template.quantity), template.lower, template.upper)
    if isinstance(template, BoundaryValue):
        return BoundaryValue(
            bind(template.quantity),
            tuple((bind(selector), value) for selector, value in template.at),
            template.equals,
            tuple(map(bind, template.held_constant)),
        )
    if isinstance(template, Symmetry):
        first, second = template.exchange
        return Symmetry(bind(template.quantity), (bind(first), bind(second)), tuple(map(bind, template.held_constant)))
    if isinstance(template, Even):
        return Even(bind(template.quantity), bind(template.wrt), tuple(map(bind, template.held_constant)))
    if isinstance(template, Odd):
        return Odd(bind(template.quantity), bind(template.wrt), tuple(map(bind, template.held_constant)))
    return Conservation(tuple((bind(selector), coefficient) for selector, coefficient in template.terms))


@dataclass(frozen=True, slots=True)
class PropertyMatch:
    """A candidate binding, not a judgement that the physical law applies."""

    template: MathematicalProperty[QuantityKind]
    bound: MathematicalProperty[str] | None
    bindings: tuple[tuple[QuantityKind, str], ...]
    missing: tuple[QuantityKind, ...]
    ambiguous: tuple[tuple[QuantityKind, tuple[str, ...]], ...]

    @property
    def status(self) -> Literal["matched", "missing", "ambiguous"]:
        """Distinguish a complete candidate from unresolved roles."""
        if self.ambiguous:
            return "ambiguous"
        return "missing" if self.missing else "matched"


def quantity_candidates(
    kind: QuantityKind, declarations: Mapping[str, PortDeclaration], scope: frozenset[str]
) -> tuple[str, ...]:
    """Find exact semantic matches; the caller validates the scope."""
    return tuple(
        name
        for name in sorted(scope)
        if declarations[name].quantity_kind == kind and declarations[name].dimensionality == kind.dimension
    )


def match_property(
    template: MathematicalProperty[QuantityKind],
    declarations: Mapping[str, PortDeclaration],
    *,
    scope: frozenset[str],
) -> PropertyMatch:
    """Match exact semantic kinds within a caller-selected set of interface fields.

    A scope must refer to one relevant physical object/control volume and
    reference frame, as appropriate to the law. This function cannot establish
    these assumptions, orientation, independent-variable admissibility or
    differentiability. Equal dimensions and field names are not evidence of
    semantic identity. Multiple candidates are reported, never guessed.
    """
    if unknown := scope - declarations.keys():
        msg = f"Property scope contains unknown quantity fields: {sorted(unknown)}."
        raise ValueError(msg)

    bindings: dict[QuantityKind, str] = {}
    missing: dict[QuantityKind, None] = {}
    ambiguous: dict[QuantityKind, tuple[str, ...]] = {}

    def select(kind: QuantityKind) -> str:
        candidates = quantity_candidates(kind, declarations, scope)
        if not candidates:
            missing[kind] = None
            return ""
        if len(candidates) != 1:
            ambiguous[kind] = candidates
            return ""
        bindings[kind] = candidates[0]
        return candidates[0]

    bound = map_property(template, select)
    return PropertyMatch(
        template,
        None if missing or ambiguous else bound,
        tuple(bindings.items()),
        tuple(missing),
        tuple(ambiguous.items()),
    )
