"""Physical theory declarations and explicitly supplied applicability evidence."""

from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

if TYPE_CHECKING:
    from collections.abc import Mapping

    from bilt.core._property_matching import MathematicalProperty
    from bilt.core._quantity_kind import QuantityKind
    from bilt.symbolic._algebra._sign import SignAssumption


@dataclass(frozen=True, slots=True)
class ApplicabilityCondition:
    """A named contextual requirement, not a theorem derived from the model."""

    key: str
    description: str

    def __post_init__(self) -> None:
        if not self.key.strip() or not self.description.strip():
            msg = "An applicability condition requires a nonempty key and description."
            raise ValueError(msg)


@dataclass(frozen=True, slots=True)
class CoordinateSign:
    """An explicit assumption about an independent real coordinate's sign."""

    quantity: QuantityKind
    sign: SignAssumption

    def __post_init__(self) -> None:
        if self.sign not in ("nonnegative", "nonpositive"):
            msg = "Unsupported coordinate sign."
            raise ValueError(msg)


@dataclass(frozen=True, slots=True)
class PhysicalTheory:
    """A collection of mathematical expectations and separate applicability requirements."""

    name: str
    properties: tuple[MathematicalProperty[QuantityKind], ...]
    conditions: tuple[ApplicabilityCondition, ...] = ()
    assumptions: tuple[CoordinateSign, ...] = ()

    def __post_init__(self) -> None:
        if not self.name.strip() or not self.properties:
            msg = "A physical theory requires a name and at least one property."
            raise ValueError(msg)
        if len({condition.key for condition in self.conditions}) != len(self.conditions):
            msg = "Applicability condition keys must be unique."
            raise ValueError(msg)
        if len({assumption.quantity for assumption in self.assumptions}) != len(self.assumptions):
            msg = "Coordinate sign assumptions must be unique per semantic kind."
            raise ValueError(msg)


@dataclass(frozen=True, slots=True)
class ApplicabilityAssessment:
    """Record caller assertions without treating them as verified model properties."""

    satisfied: tuple[ApplicabilityCondition, ...]
    rejected: tuple[ApplicabilityCondition, ...]
    unresolved: tuple[ApplicabilityCondition, ...]

    @property
    def status(self) -> Literal["applicable", "not_applicable", "unknown"]:
        if self.rejected:
            return "not_applicable"
        return "unknown" if self.unresolved else "applicable"


def assess_applicability(theory: PhysicalTheory, assertions: Mapping[str, bool]) -> ApplicabilityAssessment:
    """Assess contextual requirements solely from explicit caller assertions.

    Missing evidence is unknown, not false. A positive assessment does not
    establish that the assertions are physically true, that the independent
    boundary is feasible, or that the theory's sign assumptions hold.
    """
    if not assertions.keys() <= {condition.key for condition in theory.conditions}:
        msg = "Unknown physical applicability condition."
        raise ValueError(msg)
    if any(not isinstance(value, bool) for value in assertions.values()):
        msg = "Applicability assertions must be boolean."
        raise TypeError(msg)
    return ApplicabilityAssessment(
        tuple(condition for condition in theory.conditions if assertions.get(condition.key) is True),
        tuple(condition for condition in theory.conditions if assertions.get(condition.key) is False),
        tuple(condition for condition in theory.conditions if condition.key not in assertions),
    )
