"""Bounded exact search for witnesses of polynomial residual violations."""

from dataclasses import dataclass
from fractions import Fraction
from itertools import islice, product
from typing import TYPE_CHECKING, Literal

from bilt.symbolic._algebra._boundary_values import substitute_polynomial_values

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

    from bilt.symbolic._algebra._polynomial import Polynomial
    from bilt.symbolic._algebra._sign import SignAssumption

type ResidualRequirement = Literal["zero", "nonnegative", "nonpositive"]
type ExactCoordinate = int | Fraction

_DEFAULT_VALUES = (0, 1, -1, 2, -2, Fraction(1, 2), Fraction(-1, 2))


@dataclass(frozen=True, slots=True)
class PolynomialWitness:
    """Exact violation of a residual requirement, not a model counterexample."""

    coordinates: tuple[tuple[str, Fraction], ...]
    residual: Fraction
    requirement: ResidualRequirement


@dataclass(frozen=True, slots=True)
class WitnessSearch:
    """Search outcome; absence of a witness is not evidence of a proof."""

    witness: PolynomialWitness | None
    examined: int
    exhausted: bool


def _violates(value: Fraction, requirement: ResidualRequirement) -> bool:
    if requirement == "zero":
        return value != 0
    return value < 0 if requirement == "nonnegative" else value > 0


def _coordinate_values(values: tuple[ExactCoordinate, ...], sign: SignAssumption | None) -> tuple[Fraction, ...]:
    if any(not isinstance(value, (int, Fraction)) for value in values):
        msg = "Witness coordinates must be integers or Fractions."
        raise TypeError(msg)
    return tuple(
        value
        for value in dict.fromkeys(map(Fraction, values))
        if not ((sign == "nonnegative" and value < 0) or (sign == "nonpositive" and value > 0))
    )


def find_polynomial_witness(  # noqa: PLR0913
    residual: Polynomial,
    requirement: ResidualRequirement,
    *,
    independent: frozenset[str],
    assumptions: Mapping[str, SignAssumption],
    candidates: Mapping[str, tuple[ExactCoordinate, ...]] | None = None,
    max_points: int = 256,
    accept: Callable[[PolynomialWitness], bool] | None = None,
) -> WitnessSearch:
    """Search a finite rational grid for a residual violation.

    Coordinates and values are coherent scalar magnitudes. All residual
    symbols must be independent; explicit sign assumptions filter the grid.
    Optional per-coordinate candidate tuples replace the default grid. Empty
    tuples mean no admissible candidate for that coordinate. Search is
    deterministic, lexicographic in coordinate names and stable in supplied
    value order, and stops at the first accepted violation or budget limit. An optional
    acceptance predicate can reject a formal violation and continue the search. A witness
    satisfies the stated sign assumptions, not necessarily the original
    model equations or physical domain. No-witness results never prove a law.
    """
    if max_points < 1:
        msg = "Witness search budget must be positive."
        raise ValueError(msg)
    if requirement not in ("zero", "nonnegative", "nonpositive"):
        msg = "Unknown residual requirement."
        raise ValueError(msg)
    if any(sign not in ("nonnegative", "nonpositive") for sign in assumptions.values()):
        msg = "Unsupported coordinate sign assumption."
        raise ValueError(msg)
    symbols = {symbol for term in residual.coefficients for symbol in term}
    supplied = candidates or {}
    if not (symbols | assumptions.keys() | supplied.keys()) <= independent:
        msg = "Witness search requires declared independent coordinates."
        raise ValueError(msg)
    names = tuple(sorted(independent))
    grid = tuple(_coordinate_values(supplied.get(name, _DEFAULT_VALUES), assumptions.get(name)) for name in names)
    points = product(*grid)
    examined = 0
    for values in islice(points, max_points):
        coordinates = tuple(zip(names, values, strict=True))
        evaluated = substitute_polynomial_values(residual, dict(coordinates))
        value = evaluated.coefficients.get((), Fraction())
        examined += 1
        if _violates(value, requirement):
            witness = PolynomialWitness(coordinates, value, requirement)
            if accept is None or accept(witness):
                return WitnessSearch(witness, examined, exhausted=False)
    return WitnessSearch(None, examined, exhausted=next(points, None) is None)
