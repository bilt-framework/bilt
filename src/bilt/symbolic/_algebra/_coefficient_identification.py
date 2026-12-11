"""Exact affine coefficient identification from polynomial identities."""

from dataclasses import dataclass
from fractions import Fraction
from typing import TYPE_CHECKING, Literal

from bilt.symbolic._algebra._invariants import _nullspace
from bilt.symbolic._algebra._polynomial import PolynomialAnalysisError

if TYPE_CHECKING:
    from bilt.symbolic._algebra._polynomial import Monomial, Polynomial


@dataclass(frozen=True, slots=True)
class CoefficientSolution:
    """Exact affine solution in the stated parameter order.

    Each solution equals particular plus a linear combination of directions.
    Inconsistent equations have no particular solution.
    """

    parameters: tuple[str, ...]
    status: Literal["identified", "underdetermined", "inconsistent"]
    particular: tuple[Fraction, ...] | None
    directions: tuple[tuple[Fraction, ...], ...] = ()
    constraints: tuple[tuple[Fraction, ...], ...] = ()

    @property
    def degrees_of_freedom(self) -> int | None:
        """Return the dimension of the affine family, if consistent."""
        return None if self.particular is None else len(self.directions)


def _rows(polynomial: Polynomial, parameters: tuple[str, ...]) -> tuple[tuple[Fraction, ...], ...]:
    """Collect each state monomial's coefficient as one affine constraint."""
    grouped: dict[Monomial, list[Fraction]] = {}
    for term, coefficient in polynomial.coefficients.items():
        factors = tuple(name for name in term if name in parameters)
        if len(factors) > 1:
            msg = "Identity is nonlinear in the selected coefficients."
            raise PolynomialAnalysisError(msg)
        state = tuple(name for name in term if name not in parameters)
        row = grouped.setdefault(state, [Fraction()] * (len(parameters) + 1))
        row[parameters.index(factors[0]) if factors else len(parameters)] += coefficient
    return tuple(tuple(row) for _, row in sorted(grouped.items()) if any(row))


def identify_coefficients(
    residuals: tuple[Polynomial, ...], parameters: tuple[str, ...]
) -> CoefficientSolution:
    """Solve identities holding for every state in a domain with nonempty interior.

    Parameters are constant coherent magnitudes; all remaining symbols are
    independent state coordinates. Each polynomial must be affine in the
    parameters. The final entry of every constraint row is its constant term.
    No inequality, physical admissibility or numerical fit is inferred.
    """
    if not parameters or len(parameters) != len(set(parameters)):
        msg = "Identification requires distinct nonempty coefficient names."
        raise ValueError(msg)
    if len(parameters) > 32:  # noqa: PLR2004
        msg = "Coefficient identification supports at most 32 parameters."
        raise PolynomialAnalysisError(msg)
    rows = tuple(row for polynomial in residuals for row in _rows(polynomial, parameters))
    if len(rows) > 256:  # noqa: PLR2004
        msg = "Coefficient identification constraint budget exceeded."
        raise PolynomialAnalysisError(msg)
    # Homogenise A*c + b = 0 with an extra coordinate equal to one.
    # The existing exact nullspace routine also handles an empty constraint set.
    basis = _nullspace([list(row) for row in rows], len(parameters) + 1)
    anchor = next((vector for vector in basis if vector[-1]), None)
    if anchor is None:
        return CoefficientSolution(parameters, "inconsistent", None, constraints=rows)
    particular = tuple(value / anchor[-1] for value in anchor[:-1])
    directions = tuple(
        tuple(value - vector[-1] * centre for value, centre in zip(vector[:-1], particular, strict=True))
        for vector in basis
        if vector is not anchor
    )
    return CoefficientSolution(
        parameters, "underdetermined" if directions else "identified", particular, directions, rows
    )
