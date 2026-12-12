"""Exact polynomial residuals for single-coordinate reflection parity."""

from bilt.symbolic._algebra._polynomial import Polynomial


def parity_residual(polynomial: Polynomial, coordinate: str, *, even: bool) -> Polynomial:
    """Return f(x) - f(-x) for even parity, or f(x) + f(-x) for odd parity."""
    return Polynomial(
        {
            term: 2 * coefficient
            for term, coefficient in polynomial.coefficients.items()
            if bool(term.count(coordinate) % 2) == even
        }
    )
