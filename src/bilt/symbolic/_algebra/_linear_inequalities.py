"""Bounded exact Fourier-Motzkin projection for affine weak inequalities."""

from dataclasses import dataclass
from fractions import Fraction
from typing import Literal

type Row = tuple[Fraction, ...]
type Rows = tuple[Row, ...]


@dataclass(frozen=True, slots=True)
class LinearProjection:
    """Exact projected inequalities, or an explicit exhausted budget."""

    status: Literal["feasible", "infeasible", "unknown"]
    rows: Rows = ()
    reason: str | None = None


def _normalise(rows: Rows) -> Rows:
    """Remove positive rescalings and constant tautologies."""
    result: set[Row] = set()
    for row in rows:
        scale = next((abs(value) for value in row[:-1] if value), None)
        if scale is None:
            if row[-1] < 0:
                return ((*tuple(Fraction() for _ in row[:-1]), Fraction(-1)),)
            continue
        result.add(tuple(value / scale for value in row))
    return tuple(sorted(result))


def _contradiction(rows: Rows) -> bool:
    return any(not any(row[:-1]) and row[-1] < 0 for row in rows)


def _eliminate(rows: Rows, column: int, budget: int) -> Rows | None:
    positive = [row for row in rows if row[column] > 0]
    negative = [row for row in rows if row[column] < 0]
    zero = [row[:column] + row[column + 1 :] for row in rows if not row[column]]
    # Check work before constructing a potentially quadratic intermediate.
    if len(zero) + len(positive) * len(negative) > budget:
        return None
    for upper in negative:
        for lower in positive:
            combined = tuple(
                left / lower[column] - right / upper[column] for left, right in zip(lower, upper, strict=True)
            )
            zero.append(combined[:column] + combined[column + 1 :])
    return _normalise(tuple(zero))


def _project(rows: Rows, columns: tuple[int, ...], max_rows: int) -> LinearProjection:
    if _contradiction(rows):
        return LinearProjection("infeasible")
    current = rows
    for column in columns:
        reduced = _eliminate(current, column, max_rows)
        if reduced is None:
            return LinearProjection("unknown", reason="Elimination row budget exceeded.")
        current = reduced
        if _contradiction(current):
            return LinearProjection("infeasible")
    return LinearProjection("feasible", current)


def _validate_projection(rows: Rows, variables: int, keep: tuple[int, ...], max_rows: int) -> None:
    if variables < 0 or max_rows < 1:
        msg = "Variable count must be nonnegative and row budget positive."
        raise ValueError(msg)
    if tuple(sorted(set(keep))) != keep or any(index < 0 or index >= variables for index in keep):
        msg = "Retained coordinates must be distinct, sorted and in range."
        raise ValueError(msg)
    if any(len(row) != variables + 1 for row in rows):
        msg = "Inequality row has incorrect width."
        raise ValueError(msg)
    if any(not isinstance(value, (int, Fraction)) for row in rows for value in row):
        msg = "Exact inequality coefficients must be integers or Fractions."
        raise TypeError(msg)


def project_inequalities(
    rows: Rows, *, variables: int, keep: tuple[int, ...] = (), max_rows: int = 512
) -> LinearProjection:
    """Project rational weak inequalities onto selected coordinates.

    A row means dot(row[:-1], x) + row[-1] >= 0. All variables
    range over the reals. Retained coordinates appear in original order.
    A feasible status denotes a nonempty projection, not merely the
    absence of a constant contradiction in a partially eliminated system.
    The row budget bounds intermediate pair generation.
    """
    _validate_projection(rows, variables, keep, max_rows)
    if len(rows) > max_rows:
        return LinearProjection("unknown", reason="Input row budget exceeded.")
    current = _normalise(tuple(tuple(Fraction(value) for value in row) for row in rows))
    columns = tuple(column for column in reversed(range(variables)) if column not in keep)
    projection = _project(current, columns, max_rows)
    if projection.status != "feasible":
        return projection
    # Check nonemptiness of the retained projection independently.
    feasibility = _project(projection.rows, tuple(reversed(range(len(keep)))), max_rows)
    if feasibility.status != "feasible":
        return feasibility
    return projection


def projected_interval(rows: Rows) -> tuple[Fraction | None, Fraction | None]:
    """Return exact endpoints of a feasible one-coordinate projection."""
    lower: list[Fraction] = []
    upper: list[Fraction] = []
    for coefficient, constant in rows:
        if coefficient > 0:
            lower.append(-constant / coefficient)
        elif coefficient < 0:
            upper.append(-constant / coefficient)
    return max(lower, default=None), min(upper, default=None)
