"""Joint analysis of exact equalities and sufficient sign constraints."""

from dataclasses import dataclass
from fractions import Fraction
from typing import TYPE_CHECKING, Literal

from bilt._preview import require_preview
from bilt.symbolic._algebra._linear_inequalities import project_inequalities, projected_interval

if TYPE_CHECKING:
    from bilt.symbolic._algebra._coefficient_identification import CoefficientSolution
    from bilt.symbolic._algebra._linear_inequalities import Row, Rows

    from ._identification import ConstitutiveIdentification


@dataclass(frozen=True, slots=True)
class CoefficientBound:
    """Exact projection of the certificate region onto one parameter."""

    parameter: str
    lower: Fraction | None = None
    upper: Fraction | None = None
    known: bool = True


@dataclass(frozen=True, slots=True)
class CoefficientRegion:
    """The intersection of equalities and sufficient sign certificates.

    Bounds describe the certificate region, not necessarily every physically
    admissible coefficient. Unknown bounds differ from unbounded endpoints.
    """

    status: Literal["feasible", "certificate_infeasible", "equality_inconsistent", "unknown"]
    parameters: tuple[str, ...] = ()
    bounds: tuple[CoefficientBound, ...] = ()
    reason: str | None = None

    @property
    def unique(self) -> bool:
        """Whether this nonempty certificate region consists of one point."""
        return (
            self.status == "feasible"
            and bool(self.bounds)
            and all(bound.known and bound.lower is not None and bound.lower == bound.upper for bound in self.bounds)
        )


def _dot(left: Row, right: Row) -> Fraction:
    return sum((a * b for a, b in zip(left, right, strict=True)), Fraction())


def _reduce(row: Row, solution: CoefficientSolution, particular: Row) -> Row:
    return (
        *(_dot(row[:-1], direction) for direction in solution.directions),
        _dot(row[:-1], particular) + row[-1],
    )


def _certificate_rows(report: ConstitutiveIdentification, solution: CoefficientSolution, particular: Row) -> Rows:
    rows: list[Row] = []
    for _, conditions in report.sign_certificates:
        for condition in conditions:
            reduced = _reduce(condition.row, solution, particular)
            rows.append(reduced)
            if condition.requirement == "zero":
                rows.append(tuple(-value for value in reduced))
    return tuple(rows)


def _parameter_bound(  # noqa: PLR0913, PLR0917
    name: str, index: int, solution: CoefficientSolution, particular: Row, rows: Rows, max_rows: int
) -> CoefficientBound:
    # Introduce a new coordinate equal to the original coefficient, then
    # eliminate all free coordinates. Preserve the exact affine offset.
    direction = tuple(vector[index] for vector in solution.directions)
    if not any(direction):
        return CoefficientBound(name, particular[index], particular[index])
    relation = (*direction, Fraction(-1), particular[index])
    augmented = tuple((*row[:-1], Fraction(), row[-1]) for row in rows)
    projection = project_inequalities(
        (*augmented, relation, tuple(-value for value in relation)),
        variables=len(direction) + 1,
        keep=(len(direction),),
        max_rows=max_rows,
    )
    if projection.status != "feasible":
        return CoefficientBound(name, known=False)
    lower, upper = projected_interval(projection.rows)
    return CoefficientBound(name, lower, upper)


def assess_coefficient_region(
    report: ConstitutiveIdentification, *, max_rows: int = 512, preview: bool = False
) -> CoefficientRegion:
    """Analyse the reported certificate region without modifying the model.

    Substitute the exact affine equality solution into all sufficient sign
    constraints. Determine feasibility and project onto each original
    parameter. Unsupported properties are not incorporated. An empty
    certificate region does not establish physical inconsistency, and a
    unique certificate point does not establish physical uniqueness.
    """
    require_preview("mathematical_verification", enabled=preview)
    if max_rows < 1:
        msg = "Row budget must be positive."
        raise ValueError(msg)
    solution = report.equality_solution
    if solution is None:
        return CoefficientRegion("unknown", reason=report.reason or "No equality solution.")
    particular = solution.particular
    if particular is None:
        return CoefficientRegion("equality_inconsistent", solution.parameters)
    rows = _certificate_rows(report, solution, particular)
    feasibility = project_inequalities(rows, variables=len(solution.directions), max_rows=max_rows)
    if feasibility.status == "unknown":
        return CoefficientRegion("unknown", solution.parameters, reason=feasibility.reason)
    if feasibility.status == "infeasible":
        return CoefficientRegion("certificate_infeasible", solution.parameters)
    bounds = tuple(
        _parameter_bound(name, index, solution, particular, rows, max_rows)
        for index, name in enumerate(solution.parameters)
    )
    return CoefficientRegion("feasible", solution.parameters, bounds)
