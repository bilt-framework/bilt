"""Exact weak inequality projection, including unbounded and empty regions."""

from fractions import Fraction

from bilt.symbolic._algebra._linear_inequalities import project_inequalities, projected_interval


def test_segment_projection() -> None:
    rows = (
        (Fraction(1), Fraction(1), Fraction(-1)),
        (Fraction(-1), Fraction(-1), Fraction(1)),
        (Fraction(1), Fraction(), Fraction()),
        (Fraction(), Fraction(1), Fraction()),
    )
    projection = project_inequalities(rows, variables=2, keep=(0,))
    assert projection.status == "feasible"
    assert projected_interval(projection.rows) == (Fraction(), Fraction(1))


def test_retained_infeasible_region() -> None:
    rows = ((Fraction(1), Fraction(-1)), (Fraction(-1), Fraction()))
    assert project_inequalities(rows, variables=1, keep=(0,)).status == "infeasible"


def test_unbounded_interval() -> None:
    projection = project_inequalities(((Fraction(1), Fraction(-2)),), variables=1, keep=(0,))
    assert projection.status == "feasible"
    assert projected_interval(projection.rows) == (Fraction(2), None)


def test_empty_system_is_feasible() -> None:
    assert project_inequalities((), variables=0).status == "feasible"


def test_elimination_budget() -> None:
    rows = (
        (Fraction(1), Fraction(1), Fraction()),
        (Fraction(2), Fraction(1), Fraction()),
        (Fraction(3), Fraction(1), Fraction()),
        (Fraction(1), Fraction(-1), Fraction()),
        (Fraction(2), Fraction(-1), Fraction()),
        (Fraction(3), Fraction(-1), Fraction()),
    )
    assert project_inequalities(rows, variables=2, max_rows=6).status == "unknown"
