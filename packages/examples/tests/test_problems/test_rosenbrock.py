"""Rosenbrock's function: evaluating it, and minimizing it from the standard start.

Expected values are exact. With a = 1 and b = 100, at the standard start (-1.2, 1):
(1 + 1.2)^2 + 100 (1 - 1.44)^2 = 4.84 + 19.36 = 24.2. Both squares vanish only at
x = a and y = x^2, so the minimum is 0 at (1, 1).

The same model serves both: minimizing changes only the request. The model itself is
valid Bilt today, but `examples.test_problems` also holds problems written with proposed
APIs, so importing it raises `ProposalNotImplementedError`. Each test imports it locally,
so that the error marks that test as an expected failure instead of stopping collection.
"""

import pytest
from bilt_proposals import ContinuousUnknown, Minimize, ProposalNotImplementedError

from bilt.errors import BiltAnalysisError


@pytest.mark.xfail(raises=ProposalNotImplementedError, reason="examples.test_problems uses proposed APIs")
def test_evaluates_at_the_standard_start() -> None:
    from examples.test_problems import Rosenbrock, two_dimensional_rosenbrock  # noqa: PLC0415

    function = Rosenbrock(x=-1.2, y=1.0, a=1.0, b=100.0)

    with two_dimensional_rosenbrock:
        assert function.value == pytest.approx(24.2)


@pytest.mark.xfail(raises=ProposalNotImplementedError, reason="ContinuousUnknown and Minimize are proposed")
def test_minimizes_from_the_standard_start() -> None:
    from examples.test_problems import Rosenbrock, two_dimensional_rosenbrock  # noqa: PLC0415

    problem = Rosenbrock(
        x=ContinuousUnknown(guess=-1.2),
        y=ContinuousUnknown(guess=1.0),
        a=1.0,
        b=100.0,
        value=Minimize(),
    )

    with two_dimensional_rosenbrock:
        assert problem.x == pytest.approx(1.0)
        assert problem.y == pytest.approx(1.0)
        assert problem.value == pytest.approx(0.0, abs=1e-12)


@pytest.mark.xfail(raises=ProposalNotImplementedError, reason="ContinuousUnknown and Minimize are proposed")
def test_an_unmarked_port_is_not_a_decision_variable() -> None:
    """`y` is left out rather than marked, so the equations must determine it, and can't."""
    from examples.test_problems import Rosenbrock, two_dimensional_rosenbrock  # noqa: PLC0415

    problem = Rosenbrock(
        x=ContinuousUnknown(guess=-1.2),
        a=1.0,
        b=100.0,
        value=Minimize(),
    )

    with two_dimensional_rosenbrock, pytest.raises(BiltAnalysisError, match="'y'"):
        _ = problem.x
