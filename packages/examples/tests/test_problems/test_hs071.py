"""Hock and Schittkowski's problem 71, minimized from its standard start (1, 5, 5, 1).

The reference solution is Hock and Schittkowski's (1981), as reproduced in IPOPT's
documentation: x* = (1.00000, 4.74300, 3.82115, 1.37941) and objective 17.0140173. It
has no closed form, so the tests compare to the published figures at their precision.
At the optimum the product and sum-of-squares constraints and the lower bound on x1 are
active: 1 x 4.74300 x 3.82115 x 1.37941 = 25.0000.

`examples.test_problems._hs071` uses proposed APIs (inequalities), so importing it
raises `ProposalNotImplementedError`. Each test imports it locally, so that the error
marks that test as an expected failure instead of stopping collection.
"""

import pytest
from bilt_proposals import ContinuousUnknown, Minimize, ProposalNotImplementedError


@pytest.mark.xfail(
    raises=ProposalNotImplementedError, reason="inequalities, ContinuousUnknown and Minimize are proposed"
)
def test_minimizes_from_the_standard_start() -> None:
    from examples.test_problems import HS071, constrained_hs071  # noqa: PLC0415

    problem = HS071(
        x1=ContinuousUnknown(guess=1.0),
        x2=ContinuousUnknown(guess=5.0),
        x3=ContinuousUnknown(guess=5.0),
        x4=ContinuousUnknown(guess=1.0),
        objective=Minimize(),
    )

    with constrained_hs071:
        assert problem.objective == pytest.approx(17.0140173, rel=1e-8)
        assert problem.x1 == pytest.approx(1.00000, abs=1e-5)
        assert problem.x2 == pytest.approx(4.74300, abs=1e-5)
        assert problem.x3 == pytest.approx(3.82115, abs=1e-5)
        assert problem.x4 == pytest.approx(1.37941, abs=1e-5)
