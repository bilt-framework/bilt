"""Unified search keeps looking when a formal violation is not admissible."""

from fractions import Fraction

from bilt import Implementation, Interface, equation, field, system
from bilt.core._counterexample_search import search_counterexample
from bilt.core._mathematical_properties import Convexity, NonNegative
from bilt.core._property_verification import verify_bound_property
from bilt.physics.mechanics import KineticEnergy, Mass, Velocity


@system
class Particle(metaclass=Interface):
    m: Mass = field()
    v: Velocity = field()
    e: KineticEnergy = field()


@equation
def wrong_energy(e: KineticEnergy, m: Mass, v: Velocity) -> bool:
    return e == -0.5 * m * v**2


BOUNDARY = frozenset({"m", "v"})


def test_search_continues_after_noninterior_derivative_candidate() -> None:
    model = Implementation(Particle, [wrong_energy])
    verification = verify_bound_property(
        model,
        Convexity("e", ("v",), ("m",)),
        independent=BOUNDARY,
        assumptions={"m": "nonnegative", "v": "nonnegative"},
    )
    result = search_counterexample(model, verification, candidates={"m": (2,), "v": (0, 3)})
    assert result.status == "disproven"
    assert result.rejected == 1
    assert result.examined == len((0, 3))
    assert result.witness is not None
    assert dict(result.witness.coordinates)["v"] == Fraction(3)
    assert result.validation is not None
    assert result.validation.status == "violated"


def test_budget_does_not_promote_rejected_witness() -> None:
    model = Implementation(Particle, [wrong_energy])
    verification = verify_bound_property(
        model,
        Convexity("e", ("v",), ("m",)),
        independent=BOUNDARY,
        assumptions={"v": "nonnegative"},
    )
    result = search_counterexample(model, verification, candidates={"m": (2,), "v": (0, 3)}, max_points=1)
    assert result.status == "unknown"
    assert result.witness is None
    assert result.rejected == 1
    assert not result.exhausted


def test_point_violation_validated() -> None:
    model = Implementation(Particle, [wrong_energy])
    verification = verify_bound_property(
        model, NonNegative("e"), independent=BOUNDARY, assumptions={"m": "nonnegative"}
    )
    result = search_counterexample(model, verification, candidates={"m": (2,), "v": (3,)})
    assert result.status == "disproven"
    assert result.validation is not None
    assert result.validation.residual == Fraction(-9)


def test_exhausted_grid_remains_unknown() -> None:
    model = Implementation(Particle, [wrong_energy])
    verification = verify_bound_property(
        model, NonNegative("e"), independent=BOUNDARY, assumptions={"m": "nonnegative"}
    )
    result = search_counterexample(model, verification, candidates={"m": (2,), "v": (0,)})
    assert result.status == "unknown"
    assert result.exhausted
