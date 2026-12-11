"""Public property verification is explicitly opt-in and non-mutating."""

from typing import Annotated

import pytest

from bilt import Implementation, Interface, Quantity, equation, field, preview, system
from bilt.errors import BiltPreviewError
from bilt.units import joule, kilogram, metre, second
from bilt.units.dimensions import ENERGY, LENGTH, MASS, TIME
from bilt.verification import verify_properties
from bilt.verification.properties import Convexity, DifferentialIdentity, NonNegative

Mass = Annotated[Quantity, MASS]
Velocity = Annotated[Quantity, LENGTH / TIME]
Energy = Annotated[Quantity, ENERGY]
Momentum = Annotated[Quantity, MASS * LENGTH / TIME]


@system
class Particle(metaclass=Interface):
    m: Mass = field()
    v: Velocity = field()
    e: Energy = field()
    p: Momentum = field()


@equation
def energy(e: Energy, m: Mass, v: Velocity) -> bool:
    return e == m * v**2


@equation
def momentum(p: Momentum, m: Mass, v: Velocity) -> bool:
    return p == m * v


PROPERTIES = (DifferentialIdentity("e", "v", "p", ("m",)), NonNegative("e"), Convexity("e", ("v",), ("m",)))
BOUNDARY = frozenset({"m", "v"})


def test_preview_required() -> None:
    model = Implementation(Particle, [energy, momentum])
    with pytest.raises(BiltPreviewError, match="mathematical_verification"):
        verify_properties(model, PROPERTIES, independent=BOUNDARY)


def test_report_retains_independent_outcomes() -> None:
    model = Implementation(Particle, [energy, momentum])
    report = verify_properties(model, PROPERTIES, independent=BOUNDARY, assumptions={"m": "nonnegative"}, preview=True)
    assert tuple(result.status for result in report.results) == ("different", "proven", "proven")
    assert not report.all_proven
    assert report.assumptions == (("m", "nonnegative"),)
    assert report.results[0].source_equations == frozenset({"energy", "momentum"})
    with model:
        assert Particle(m=2.0 * kilogram, v=3.0 * metre / second).e == 18.0 * joule


def test_context_opt_in_and_empty_report() -> None:
    model = Implementation(Particle, [energy, momentum])
    with preview("mathematical_verification"):
        report = verify_properties(model, (NonNegative("e"),), independent=BOUNDARY, assumptions={"m": "nonnegative"})
        assert report.all_proven
        assert not verify_properties(model, (), independent=BOUNDARY).all_proven
