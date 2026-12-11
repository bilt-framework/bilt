"""Physical theory templates apply only to their explicitly selected scope."""

from bilt import Interface, field, system
from bilt.core._mathematical_properties import DifferentialIdentity
from bilt.core._property_matching import match_property
from bilt.physics.mechanics import (
    ELASTIC_ENERGY,
    ELASTIC_FORCE,
    KINETIC_ENERGY,
    MASS_KIND,
    MOMENTUM,
    STIFFNESS,
    VELOCITY,
    Displacement,
    ElasticEnergy,
    ElasticForce,
    KineticEnergy,
    Mass,
    Momentum,
    Stiffness,
    Velocity,
    linear_elasticity,
    newtonian_mechanics,
)


@system
class Particle(metaclass=Interface):
    weight: Mass = field()
    speed: Velocity = field()
    stored: KineticEnergy = field()
    impulse: Momentum = field()


@system
class Spring(metaclass=Interface):
    extension: Displacement = field()
    stored: ElasticEnergy = field()
    applied: ElasticForce = field()
    stiffness: Stiffness = field()


def test_particle_semantic_annotations() -> None:
    declarations = Particle.__bilt_port_declarations__
    assert declarations["weight"].quantity_kind == MASS_KIND
    assert declarations["speed"].quantity_kind == VELOCITY
    assert declarations["stored"].quantity_kind == KINETIC_ENERGY
    assert declarations["impulse"].quantity_kind == MOMENTUM
    matches = tuple(
        match_property(property_, declarations, scope=frozenset(declarations))
        for property_ in newtonian_mechanics.properties
    )
    assert all(match.status == "matched" for match in matches)
    assert matches[0].bound == DifferentialIdentity("stored", "speed", "impulse", ("weight",))
    assert newtonian_mechanics.assumptions[0].quantity == MASS_KIND


def test_elastic_theory_has_separate_semantics() -> None:
    declarations = Spring.__bilt_port_declarations__
    assert declarations["stored"].quantity_kind == ELASTIC_ENERGY
    assert declarations["applied"].quantity_kind == ELASTIC_FORCE
    matches = tuple(
        match_property(property_, declarations, scope=frozenset(declarations))
        for property_ in linear_elasticity.properties
    )
    assert all(match.status == "matched" for match in matches)
    assert matches[0].bound == DifferentialIdentity("stored", "extension", "applied", ("stiffness",))
    assert linear_elasticity.assumptions[0].quantity == STIFFNESS
    assert (
        match_property(newtonian_mechanics.properties[0], declarations, scope=frozenset(declarations)).status
        == "missing"
    )
