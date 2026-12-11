"""Scoped theory binding does not turn assumptions into model facts."""

from bilt.core._mathematical_properties import NonNegative
from bilt.core._physical_theory import ApplicabilityCondition, CoordinateSign, PhysicalTheory
from bilt.core._port_declaration import PortDeclaration
from bilt.core._quantity_kind import QuantityKind
from bilt.core._theory_binding import bind_theory
from bilt.units.dimensions import ENERGY, MASS

MASS_KIND = QuantityKind("test.mass", MASS)
ENERGY_KIND = QuantityKind("test.energy", ENERGY)
THEORY = PhysicalTheory(
    "test",
    (NonNegative(ENERGY_KIND),),
    (ApplicabilityCondition("frame", "Shared inertial frame"),),
    (CoordinateSign(MASS_KIND, "nonnegative"),),
)
DECLARATIONS = {
    "weight": PortDeclaration(MASS, quantity_kind=MASS_KIND),
    "stored": PortDeclaration(ENERGY, quantity_kind=ENERGY_KIND),
    "other": PortDeclaration(MASS, quantity_kind=MASS_KIND),
}
SCOPE = frozenset({"weight", "stored"})


def test_scoped_binding_retains_assumptions() -> None:
    binding = bind_theory(
        THEORY, DECLARATIONS, scope=SCOPE, independent=frozenset({"weight"}), assertions={"frame": True}
    )
    assert binding.status == "applicable"
    assert binding.sign_assumptions == (("weight", "nonnegative"),)
    assert binding.properties[0].bound == NonNegative("stored")


def test_unknown_applicability_blocks_assumptions() -> None:
    binding = bind_theory(THEORY, DECLARATIONS, scope=SCOPE, independent=frozenset({"weight"}), assertions={})
    assert binding.status == "unknown"
    assert binding.sign_assumptions is None


def test_ambiguous_assumptions_never_guessed() -> None:
    binding = bind_theory(
        THEORY,
        DECLARATIONS,
        scope=frozenset(DECLARATIONS),
        independent=frozenset({"weight"}),
        assertions={"frame": True},
    )
    assert binding.status == "unknown"
    assert binding.assumptions[0].candidates == ("other", "weight")
    assert binding.sign_assumptions is None


def test_dependent_assumption_never_applied() -> None:
    binding = bind_theory(THEORY, DECLARATIONS, scope=SCOPE, independent=frozenset(), assertions={"frame": True})
    assert binding.status == "unknown"
    assert binding.sign_assumptions is None


def test_missing_property_remains_visible() -> None:
    binding = bind_theory(
        THEORY, DECLARATIONS, scope=frozenset({"weight"}), independent=frozenset({"weight"}), assertions={"frame": True}
    )
    assert binding.properties[0].status == "missing"
    assert binding.status == "applicable"
