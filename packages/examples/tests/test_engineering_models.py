"""Check correct models and detect dimensionally valid sign errors."""

from examples.engineering_models import (
    verify_elasticity,
    verify_resistor,
    verify_resistor_tangent,
    verify_shear,
    verify_thermal_link,
)


def test_correct_models() -> None:
    for verify in (verify_shear, verify_resistor, verify_thermal_link, verify_elasticity, verify_resistor_tangent):
        assert verify().all_proven


def test_incorrect_shear_has_validated_counterexample() -> None:
    result = verify_shear(incorrect=True).results[0]
    assert result.status == "disproven"
    assert result.counterexample is not None


def test_incorrect_balances_are_not_certified() -> None:
    assert not verify_resistor(incorrect=True).all_proven
    assert not verify_thermal_link(incorrect=True).all_proven


def test_incorrect_constitutive_coefficients_have_validated_counterexamples() -> None:
    for verify in (verify_elasticity, verify_resistor_tangent):
        [identity, *references] = verify(incorrect=True).results
        assert identity.status == "disproven"
        assert identity.counterexample is not None
        assert identity.counterexample.validation is not None
        assert identity.counterexample.validation.status == "violated"
        assert all(reference.status == "proven" for reference in references)
