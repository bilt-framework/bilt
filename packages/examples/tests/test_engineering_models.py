"""Check correct models and detect dimensionally valid sign errors."""

from examples.engineering_models import verify_resistor, verify_shear, verify_thermal_link


def test_correct_models() -> None:
    for verify in (verify_shear, verify_resistor, verify_thermal_link):
        assert verify().all_proven


def test_incorrect_shear_has_validated_counterexample() -> None:
    result = verify_shear(incorrect=True).results[0]
    assert result.status == "disproven"
    assert result.counterexample is not None


def test_incorrect_balances_are_not_certified() -> None:
    assert not verify_resistor(incorrect=True).all_proven
    assert not verify_thermal_link(incorrect=True).all_proven
