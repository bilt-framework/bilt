"""Verify local properties of the rod's constitutive law and scalar end balance."""

from examples.elastic_rod_verification import (
    ELEMENT_BOUNDARY,
    ELEMENT_PROPERTIES,
    element_model,
    end_force_model,
    negative_energy_model,
    reversed_force_model,
    verify_element,
    verify_end_forces,
)

from bilt.verification import verify_properties


def test_actual_rod_constitutive_law_is_verified() -> None:
    report = verify_element(element_model())
    assert report.all_proven
    assert len(report.results) == len(ELEMENT_PROPERTIES)
    assert report.results[0].source_equations == frozenset({"elastic_energy", "constitutive"})
    assert report.assumptions == (("stiffness", "nonnegative"),)


def test_wrong_force_is_dimensionally_valid_but_formally_different() -> None:
    report = verify_element(reversed_force_model())
    assert tuple(result.status for result in report.results) == ("different", "proven", "proven", "proven", "unknown")
    assert not report.all_proven


def test_negative_energy_is_not_certified() -> None:
    report = verify_element(negative_energy_model())
    assert tuple(result.status for result in report.results) == ("different", "unknown", "unknown", "proven", "proven")
    assert not report.all_proven


def test_stiffness_assumption_is_required_for_sign_certificates() -> None:
    report = verify_properties(element_model(), ELEMENT_PROPERTIES, independent=ELEMENT_BOUNDARY, preview=True)
    assert tuple(result.status for result in report.results) == ("proven", "unknown", "unknown", "proven", "unknown")
    assert not report.all_proven


def test_scalar_end_force_conservation_has_an_exact_certificate() -> None:
    report = verify_end_forces(end_force_model())
    assert report.all_proven
    assert report.results[0].source_equations == frozenset({"left_contribution", "right_contribution"})
    bad = verify_end_forces(end_force_model(wrong_sign=True))
    assert bad.results[0].status == "unknown"
    assert not bad.all_proven
