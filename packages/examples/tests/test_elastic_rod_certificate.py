"""End-to-end and adversarial verification of the fixed-end rod."""

import dataclasses
from fractions import Fraction

import numpy as np
import pytest
from examples.elastic_rod import elastic_rod, fixed_end_rod
from examples.elastic_rod_certificate import certify_rod_solution, check_rod_assembly, verify_fixed_end_rod

from bilt import PYTHON_BACKEND
from bilt.verification import capture_coordinate_assemblies


@pytest.mark.parametrize("elements", (4, 16))
def test_five_stage_rod_verification(elements: int) -> None:
    report = verify_fixed_end_rod(elements)
    assert report.material.all_proven
    assert report.balance.all_proven
    assert report.assembly_matches
    assert all(report.assembly_matches)
    assert report.numerical_solves
    tolerance = 1e-12
    for solve in report.numerical_solves:
        for system in solve.systems:
            assert system.backward_error_inf < tolerance
    assert report.certificate.displacement_error < Fraction(1, 10**10)
    assert report.certificate.force_error < Fraction(1, 10**8)
    assert report.certificate.continuum_interpolation_error == Fraction(1, 8 * elements**2)


def test_assembly_checker_rejects_wrong_coefficient_and_rhs() -> None:
    with PYTHON_BACKEND, elastic_rod(), capture_coordinate_assemblies(preview=True) as assemblies:
        rod = fixed_end_rod(4)
        _ = rod.displacement
    assert assemblies
    snapshot = assemblies[0]
    assert check_rod_assembly(snapshot, 4)
    matrix = snapshot.matrix.copy()
    matrix[0, 0] += 1
    assert not check_rod_assembly(dataclasses.replace(snapshot, matrix=matrix), 4)
    rhs = snapshot.rhs.copy()
    rhs[0] += 1
    assert not check_rod_assembly(dataclasses.replace(snapshot, rhs=rhs), 4)
    assert not check_rod_assembly(dataclasses.replace(snapshot, prescribed=()), 4)


def test_exact_certificate_bounds_deliberately_inaccurate_candidate() -> None:
    elements = 4
    positions = np.linspace(0.0, 1.0, elements + 1)
    exact = positions * (1.0 - positions) / 2.0
    displacement = exact.copy()
    displacement[2] += 0.125
    extension = np.diff(displacement)
    force = elements * extension
    load = np.concatenate((-force[:1], force[:-1] - force[1:], force[-1:]))
    load[1:-1] = 1.0 / elements
    certificate = certify_rod_solution(elements, displacement=displacement, extension=extension, force=force, load=load)
    assert certificate.displacement_error >= Fraction(1, 8)
    assert certificate.force_error >= max(abs(Fraction(float(value))) for value in force - elements * np.diff(exact))
    exact_load = np.array([-0.375, 0.25, 0.25, 0.25, -0.375])
    assert certificate.load_error >= max(abs(Fraction(float(value))) for value in load - exact_load)


def test_certificate_rejects_wrong_boundary() -> None:
    with pytest.raises(ValueError, match="prescribed boundary"):
        certify_rod_solution(
            2,
            displacement=np.array([1.0, 0.125, 0.0]),
            extension=np.zeros(2),
            force=np.zeros(2),
            load=np.array([0.0, 0.5, 0.0]),
        )
