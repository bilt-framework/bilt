"""Independent, rod-specific checker for assembly and discrete solution accuracy.

The reference equations are deliberately not evaluated by the Bilt compiler.
All error bounds refer to the unit-length, unit-rigidity, unit-load rod.
"""

import dataclasses
import typing
from fractions import Fraction

import numpy as np

from bilt import PYTHON_BACKEND
from bilt.verification import capture_coordinate_assemblies, capture_linear_solves
from examples.elastic_rod import elastic_rod, fixed_end_rod
from examples.elastic_rod_verification import element_model, end_force_model, verify_element, verify_end_forces

if typing.TYPE_CHECKING:
    from bilt.verification import CoordinateAssembly, LinearSolveReport, PropertyReport

type Coordinate = tuple[str, tuple[int, ...]]
type Row = tuple[int, tuple[int, ...]]


def _grid_size(elements: int) -> None:
    # Dyadic spacing makes the specified rational load exactly representable.
    minimum_elements = 2
    if elements < minimum_elements or elements & (elements - 1):
        msg = "The certificate demonstrator requires a power-of-two element count of at least two."
        raise ValueError(msg)


def _coordinate(name: str, index: int) -> Coordinate:
    return name, (index,)


def reference_rows(elements: int) -> dict[Row, dict[Coordinate, int]]:
    """Expand the three rod relationships to exact scalar affine coefficients.

    Rows follow compatibility, constitutive, equilibrium in elastic_rod().
    All full-system right-hand sides are zero before boundary elimination.
    """
    _grid_size(elements)
    rows: dict[Row, dict[Coordinate, int]] = {}
    for i in range(elements):
        rows[0, (i,)] = {
            _coordinate("extension", i): 1,
            _coordinate("displacement", i): 1,
            _coordinate("displacement", i + 1): -1,
        }
        rows[1, (i,)] = {_coordinate("force", i): 1, _coordinate("extension", i): -elements}
    for i in range(elements + 1):
        row = {_coordinate("load", i): 1}
        if i:
            row[_coordinate("force", i - 1)] = -1
        if i < elements:
            row[_coordinate("force", i)] = 1
        rows[2, (i,)] = row
    return rows


def check_rod_assembly(assembly: CoordinateAssembly, elements: int) -> bool:
    """Compare every full matrix entry, RHS and prescribed coordinate exactly.

    This is a translation check for the concrete rod/grid against an
    independently specified affine expansion, not a general tensor IR proof.
    """
    rows = reference_rows(elements)
    columns = tuple((column.name, column.indices) for column in assembly.columns)
    actual_rows = tuple((row.equation, row.indices) for row in assembly.rows)
    expected_columns = {column for row in rows.values() for column in row}
    prescribed = {
        _coordinate("displacement", 0): 0.0,
        _coordinate("displacement", elements): 0.0,
        **{_coordinate("load", i): 1.0 / elements for i in range(1, elements)},
    }
    actual_prescribed = {(coordinate.name, coordinate.indices): value for coordinate, value in assembly.prescribed}
    if (
        len(columns) != len(expected_columns)
        or set(columns) != expected_columns
        or len(actual_rows) != len(rows)
        or set(actual_rows) != rows.keys()
        or actual_prescribed != prescribed
        or len(assembly.prescribed) != len(prescribed)
    ):
        return False
    expected = np.array([[rows[row].get(column, 0) for column in columns] for row in actual_rows])
    return bool(np.array_equal(assembly.matrix, expected) and np.array_equal(assembly.rhs, np.zeros(len(rows))))


@dataclasses.dataclass(frozen=True, slots=True)
class RodErrorCertificate:
    """Exact rational upper bounds on absolute infinity-norm errors in SI units."""

    elements: int
    reduced_residual: Fraction
    displacement_error: Fraction
    extension_error: Fraction
    force_error: Fraction
    load_error: Fraction
    continuum_interpolation_error: Fraction

    @property
    def continuum_displacement_error(self) -> Fraction:
        """Bound the piecewise-linear reconstruction against the exact continuum rod."""
        return self.displacement_error + self.continuum_interpolation_error


def _rational_values(values: np.ndarray, size: int) -> tuple[Fraction, ...]:
    array = np.asarray(values)
    max_itemsize = 8
    if array.shape != (size,) or array.dtype.kind != "f" or array.dtype.itemsize > max_itemsize:
        msg = "Expected a real floating-point vector of the specified size, at most binary64."
        raise ValueError(msg)
    if not np.isfinite(array).all():
        msg = "Certificate candidates must be finite."
        raise ValueError(msg)
    return tuple(Fraction(float(value)) for value in array)


def certify_rod_solution(
    elements: int,
    *,
    displacement: np.ndarray,
    extension: np.ndarray,
    force: np.ndarray,
    load: np.ndarray,
) -> RodErrorCertificate:
    """Check candidate outputs against the exact constrained reference problem.

    The fixed ends remove the nullspace. For K = n * tridiag(-1, 2, -1),
    its inverse is nonnegative and the maximum row sum is
    floor(n/2) * ceil(n/2) / (2*n). Multiply this by the exact reduced
    residual norm to bound nodal displacement error. Propagate that bound
    through the original compatibility, constitutive and equilibrium laws.
    Fraction conversion preserves the exact represented binary values.
    """
    _grid_size(elements)
    n = elements
    u = _rational_values(displacement, n + 1)
    e = _rational_values(extension, n)
    f = _rational_values(force, n)
    p = _rational_values(load, n + 1)
    h = Fraction(1, n)
    if u[0] != 0 or u[-1] != 0 or any(value != h for value in p[1:-1]):
        msg = "Candidate violates the prescribed boundary conditions or nodal loads."
        raise ValueError(msg)
    residual = max(abs(h - n * (2 * u[i] - u[i - 1] - u[i + 1])) for i in range(1, n))
    inverse_norm = Fraction((n // 2) * (n - n // 2), 2 * n)
    u_error = inverse_norm * residual
    e_defect = max(abs(e[i] - (u[i + 1] - u[i])) for i in range(n))
    e_error = e_defect + 2 * u_error
    f_defect = max(abs(f[i] - n * e[i]) for i in range(n))
    f_error = f_defect + n * e_error
    padded = (Fraction(0), *f, Fraction(0))
    p_defect = max(abs(p[i] - (padded[i] - padded[i + 1])) for i in range(n + 1))
    p_error = p_defect + 2 * f_error
    return RodErrorCertificate(n, residual, u_error, e_error, f_error, p_error, Fraction(1, 8 * n * n))


@dataclasses.dataclass(frozen=True, slots=True)
class RodVerification:
    """Evidence for the five stages; a failed assembly is never called proven."""

    material: PropertyReport
    balance: PropertyReport
    assembly_matches: tuple[bool, ...]
    numerical_solves: tuple[LinearSolveReport, ...]
    certificate: RodErrorCertificate


def verify_fixed_end_rod(elements: int) -> RodVerification:
    """Run all five stages using actual Bilt Python-backend coordinate solves."""
    _grid_size(elements)
    material = verify_element(element_model())
    balance = verify_end_forces(end_force_model())
    if not material.all_proven or not balance.all_proven:
        msg = "Local mathematical verification did not succeed."
        raise ValueError(msg)
    with (
        PYTHON_BACKEND,
        elastic_rod(),
        capture_coordinate_assemblies(preview=True) as assemblies,
        capture_linear_solves(preview=True) as solves,
    ):
        rod = fixed_end_rod(elements)
        displacement, extension, force, load = (
            np.asarray(rod.displacement.values),
            np.asarray(rod.extension.values),
            np.asarray(rod.force.values),
            np.asarray(rod.load.values),
        )
    matches = tuple(check_rod_assembly(assembly, elements) for assembly in assemblies)
    if not matches or not all(matches) or not solves:
        msg = "Missing or inconsistent coordinate assembly/solve evidence."
        raise ValueError(msg)
    certificate = certify_rod_solution(elements, displacement=displacement, extension=extension, force=force, load=load)
    return RodVerification(material, balance, matches, tuple(solves), certificate)
