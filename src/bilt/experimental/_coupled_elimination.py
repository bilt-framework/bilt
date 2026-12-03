"""Experimental exact local conservation elimination within scalar SCCs."""

import dataclasses
import math
import time
import typing
from fractions import Fraction

from bilt._backend._errors import BiltLinearSolveError
from bilt._backend._linear_solve import numpy_solve_linear
from bilt._backend._python import PYTHON_BACKEND
from bilt.core._structural_analysis._linear_block import BiltLinearBlockError, extract_linear_block
from bilt.symbolic._algebra._invariants import discover_polynomial_invariants
from bilt.symbolic._algebra._polynomial import Polynomial
from bilt.units._units import BASE_UNIT_SYSTEM

from ._evaluation import evaluate_scalar_product, lower_scalar_values
from ._homogeneous_invariants import _monomial_dimension
from ._invariant_evaluation import _evaluate_terms
from ._model_residuals import scalar_polynomial_residuals
from ._plan_conservation import _local_case

if typing.TYPE_CHECKING:
    from collections.abc import Collection, Mapping

    import numpy as np

    from bilt.core._structural_analysis._plan import PlanBlock
    from bilt.core._system._implementation import Implementation
    from bilt.symbolic._algebra._invariants import DiscoveredInvariant
    from bilt.symbolic._algebra._polynomial import Monomial
    from bilt.units import Dimension


_MAX_TERMS = 256
_MAX_DEGREE = 4
_MAX_EQUATIONS = 32


@dataclasses.dataclass(frozen=True, slots=True)
class BlockResidual:
    """Exact coherent residual of one source or substituted equation."""

    name: str
    dimension: Dimension
    polynomial: Polynomial


@dataclasses.dataclass(frozen=True, slots=True)
class BlockEliminationResult:
    """Reduced solve with full reconstruction and original equation checks."""

    values: dict[str, object]
    relative_errors: dict[str, float]
    assembly_seconds: float
    solve_seconds: float
    reconstruction_seconds: float
    validation_seconds: float


@dataclasses.dataclass(frozen=True, slots=True)
class BlockElimination:
    """One invertible row replacement followed by constant-pivot substitution."""

    unknowns: tuple[str, ...]
    inputs: frozenset[str]
    eliminated: str
    replaced_equation: str
    certificate: DiscoveredInvariant
    reconstruction: Polynomial
    original_rows: tuple[BlockResidual, ...]
    reduced_rows: tuple[BlockResidual, ...]
    _implementation: Implementation = dataclasses.field(repr=False, compare=False)

    @property
    def reduced_unknowns(self) -> tuple[str, ...]:
        return tuple(name for name in self.unknowns if name != self.eliminated)

    @property
    def original_nonzeros(self) -> int:
        """Number of structurally nonzero coefficient positions before elimination."""
        return _nonzeros(self.original_rows, self.unknowns)

    @property
    def reduced_nonzeros(self) -> int:
        """Number of structurally nonzero coefficient positions after elimination."""
        return _nonzeros(self.reduced_rows, self.reduced_unknowns)

    def evaluate_original(self, inputs: Mapping[str, object], *, rtol: float = 1e-9) -> BlockEliminationResult:
        """Control: same assembly and linear intrinsic without symbolic reduction."""
        return self._evaluate(inputs, reduced=False, rtol=rtol)

    def evaluate(self, inputs: Mapping[str, object], *, rtol: float = 1e-9) -> BlockEliminationResult:
        """Solve the reduced block with Bilt's linear intrinsic and verify original rows.

        The caller supplies the block's external values, not a new set of
        structural inputs to the model. This is a standalone experiment, not
        an alternative route installed in the production compiler.
        """
        return self._evaluate(inputs, reduced=True, rtol=rtol)

    def _evaluate(self, inputs: Mapping[str, object], *, reduced: bool, rtol: float) -> BlockEliminationResult:
        if set(inputs) != self.inputs:
            message = f"Expected block inputs {sorted(self.inputs)}."
            raise ValueError(message)
        if not math.isfinite(rtol) or rtol < 0:
            message = "Relative tolerance must be finite and nonnegative."
            raise ValueError(message)
        values = lower_scalar_values(self._implementation, "coupled elimination", dict(inputs))
        start = time.perf_counter()
        rows = self.reduced_rows if reduced else self.original_rows
        unknowns = self.reduced_unknowns if reduced else self.unknowns
        matrix, rhs = _assemble(rows, unknowns, values)
        assembly_seconds = time.perf_counter() - start
        start = time.perf_counter()
        solved = typing.cast("np.ndarray", numpy_solve_linear(matrix, rhs))
        solve_seconds = time.perf_counter() - start
        start = time.perf_counter()
        values.update((name, float(value)) for name, value in zip(unknowns, solved, strict=True))
        if reduced:
            values[self.eliminated] = _evaluate(self.reconstruction, values)
        reconstruction_seconds = time.perf_counter() - start
        start = time.perf_counter()
        errors = {
            row.name: _evaluate_terms(row.polynomial, row.dimension, values)[2] for row in self.original_rows
        }
        if any(error > rtol for error in errors.values()):
            message = "Conservation elimination failed original equation residual validation."
            raise BiltLinearSolveError(message)
        declarations = self._implementation._port_declarations  # noqa: SLF001
        outputs: dict[str, object] = {
            name: values[name] * BASE_UNIT_SYSTEM.coherent_unit(declarations[name].dimensionality)
            for name in self.unknowns
        }
        return BlockEliminationResult(
            outputs, errors, assembly_seconds, solve_seconds, reconstruction_seconds, time.perf_counter() - start
        )


@dataclasses.dataclass(frozen=True, slots=True)
class BlockEliminationDiscovery:
    """Candidates for accepted cyclic blocks and explicit unsupported reasons."""

    candidates: tuple[BlockElimination, ...]
    cyclic_blocks: int
    skipped_blocks: dict[tuple[str, ...], str]
    discovery_seconds: float


def _evaluate(polynomial: Polynomial, values: Mapping[str, float]) -> float:
    result = math.fsum(
        float(coefficient) * evaluate_scalar_product(term, values)
        for term, coefficient in polynomial.coefficients.items()
    )
    if not math.isfinite(result):
        message = "Non-finite conservation elimination value."
        raise BiltLinearSolveError(message)
    return result


def _nonzeros(rows: tuple[BlockResidual, ...], unknowns: tuple[str, ...]) -> int:
    columns = frozenset(unknowns)
    return sum(len({name for term in row.polynomial.coefficients for name in term if name in columns}) for row in rows)


def _assemble(
    rows: tuple[BlockResidual, ...], unknowns: tuple[str, ...], values: Mapping[str, float]
) -> tuple[list[list[float]], list[float]]:
    """Assemble only the reduced affine system from its exact monomials."""
    matrix: list[list[float]] = []
    rhs: list[float] = []
    columns = frozenset(unknowns)
    for row in rows:
        coefficients: dict[str, list[float]] = {name: [] for name in unknowns}
        constants: list[float] = []
        for term, coefficient in row.polynomial.coefficients.items():
            dependent = tuple(name for name in term if name in columns)
            external = tuple(name for name in term if name not in columns)
            contribution = float(coefficient) * evaluate_scalar_product(external, values)
            if len(dependent) > 1:
                message = "Reduced equation is not affine in the remaining unknowns."
                raise BiltLinearBlockError(message)
            if dependent:
                coefficients[dependent[0]].append(contribution)
            else:
                constants.append(contribution)
        matrix.append([math.fsum(coefficients[name]) for name in unknowns])
        rhs.append(-math.fsum(constants))
    return matrix, rhs


def _substitute(polynomial: Polynomial, pivot: str, replacement: Polynomial) -> Polynomial:
    """Substitute an exact affine singleton identity without dividing by an input."""
    terms: dict[Monomial, Fraction] = {}
    for term, coefficient in polynomial.coefficients.items():
        if pivot not in term:
            terms[term] = terms.get(term, Fraction()) + coefficient
            continue
        if term.count(pivot) != 1:
            message = "Pivot is not affine in an original row."
            raise BiltLinearBlockError(message)
        external = tuple(name for name in term if name != pivot)
        for factor, weight in replacement.coefficients.items():
            key = tuple(sorted((*external, *factor)))
            terms[key] = terms.get(key, Fraction()) + coefficient * weight
            if len(terms) > _MAX_TERMS or len(key) > _MAX_DEGREE:
                message = "Conservation substitution exceeded its polynomial budget."
                raise BiltLinearBlockError(message)
    result = Polynomial(terms)
    if len(result.coefficients) > _MAX_TERMS or result.degree > _MAX_DEGREE:
        message = "Conservation substitution exceeded its polynomial budget."
        raise BiltLinearBlockError(message)
    return result


def _block_rows(implementation: Implementation, block: PlanBlock) -> tuple[BlockResidual, ...]:
    # Reuse the ordinary affine extraction to reject nonlinear/operator blocks.
    linear = extract_linear_block(block)
    names = frozenset(step.operation.__bilt_name__ for step in linear.row_steps)
    groups, _ = scalar_polynomial_residuals(implementation, equations=names)
    dimensions = {
        name: declaration.dimensionality
        for name, declaration in implementation._port_declarations.items()  # noqa: SLF001
    }
    rows = tuple(
        BlockResidual(name, dimension, poly)
        for dimension, equations in groups.items()
        for name, poly in equations
        if all(_monomial_dimension(term, dimensions) == dimension for term in poly.coefficients)
    )
    if len(rows) != len(names) or len(rows) > _MAX_EQUATIONS:
        message = "Block exceeds the budget or contains unsupported or dimensionally incompatible residuals."
        raise BiltLinearBlockError(message)
    return tuple(sorted(rows, key=lambda row: row.name))


def _identity_candidates(rows: tuple[BlockResidual, ...]) -> tuple[DiscoveredInvariant, ...]:
    groups: dict[Dimension, list[tuple[str, Polynomial]]] = {}
    for row in rows:
        groups.setdefault(row.dimension, []).append((row.name, row.polynomial))
    result: list[DiscoveredInvariant] = []
    for dimension, equations in groups.items():
        if dimension.is_dimensionless:
            continue
        allowed = frozenset(term for _, poly in equations for term in poly.coefficients if len(term) == 1)
        result.extend(
            identity
            for identity in discover_polynomial_invariants(equations, allowed)
            if len(identity.source_coefficients) > 1
        )
    return tuple(result)


def _candidate(
    implementation: Implementation,
    block: PlanBlock,
    rows: tuple[BlockResidual, ...],
    identity: DiscoveredInvariant,
    pivot: str,
) -> BlockElimination:
    """Replace one source with a certified linear combination, then eliminate its pivot."""
    coefficients = identity.residual.coefficients
    replacement = Polynomial(
        {term: -value / coefficients[(pivot,)] for term, value in coefficients.items() if term != (pivot,)}
    )
    # Any nonzero weight makes the row replacement invertible over the rationals.
    # Select one deterministically; do not introduce another independent equation.
    replaced = min(identity.source_coefficients)
    reduced = tuple(
        dataclasses.replace(row, polynomial=_substitute(row.polynomial, pivot, replacement))
        for row in rows
        if row.name != replaced
    )
    return BlockElimination(
        tuple(sorted(block.outputs)),
        block.inputs,
        pivot,
        replaced,
        identity,
        replacement,
        rows,
        reduced,
        implementation,
    )


def discover_coupled_eliminations(
    implementation: Implementation, input_ports: Collection[str], output: str
) -> BlockEliminationDiscovery:
    """Use ordinary SCC analysis, then search exact homogeneous identities locally.

    Restrict to accepted local scalar affine blocks and constant singleton
    pivots. No global invariant discovery, new matching, or change to the
    production solver. A candidate may increase fill-in; no speed claim is
    made. All original unknowns are reconstructed; singular reduced systems
    are rejected by the existing linear solver.
    """
    plan, _ = _local_case(implementation, input_ports, (output,), PYTHON_BACKEND)
    start = time.perf_counter()
    blocks = tuple(block for block in plan.blocks if block.is_cyclic)
    candidates: list[BlockElimination] = []
    skipped: dict[tuple[str, ...], str] = {}
    for block in blocks:
        names = tuple(sorted(block.outputs))
        try:
            rows = _block_rows(implementation, block)
            found = [
                _candidate(implementation, block, rows, identity, pivot)
                for identity in _identity_candidates(rows)
                for pivot in names
                if (pivot,) in identity.residual.coefficients
            ]
        except BiltLinearBlockError as error:
            skipped[names] = str(error)
            continue
        if not found:
            skipped[names] = "No multi-equation homogeneous singleton identity with a constant pivot."
        candidates.extend(found)
    return BlockEliminationDiscovery(tuple(candidates), len(blocks), skipped, time.perf_counter() - start)
