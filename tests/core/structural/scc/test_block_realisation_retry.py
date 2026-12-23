import typing

import numpy as np
import pytest

from bilt import (
    Implementation,
    Interface,
    Quantity,
    QuantityTensor,
    axis,
    equation,
    field,
    system,
    tensor,
    transform,
)
from bilt._backend._case import BackendCase
from bilt._backend._errors import BiltUnsupportedNodeError
from bilt._backend._python._backend import PYTHON_BACKEND
from bilt.core._errors import BiltEquationDomainRequirementError
from bilt.core._evaluation_context import EvaluationContext
from bilt.core._evaluation_request import EvaluationRequest
from bilt.core._structural_analysis import _realize as realization
from bilt.core._structural_analysis._causalization_block_solver import _backend as solver
from bilt.core._structural_analysis._causalization_block_solver._errors import BiltExecutionPlanError
from bilt.core._structural_analysis._linear_block import BiltLinearBlockError
from bilt.core._structural_analysis._linear_domains import equation_domain_hints
from bilt.core._structural_analysis._plan import AnalysisPlan, PlanBlock, PlanStep
from bilt.core._structural_analysis._qualified_block import (
    QualifiedBlock,
    QualifiedEquation,
    QualifiedPlan,
    QualifiedStep,
)
from bilt.core._structural_analysis._realize import BlockRealizationFailure, BlockRealizationKey, realize_plan
from bilt.core._structural_analysis._realize_qualified import (
    QualifiedFailureKey,
    QualifiedRealizationFailure,
    realize_qualified_plan,
)
from bilt.core._tensors._errors import BiltSymbolicLoweringError, BiltTensorDomainError
from bilt.symbolic._axes import Axis
from bilt.symbolic._domains import Domain
from bilt.units import kilogram
from bilt.units.dimensions import MASS

if typing.TYPE_CHECKING:
    import ast
    import collections.abc

    from bilt._backend import BackendCallable
    from bilt.core._structural_analysis._causalization_block_solver._full_incidence_graph import FullIncidenceGraph
    from bilt.core._structural_analysis._causalization_block_solver._matching import LocalCandidate
    from bilt.core._structural_analysis._causalization_block_solver._search import SessionCandidates
    from bilt.core._structural_analysis._realize import RealizationFailure


@equation
def total(x: float, y: float, p: float) -> bool:
    return x + y == p


@equation
def difference(x: float, y: float, q: float) -> bool:
    return x - y == q


def _request() -> EvaluationRequest:
    return EvaluationRequest(output="x", input_domains=dict.fromkeys({"p", "q"}, Domain.scalar()))


def _plan(*, swapped: bool = False, domain: Domain | None = None) -> AnalysisPlan:
    operations = (difference, total) if swapped else (total, difference)
    block = PlanBlock(
        steps=tuple(
            PlanStep(operation=operation, output=output)
            for operation, output in zip(operations, ("x", "y"), strict=True)
        ),
        is_cyclic=True,
    )
    request = _request()
    if domain is not None:
        request = EvaluationRequest(output="x", input_domains={"p": domain, "q": Domain.scalar()})
    return AnalysisPlan(request=request, blocks=(block,))


def test_rejected_block_retries_another_matching_without_blacklisting_steps(monkeypatch: pytest.MonkeyPatch) -> None:
    original = PYTHON_BACKEND.transpile_linear_solve
    attempts = []

    def compile_solve(function: ast.FunctionDef) -> BackendCallable:
        attempts.append(function)
        if len(attempts) == 1:
            message = "first block formulation refused"
            raise BiltUnsupportedNodeError(message)
        return original(function)

    monkeypatch.setattr(PYTHON_BACKEND, "transpile_linear_solve", compile_solve)
    analyser = solver.CausalizationStructuralAnalyzer([total, difference], PYTHON_BACKEND)
    with EvaluationContext():
        case = analyser.analyse(_request())
    assert PYTHON_BACKEND.chain_case(case).callable(p=10.0, q=2.0) == pytest.approx(6.0)
    expected_attempts = 2
    assert len(attempts) == expected_attempts
    assert not analyser._failures  # noqa: SLF001 - block rejection must not become a step exclusion


def test_all_block_rejections_terminate_and_do_not_survive_the_request(monkeypatch: pytest.MonkeyPatch) -> None:
    attempts = []
    error = BiltUnsupportedNodeError("all block formulations refused")

    def refuse(function: ast.FunctionDef) -> typing.Never:
        attempts.append(function)
        raise error

    monkeypatch.setattr(PYTHON_BACKEND, "transpile_linear_solve", refuse)
    analyser = solver.CausalizationStructuralAnalyzer([total, difference], PYTHON_BACKEND)
    with EvaluationContext():
        for request_number in (1, 2):
            with pytest.raises(BiltExecutionPlanError, match="all block formulations refused") as raised:
                analyser.analyse(_request())
            assert isinstance(raised.value.__cause__, BiltLinearBlockError)
            assert raised.value.__cause__.__cause__ is error
            expected_attempts_per_request = 2
            assert len(attempts) == expected_attempts_per_request * request_number
            assert not analyser._failures  # noqa: SLF001


def test_duplicate_block_attempts_reuse_rejection_but_other_matchings_remain_available(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    original = PYTHON_BACKEND.transpile_linear_solve
    attempts = []

    def compile_solve(function: ast.FunctionDef) -> BackendCallable:
        attempts.append(function)
        if len(attempts) == 1:
            message = "block refused"
            raise BiltUnsupportedNodeError(message)
        return original(function)

    monkeypatch.setattr(PYTHON_BACKEND, "transpile_linear_solve", compile_solve)
    failures: dict[BlockRealizationKey, BlockRealizationFailure] = {}
    with EvaluationContext():
        rejected = realize_plan(_plan(), PYTHON_BACKEND, block_failures=failures)
        repeated = realize_plan(_plan(), PYTHON_BACKEND, block_failures=failures)
        accepted = realize_plan(_plan(swapped=True), PYTHON_BACKEND, block_failures=failures)
    assert isinstance(rejected, BlockRealizationFailure)
    assert repeated is rejected
    assert isinstance(accepted, BackendCase)
    expected_attempts = 2
    assert len(attempts) == expected_attempts
    assert PYTHON_BACKEND.chain_case(accepted).callable(p=10.0, q=2.0) == pytest.approx(6.0)


def test_qualified_rejection_preserves_formulation_and_reuses_inferred_domains(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    @transform
    def p(raw: float) -> float:
        return raw * 2

    @transform
    def answer(x: float, y: float) -> float:
        return x - y

    path = ("inner",)
    block = QualifiedBlock(
        (QualifiedEquation(total, path), QualifiedEquation(difference, path)), ("inner.x", "inner.y")
    )
    request = EvaluationRequest(
        output="inner.answer", input_domains=dict.fromkeys(("inner.raw", "inner.q"), Domain.scalar())
    )
    plan = QualifiedPlan(
        request, (QualifiedStep(p, path, "inner.p"), block, QualifiedStep(answer, path, "inner.answer"))
    )
    original = PYTHON_BACKEND.transpile_linear_solve
    attempts = []
    error = BiltUnsupportedNodeError("qualified solve refused")

    def compile_solve(function: ast.FunctionDef) -> BackendCallable:
        attempts.append(function)
        if len(attempts) == 1:
            raise error
        return original(function)

    monkeypatch.setattr(PYTHON_BACKEND, "transpile_linear_solve", compile_solve)
    failures: dict[QualifiedFailureKey, QualifiedRealizationFailure] = {}
    with EvaluationContext():
        rejected = realize_qualified_plan(plan, PYTHON_BACKEND, failures)
        repeated = realize_qualified_plan(plan, PYTHON_BACKEND, failures)
        accepted = realize_qualified_plan(plan, PYTHON_BACKEND, {})
    assert isinstance(rejected, QualifiedRealizationFailure)
    assert rejected.failed is block
    assert "Qualified block from [inner.total, inner.difference] was rejected" in str(rejected.cause)
    assert rejected.cause.__cause__ is not None
    assert rejected.cause.__cause__.__cause__ is error
    assert repeated is rejected
    expected_attempts = 2
    assert len(attempts) == expected_attempts
    assert isinstance(accepted, BackendCase)
    assert tuple(output.port for output in accepted.outputs) == ("inner.p", "inner.x", "inner.y", "inner.answer")
    assert all(output.domain == Domain.scalar() for output in accepted.outputs)
    assert PYTHON_BACKEND.chain_case(accepted).callable(inner__raw=5.0, inner__q=2.0) == pytest.approx(2.0)


def test_block_rejection_is_specific_to_its_incoming_domains() -> None:
    failures: dict[BlockRealizationKey, BlockRealizationFailure] = {}
    with EvaluationContext():
        rejected = realize_plan(_plan(domain=Domain((Axis("axis"),))), PYTHON_BACKEND, block_failures=failures)
        accepted = realize_plan(_plan(), PYTHON_BACKEND, block_failures=failures)
    assert isinstance(rejected, BlockRealizationFailure)
    assert "must be registered" in str(rejected.cause)
    assert isinstance(accepted, BackendCase)
    assert PYTHON_BACKEND.chain_case(accepted).callable(p=10.0, q=2.0) == pytest.approx(6.0)


@pytest.mark.parametrize("error_type", (BiltSymbolicLoweringError, BiltTensorDomainError))
def test_lowering_failure_reports_the_entire_block_and_preserves_its_cause(
    monkeypatch: pytest.MonkeyPatch, error_type: type[Exception]
) -> None:
    error = error_type("unsupported block lowering")

    def refuse(*_: object, **__: object) -> typing.Never:
        raise error

    monkeypatch.setattr(realization, "realize_coupled_block", refuse)
    plan = _plan()
    with EvaluationContext():
        failure = realize_plan(plan, PYTHON_BACKEND)
    assert isinstance(failure, BlockRealizationFailure)
    assert failure.failed_block is plan.blocks[0]
    assert failure.cause is error


def test_projection_compilation_failure_is_a_block_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    original = PYTHON_BACKEND.transpile
    error = BiltUnsupportedNodeError("projection refused")

    def compile_function(function: ast.FunctionDef) -> BackendCallable:
        if function.name == "x":
            raise error
        return original(function)

    monkeypatch.setattr(PYTHON_BACKEND, "transpile", compile_function)
    with EvaluationContext():
        failure = realize_plan(_plan(), PYTHON_BACKEND)
    assert isinstance(failure, BlockRealizationFailure)
    assert failure.cause.__cause__ is error


def test_unexpected_programming_errors_are_not_treated_as_rejected_routes(monkeypatch: pytest.MonkeyPatch) -> None:
    def broken(*_: object, **__: object) -> typing.Never:
        message = "unexpected compiler bug"
        raise RuntimeError(message)

    monkeypatch.setattr(PYTHON_BACKEND, "transpile_linear_solve", broken)
    analyser = solver.CausalizationStructuralAnalyzer([total, difference], PYTHON_BACKEND)
    with EvaluationContext(), pytest.raises(RuntimeError, match="unexpected compiler bug"):
        analyser.analyse(_request())


def test_surplus_assignments_do_not_recompile_the_same_rejected_block(monkeypatch: pytest.MonkeyPatch) -> None:
    @equation
    def surplus(x: float, u: float, v: float) -> bool:
        return u + v == x

    original = solver.search.candidate_assignments
    candidates = []
    attempts = []

    def assignments(
        incidence: FullIncidenceGraph,
        session: SessionCandidates | None,
        failures: collections.abc.Mapping[PlanStep, RealizationFailure],
    ) -> collections.abc.Iterator[LocalCandidate]:
        for candidate in original(incidence, session, failures):
            candidates.append(candidate)
            yield candidate

    def refuse(function: ast.FunctionDef) -> typing.Never:
        attempts.append(function)
        message = "all block formulations refused"
        raise BiltUnsupportedNodeError(message)

    monkeypatch.setattr(solver.search, "candidate_assignments", assignments)
    monkeypatch.setattr(PYTHON_BACKEND, "transpile_linear_solve", refuse)
    analyser = solver.CausalizationStructuralAnalyzer([total, difference, surplus], PYTHON_BACKEND)
    with EvaluationContext(), pytest.raises(BiltExecutionPlanError, match="all block formulations refused"):
        analyser.analyse(_request())
    expected_block_formulations = 2
    assert len(attempts) == expected_block_formulations
    assert len(candidates) > len(attempts)


type Mass = typing.Annotated[Quantity, MASS]
REQ_TIME = axis("required_time")
REQ_SCENARIO = axis("scenario")
type RequiredTimeMass = typing.Annotated[QuantityTensor, MASS, Domain((REQ_TIME,))]


@system
class MinimumDomainCopy(metaclass=Interface):
    x: Mass = field()
    y: Mass = field()


@equation
def time_limited_copy(x: RequiredTimeMass, y: Mass) -> bool:
    return y == x


@equation
def time_limited_output(x: Mass, y: RequiredTimeMass) -> bool:
    return y == x


def test_equation_minimum_domain_failure_does_not_blacklist_a_later_request() -> None:
    with Implementation(MinimumDomainCopy, [time_limited_copy]):
        bad = tensor([1.0, 2.0], over=REQ_SCENARIO, unit=kilogram)
        with pytest.raises(BiltExecutionPlanError, match="missing axes: required_time") as failure:
            _ = MinimumDomainCopy(x=bad).y
        assert isinstance(failure.value.__cause__, BiltEquationDomainRequirementError)

        valid = tensor([[1.0, 2.0], [3.0, 4.0]], over=(REQ_SCENARIO, REQ_TIME), unit=kilogram)
        answer = MinimumDomainCopy(x=valid).y
    assert isinstance(answer, QuantityTensor)
    assert answer.domain.axes == (REQ_SCENARIO, REQ_TIME)
    np.testing.assert_array_equal(answer.values, valid.values)


def test_equation_minimum_domain_checks_computed_output() -> None:
    with (
        Implementation(MinimumDomainCopy, [time_limited_output]),
        pytest.raises(BiltExecutionPlanError, match="missing axes: required_time") as failure,
    ):
        _ = MinimumDomainCopy(x=3.0 * kilogram).y
    assert isinstance(failure.value.__cause__, BiltEquationDomainRequirementError)


def test_minimum_domain_is_not_an_exact_linear_hint() -> None:
    assert equation_domain_hints(time_limited_copy) == ()
    assert time_limited_copy.__bilt_port_declarations__["x"].required_domain == Domain((REQ_TIME,))
