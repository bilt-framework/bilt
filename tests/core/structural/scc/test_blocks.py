from unittest.mock import patch

import pytest

from bilt import transform
from bilt._backend._python._backend import PYTHON_BACKEND
from bilt._native import plan_dependencies
from bilt.core._structural_analysis._causalization_block_solver import _dependency_planning as planning
from bilt.core._structural_analysis._causalization_block_solver import _settle_assignments as settlement
from bilt.core._structural_analysis._causalization_block_solver._errors import BiltExecutionPlanError
from bilt.core._structural_analysis._causalization_block_solver._expanded_planning import plan_blocks as expanded_blocks
from bilt.core._structural_analysis._causalization_block_solver._full_incidence_graph import FullIncidenceGraph
from bilt.core._structural_analysis._causalization_block_solver._planning import plan_blocks_many
from bilt.core._structural_analysis._causalization_block_solver._search import candidate_assignments, start_local_search
from bilt.core._structural_analysis._qualified_block import QualifiedStep


@transform
def b(a: float) -> float:
    return a * 2


@transform
def c(b: float) -> float:
    return b + 1


@transform
def d(b: float) -> float:
    return b + 2


def test_local_matching_flows_to_ordered_blocks_without_rebuilding_tables() -> None:
    available = {"a"}
    incidence = FullIncidenceGraph([d, c, b])
    session = start_local_search(incidence, available, None)
    candidate = next(candidate_assignments(incidence, session, {}))
    qualified = (QualifiedStep(b, ("child",), "child.b"), QualifiedStep(c, ("child",), "child.c"))
    with (
        patch.object(planning, "plan_dependencies", wraps=plan_dependencies) as native,
        patch.object(settlement, "_build_settlement_table", side_effect=AssertionError("Rebuilt native matching")),
    ):
        blocks = plan_blocks_many(candidate, available, ("d", "c"), backend=PYTHON_BACKEND)
        assert tuple(block.steps[0].operation for block in blocks) == (b, c, d)
        native.assert_not_called()
        result = expanded_blocks({step.output: step for step in qualified}, {"child.a"}, "child.c")
        assert result == qualified
        assert result[0] is qualified[0]
        native.assert_called_once()


def test_missing_route_diagnostics_remain_specific_to_the_caller() -> None:
    incidence = FullIncidenceGraph([c])
    session = start_local_search(incidence, set(), "c")
    candidate = next(candidate_assignments(incidence, session, {}))
    with pytest.raises(BiltExecutionPlanError, match="No supported joint execution route for 'b'"):
        plan_blocks_many(candidate, set(), ("c",), backend=PYTHON_BACKEND)
    qualified = QualifiedStep(c, ("child",), "child.c")
    with pytest.raises(BiltExecutionPlanError, match=r"No expanded primitive producer for 'child\.b'"):
        expanded_blocks({qualified.output: qualified}, set(), qualified.output)
