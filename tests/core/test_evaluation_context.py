import pytest

from bilt.core._evaluation_context import (
    EvaluationContext,
    current_evaluation,
)
from bilt.errors import BiltNoActiveEvaluationError
from bilt.symbolic._axes import axis, coordinate_axis
from bilt.symbolic._domains import Domain


def test_current_evaluation_requires_active_context() -> None:
    with pytest.raises(
        BiltNoActiveEvaluationError,
        match="No Bilt evaluation is currently active",
    ):
        current_evaluation()


def test_nested_contexts_share_outer_evaluation() -> None:
    with EvaluationContext() as outer:
        assert current_evaluation() is outer

        with EvaluationContext() as nested:
            assert nested is outer
            assert current_evaluation() is outer
            assert nested.domains is outer.domains

        assert current_evaluation() is outer

    with pytest.raises(
        BiltNoActiveEvaluationError,
        match="No Bilt evaluation is currently active",
    ):
        current_evaluation()


def test_canonical_order_includes_reserved_axes_before_binding() -> None:
    time = axis("time")
    root = axis("root")
    with EvaluationContext() as evaluation:
        evaluation.domains.bind_axis(coordinate_axis(time, (0, 1)))
        evaluation.domains.reserve_axis(root)
        canonical = evaluation.canonical_order
        assert canonical == Domain((time, root))
        evaluation.domains.bind_axis(coordinate_axis(root, (0, 1, 2)))
        assert evaluation.canonical_order is canonical
