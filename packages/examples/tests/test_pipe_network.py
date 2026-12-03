import typing

import numpy as np
import pytest
from examples.pipe_network import CELL, CELL_LABELS, OUT, Pipe, pipe_implementation

from bilt import JAX_BACKEND, PYTHON_BACKEND, coordinate_axis, tensor
from bilt.core._evaluation_context import EvaluationContext

if typing.TYPE_CHECKING:
    from bilt._backend import Backend


class PipeBoundaries(typing.TypedDict, total=False):
    inlet: float
    outlet: float


@pytest.mark.parametrize("backend", (PYTHON_BACKEND, JAX_BACKEND), ids=("python", "jax"))
@pytest.mark.parametrize("reverse", (False, True), ids=("forward", "inverse"))
def test_native_pipe(backend: Backend, reverse: bool) -> None:
    """The boundary mask is explicit; no dense connectivity matrices are supplied."""
    with (
        EvaluationContext() as evaluation,
        backend,
        pipe_implementation,
    ):
        evaluation.domains.bind(coordinate_axis(CELL, CELL_LABELS))
        evaluation.domains.bind(coordinate_axis(OUT, CELL_LABELS))
        boundaries: PipeBoundaries = {"outlet": 348.8} if reverse else {"inlet": 300.0}
        result = Pipe(
            **boundaries,
            wall=tensor([400.0, 400.0, 400.0], over=OUT),
            interior=tensor([0.0, 1.0, 1.0], over=CELL),
            boundary=tensor([1.0, 0.0, 0.0], over=CELL),
            eta=0.2,
            capacity_rate=100.0,
        )
        np.testing.assert_allclose(result.temperature_in.values, [300.0, 320.0, 336.0], rtol=1e-5)
        np.testing.assert_allclose(result.temperature_out.values, [320.0, 336.0, 348.8], rtol=1e-5)
        np.testing.assert_allclose(result.heat.values, [2000.0, 1600.0, 1280.0], rtol=1e-5)
        assert result.inlet == pytest.approx(300.0, rel=1e-5)
        assert result.outlet == pytest.approx(348.8, rel=1e-5)
        assert np.sum(np.asarray(result.heat.values)) == pytest.approx(100.0 * (result.outlet - result.inlet), rel=1e-5)
