import typing

import numpy as np
import pytest
from examples.truss import DIRECTION, MEMBER, NODE, Truss, truss_implementation

from bilt import JAX_BACKEND, PYTHON_BACKEND, coordinate_axis, tensor
from bilt.core._evaluation_context import EvaluationContext

if typing.TYPE_CHECKING:
    from bilt._backend import Backend


@pytest.mark.parametrize("backend", (PYTHON_BACKEND, JAX_BACKEND), ids=("python", "jax"))
def test_elastic_truss(backend: Backend) -> None:
    with EvaluationContext() as evaluation, backend, truss_implementation:
        evaluation.domains.bind(coordinate_axis(NODE, ("A", "B", "C")))
        evaluation.domains.bind(coordinate_axis(DIRECTION, ("x", "y")))
        position = np.array([[0.0, 0.0], [6.0, 0.0], [3.0, 4.0]])
        load = np.array([[0.0, 0.0], [0.0, 0.0], [0.0, -10.0]])
        fixed = np.array([[1.0, 1.0], [0.0, 1.0], [0.0, 0.0]])
        model = Truss(
            position=tensor(position, over=(NODE, DIRECTION)),
            axial_rigidity=tensor({"AB": 1000.0, "AC": 1000.0, "BC": 1000.0}, over=MEMBER),
            load=tensor(load, over=(NODE, DIRECTION)),
            fixed=tensor(fixed, over=(NODE, DIRECTION)),
            free=tensor(1.0 - fixed, over=(NODE, DIRECTION)),
            support_scale=1000.0,
        )
        np.testing.assert_allclose(model.length.values, [6.0, 5.0, 5.0], atol=1e-5)
        np.testing.assert_allclose(model.axial_force.values, [3.75, -6.25, -6.25], atol=1e-5)
        np.testing.assert_allclose(model.displacement.values, [[0, 0], [0.0225, 0], [0.01125, -0.0475]], atol=1e-6)
        reaction = np.asarray(model.reaction.values)
        np.testing.assert_allclose(reaction, [[0, 5], [0, 5], [0, 0]], atol=1e-5)
        external = reaction + load
        np.testing.assert_allclose(external.sum(axis=0), [0, 0], atol=1e-5)
        moment = position[:, 0] * external[:, 1] - position[:, 1] * external[:, 0]
        assert moment.sum() == pytest.approx(0.0, abs=1e-4)
