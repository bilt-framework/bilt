import jax
import numpy as np
import pytest
from linear_models import COORDINATE, LinearCase, LinearTrial, _synchronize

from bilt import Domain, domain, tensor
from bilt.units import volt


@pytest.mark.parametrize("family", ("electrical", "thermal"))
def test_linear_trial_preserves_dimensioned_input_domains(family: str) -> None:
    case = LinearCase(family=family, shared=True, hinted=False, backend_name="python")
    trial = LinearTrial.prepare(case, "analysis")
    try:
        source = "emf" if family == "electrical" else "source"
        assert trial.request.input_domains[source] == domain(COORDINATE)
        assert trial.request.input_domains["resistance"] == Domain.scalar()
    finally:
        trial.close()


@pytest.mark.parametrize("unit_bearing", (False, True))
def test_synchronize_passes_tensor_array_to_jax(monkeypatch: pytest.MonkeyPatch, *, unit_bearing: bool) -> None:
    value = tensor([1.0, 2.0], over=COORDINATE, unit=volt) if unit_bearing else tensor([1.0, 2.0], over=COORDINATE)
    arrays: list[object] = []
    barriers: list[bool] = []
    monkeypatch.setattr(jax, "block_until_ready", arrays.append)
    monkeypatch.setattr(jax, "effects_barrier", lambda: barriers.append(True))

    _synchronize(value, "jax")

    assert len(arrays) == 1
    assert isinstance(arrays[0], np.ndarray)
    np.testing.assert_array_equal(arrays[0], [1.0, 2.0])
    assert barriers == [True]
