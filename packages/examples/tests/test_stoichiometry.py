import numpy as np
from examples.stoichiometry import REACTION, SPECIES, Chemistry, chemistry_implementation

from bilt import tensor


def test_weighted_chemistry_contraction() -> None:
    with chemistry_implementation:
        result = Chemistry(
            coefficients=tensor([[-2.0], [2.0], [1.0]], over=(SPECIES, REACTION)),
            extent=tensor([5.0], over=REACTION),
        )
        np.testing.assert_allclose(result.changes.values, [-10.0, 10.0, 5.0])
        np.testing.assert_allclose(np.array([[2.0, 2.0, 0.0], [1.0, 0.0, 2.0]]) @ result.changes.values, [0.0, 0.0])
