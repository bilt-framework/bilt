from bilt.symbolic._atoms import NamedAxisType, named_axis
from bilt.symbolic._axes import Axis


def test_dimension_atom_preserves_dimension() -> None:
    time = Axis("time")

    result = named_axis(time)

    assert result.atom_type is NamedAxisType
    assert result.value == time


def test_dimension_atom_is_hash_consed() -> None:
    time = Axis("time")

    assert named_axis(time) is named_axis(time)
