import datetime as dt

from bilt.symbolic._axes import axis as make_axis
from bilt.symbolic._axes import coordinate_axis


def test_axes_with_same_name_are_equal() -> None:
    first = make_axis("time")
    second = make_axis("time")

    assert first is not second
    assert first == second


def test_axes_with_different_names_are_not_equal() -> None:
    assert make_axis("time") != make_axis("location")


def test_coordinate_axis_binds_coordinates_to_axis() -> None:
    time = make_axis("time")
    coordinates = (
        dt.date(2026, 1, 1),
        dt.date(2026, 2, 1),
        dt.date(2026, 3, 1),
    )

    axis = coordinate_axis(time, coordinates)

    assert axis.axis is time
    assert axis.coordinates == coordinates
    length = 3
    assert len(axis) == length
