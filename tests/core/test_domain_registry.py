import numpy as np
import pytest

from bilt.core._domain_registry import DomainRegistry
from bilt.core._tensors._tensors import tensor
from bilt.errors import BiltDomainRegistryError, BiltDomainRegistryLockedError
from bilt.symbolic._axes import axis as make_axis
from bilt.symbolic._axes import coordinate_axis


def test_registry_binds_domain_values() -> None:
    location = make_axis("location")
    time = make_axis("time")

    value = tensor(
        [
            [1.0, 2.0, 3.0],
            [4.0, 5.0, 6.0],
        ],
        over=(location, time),
    )

    registry = DomainRegistry()
    registry.bind_all((1.0, value))

    size_location = 2
    size_time = 3

    assert registry.size(location) == size_location
    assert registry.size(time) == size_time


def test_registry_rejects_inconsistent_dimension_sizes() -> None:
    first_time = make_axis("time")
    second_time = make_axis("time")

    registry = DomainRegistry()
    registry.bind(tensor([1.0, 2.0], over=first_time))

    with pytest.raises(
        BiltDomainRegistryError,
        match="inconsistent sizes",
    ):
        registry.bind(
            tensor([1.0, 2.0, 3.0], over=second_time),
        )


def test_registry_binds_coordinate_axis() -> None:
    location = make_axis("location")
    axis = coordinate_axis(
        location,
        ("London", "Manchester"),
    )

    registry = DomainRegistry()
    registry.bind(axis)

    size_location = 2
    position_location = 1

    assert registry.size(location) == size_location
    assert registry.axis(location) == axis
    assert registry.position(location, "Manchester") == position_location


def test_registry_upgrades_size_binding_to_axis() -> None:
    location = make_axis("location")
    axis = coordinate_axis(
        location,
        ("London", "Manchester"),
    )

    registry = DomainRegistry()
    registry.bind_value(tensor([1.0, 2.0], over=location))
    registry.bind_axis(axis)

    assert registry.axis(location) == axis


def test_registry_accepts_equivalent_coordinate_axis() -> None:
    location = make_axis("location")

    registry = DomainRegistry()
    registry.bind_axis(
        coordinate_axis(
            location,
            ("London", "Manchester"),
        )
    )
    registry.bind_axis(
        coordinate_axis(
            location,
            ("London", "Manchester"),
        )
    )

    assert registry.position(location, "Manchester") == 1


def test_registry_rejects_axis_with_inconsistent_size() -> None:
    location = make_axis("location")

    registry = DomainRegistry()
    registry.bind_value(tensor([1.0, 2.0, 3.0], over=location))

    with pytest.raises(
        BiltDomainRegistryError,
        match="inconsistent sizes",
    ):
        registry.bind_axis(
            coordinate_axis(
                location,
                ("London", "Manchester"),
            )
        )


def test_registry_rejects_conflicting_coordinates() -> None:
    location = make_axis("location")

    registry = DomainRegistry()
    registry.bind(
        coordinate_axis(
            location,
            ("London", "Manchester"),
        )
    )

    with pytest.raises(
        BiltDomainRegistryError,
        match="conflicting coordinate definitions",
    ):
        registry.bind(
            coordinate_axis(
                location,
                ("London", "Birmingham"),
            )
        )


COORDS = np.linspace(0.0, 1.0, 21)
EXPECTED = [
    0.0,
    0.05,
    0.1,
    0.15,
    0.2,
    0.25,
    0.3,
    0.35,
    0.4,
    0.45,
    0.5,
    0.55,
    0.6,
    0.65,
    0.7,
    0.75,
    0.8,
    0.85,
    0.9,
    0.95,
    1.0,
]


@pytest.mark.parametrize("index", range(len(COORDS)))  # pyright: ignore[reportDeprecated]
def test_domain_registry_copes_with_float_coordinates(index: int) -> None:
    time = make_axis("time")

    registry = DomainRegistry()
    registry.bind_axis(coordinate_axis(time, COORDS))

    expected_value = EXPECTED[index]

    assert registry.position(time, expected_value) == index


def test_reserved_axis_can_bind_coordinates_after_lock() -> None:
    root = make_axis("root")
    registry = DomainRegistry()
    registry.reserve_axis(root)
    registry.lock_against_new_axes()

    with pytest.raises(BiltDomainRegistryError, match="reserved but not yet bound"):
        registry.size(root)
    with pytest.raises(BiltDomainRegistryError, match="reserved but not yet bound"):
        registry.axis(root)
    assert registry.coordinate_signature() == ()

    coordinates = coordinate_axis(root, (0, 1))
    registry.bind_axis(coordinates)
    assert registry.axis(root) == coordinates
    assert registry.coordinate_signature() == ((root, (0, 1)),)
    registry.bind_value(tensor([1.0, 2.0], over=root))
    with pytest.raises(BiltDomainRegistryError, match="inconsistent sizes"):
        registry.bind_value(tensor([1.0], over=root))
    with pytest.raises(BiltDomainRegistryError, match="conflicting coordinate definitions"):
        registry.bind_axis(coordinate_axis(root, (1, 2)))


def test_reserved_axis_can_bind_extent_after_lock() -> None:
    root = make_axis("root")
    registry = DomainRegistry()
    registry.reserve_axis(root)
    registry.lock_against_new_axes()
    registry.reserve_axis(root)
    registry.bind_value(tensor([1.0], over=root))
    assert registry.size(root) == 1
    with pytest.raises(BiltDomainRegistryError, match="has no coordinate axis"):
        registry.axis(root)
    with pytest.raises(BiltDomainRegistryLockedError):
        registry.bind_axis(coordinate_axis(root, (0,)))


def test_lock_still_rejects_unreserved_axes() -> None:
    registry = DomainRegistry()
    registry.lock_against_new_axes()
    unknown = make_axis("unknown")

    with pytest.raises(BiltDomainRegistryLockedError):
        registry.reserve_axis(unknown)
    with pytest.raises(BiltDomainRegistryLockedError):
        registry.bind_axis(coordinate_axis(unknown, (0,)))
    with pytest.raises(BiltDomainRegistryLockedError):
        registry.bind_value(tensor([1.0], over=unknown))


def test_reserving_existing_axis_preserves_binding() -> None:
    root = make_axis("root")
    registry = DomainRegistry()
    coordinates = coordinate_axis(root, (0, 1))
    registry.bind_axis(coordinates)
    registry.reserve_axis(root)
    assert registry.axis(root) == coordinates
