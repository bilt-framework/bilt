import pytest

from bilt.errors import BiltInvalidDomainError
from bilt.symbolic._axes import axis
from bilt.symbolic._domains import Domain, as_domain, domain


def test_scalar_domain() -> None:
    scalar = Domain.scalar()

    assert scalar.axes == ()
    assert scalar.is_scalar
    assert str(scalar) == "scalar"


def test_domain_preserves_dimension_order() -> None:
    time = axis("time")
    location = axis("location")

    result = domain(location, time)

    assert result.axes == (location, time)
    assert str(result) == "[location, time]"


def test_as_domain_converts_supported_values() -> None:
    time = axis("time")
    existing = domain(time)

    assert as_domain(time) == existing
    assert as_domain((time,)) == existing
    assert as_domain([time]) == existing
    assert as_domain(existing) is existing


def test_domain_rejects_repeated_dimension() -> None:
    time = axis("time")

    with pytest.raises(
        BiltInvalidDomainError,
        match="cannot contain the same axis more than once",
    ):
        domain(time, time)


def test_domain_rejects_dimensions_with_same_name() -> None:
    first_time = axis("time")
    second_time = axis("time")

    with pytest.raises(
        BiltInvalidDomainError,
        match="cannot contain the same axis more than once",
    ):
        domain(first_time, second_time)
