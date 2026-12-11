"""Explicit coordinate bindings are not mathematical input ports."""

import inspect
import typing

import numpy as np
import pytest

from bilt import (
    JAX_BACKEND,
    PYTHON_BACKEND,
    Implementation,
    Interface,
    Tensor,
    axis,
    coordinate_axis,
    domain,
    equation,
    field,
    preview,
    system,
    tensor,
)
from bilt.errors import BiltDomainRegistryError, BiltPreviewError

if typing.TYPE_CHECKING:
    from bilt._backend import Backend

SITE = axis("site")
UNUSED = axis("unused")
OverSite = typing.Annotated[Tensor, domain(SITE)]


@system
class Selection(metaclass=Interface):
    values: Tensor = field()
    selected: float = field()
    scalar: float = field()


@equation
def select(values: Tensor, selected: float) -> bool:
    return selected == values.sel(SITE, "reference")


@equation
def double(selected: float, scalar: float) -> bool:
    return scalar == 2 * selected


@pytest.mark.parametrize("backend", (PYTHON_BACKEND, JAX_BACKEND), ids=("python", "jax"))
def test_explicit_coordinates_and_cache_isolation(backend: Backend) -> None:
    implementation = Implementation(Selection, [select, double])
    with backend, implementation:
        # The runtime constructor has an extra keyword not described by dataclass_transform.
        make_selection = typing.cast("typing.Callable[..., Selection]", Selection)
        values = tensor([2.0, 5.0], over=SITE)
        with preview("coordinate_connectivity"):
            original = make_selection(
                values=values,
                axes=(
                    coordinate_axis(SITE, ("reference", "other")),
                    coordinate_axis(UNUSED, ("a", "b", "c")),
                ),
            )
        assert original.scalar == pytest.approx(4.0)
        with preview("coordinate_connectivity"):
            reordered = make_selection(values=values, axes=(coordinate_axis(SITE, ("other", "reference")),))
        assert reordered.scalar == pytest.approx(10.0)
        assert original.scalar == pytest.approx(4.0)


def test_explicit_coordinates_reject_inconsistent_extent() -> None:
    make_selection = typing.cast("typing.Callable[..., Selection]", Selection)
    with preview("coordinate_connectivity"), pytest.raises(BiltDomainRegistryError, match="inconsistent sizes"):
        make_selection(values=tensor([2.0, 5.0], over=SITE), axes=(coordinate_axis(SITE, ("reference",)),))


@system
class Pair(metaclass=Interface):
    x: Tensor = field()
    y: Tensor = field()
    p: float = field()
    q: float = field()


@equation
def total(x: OverSite, y: OverSite, p: float) -> bool:
    return x + y == p


@equation
def difference(x: OverSite, y: OverSite, q: float) -> bool:
    return x - y == q


@pytest.mark.parametrize("backend", (PYTHON_BACKEND, JAX_BACKEND), ids=("python", "jax"))
def test_coupled_unknowns_can_use_axes_absent_from_all_inputs(backend: Backend) -> None:
    with backend, Implementation(Pair, [total, difference]):
        make_pair = typing.cast("typing.Callable[..., Pair]", Pair)
        with preview("coordinate_connectivity"):
            model = make_pair(p=8.0, q=2.0, axes=(coordinate_axis(SITE, ("a", "b", "c")),))
        result = model.x
    assert result.domain == domain(SITE)
    np.testing.assert_allclose(result.values, [5.0, 5.0, 5.0])


def test_axes_is_a_constructor_keyword_not_a_port() -> None:
    assert "axes" in inspect.signature(Selection).parameters
    assert "axes" not in Selection.__bilt_parameters__


def test_conflicting_explicit_coordinates_are_rejected() -> None:
    make_selection = typing.cast("typing.Callable[..., Selection]", Selection)
    with (
        preview("coordinate_connectivity"),
        pytest.raises(BiltDomainRegistryError, match="conflicting coordinate definitions"),
    ):
        make_selection(
            axes=(coordinate_axis(SITE, ("a", "b")), coordinate_axis(SITE, ("b", "a"))),
        )


def test_existing_axes_port_remains_supported() -> None:
    @system
    class Existing(metaclass=Interface):
        axes: float = field()

    expected = 2.0
    assert Existing(axes=expected).axes == expected


def test_nonempty_axes_requires_preview() -> None:
    make_selection = typing.cast("typing.Callable[..., Selection]", Selection)
    with pytest.raises(BiltPreviewError, match="coordinate_connectivity"):
        make_selection(axes=(coordinate_axis(SITE, ("a", "b")),))


def test_axes_are_snapshotted_and_included_in_identity() -> None:
    make_selection = typing.cast("typing.Callable[..., Selection]", Selection)
    bindings = [coordinate_axis(SITE, ("a", "b"))]
    with preview("coordinate_connectivity"):
        first = make_selection(axes=bindings)
        bindings.clear()
        same = make_selection(axes=(coordinate_axis(SITE, ("a", "b")),))
        different = make_selection(axes=(coordinate_axis(SITE, ("b", "a")),))
    assert first == same
    assert first != different
    assert "axes=" in repr(first)
