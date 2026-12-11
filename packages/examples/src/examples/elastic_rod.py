"""Preview: a fixed-end elastic rod with resolution-independent coordinate equations."""

import typing

from bilt import (
    Implementation,
    Interface,
    Quantity,
    QuantityTensor,
    axis,
    coordinate_axis,
    coordinate_offset,
    domain,
    equation,
    field,
    grad,
    preview,
    system,
    tensor,
)
from bilt.units.dimensions import ENERGY, LENGTH
from bilt.units.units import joule, meter

NODE = axis("node")
ELEMENT = axis("element")
LEFT = coordinate_offset(ELEMENT)
RIGHT = coordinate_offset(ELEMENT, offset=1)
_MIN_ELEMENTS = 2

Displacement = typing.Annotated[QuantityTensor, LENGTH, domain(NODE)]
ElementExtension = typing.Annotated[QuantityTensor, LENGTH, domain(ELEMENT)]
ElementForce = typing.Annotated[QuantityTensor, ENERGY / LENGTH, domain(ELEMENT)]
NodalLoad = typing.Annotated[QuantityTensor, ENERGY / LENGTH, domain(NODE)]
Stiffness = typing.Annotated[Quantity, ENERGY / LENGTH**2]

# Pointwise quantities keep the derivative local, while the domain hints
# tell coordinate planning where the resulting scalar law is applied.
LocalExtension = typing.Annotated[Quantity, LENGTH, domain(ELEMENT)]
LocalForce = typing.Annotated[Quantity, ENERGY / LENGTH, domain(ELEMENT)]


@system
class ElasticRod(metaclass=Interface):
    """Axial displacements, element forces and nodal loads including reactions."""

    displacement: Displacement = field()
    extension: ElementExtension = field()
    force: ElementForce = field()
    load: NodalLoad = field()
    stiffness: Stiffness = field()


with preview("coordinate_connectivity"):

    @equation
    def compatibility(displacement: Displacement, extension: ElementExtension) -> bool:
        """Compute each element's extension from its two endpoint displacements."""
        return extension == displacement.sel(NODE, RIGHT) - displacement.sel(NODE, LEFT)

    @equation
    def equilibrium(force: ElementForce, load: NodalLoad) -> bool:
        """Balance net nodal loads with signed element force contributions."""
        return load == force.sum(ELEMENT, group_by=RIGHT, into=NODE) - force.sum(ELEMENT, group_by=LEFT, into=NODE)


@equation
def constitutive(force: LocalForce, stiffness: Stiffness, extension: LocalExtension) -> bool:
    """Differentiate the local elastic energy at fixed stiffness."""
    return force == grad(
        0.5 * stiffness * extension**2, wrt=extension, independent=(stiffness, extension), preview=True
    )


def elastic_rod() -> Implementation:
    """Construct a single implementation reusable at different resolutions."""
    return Implementation(ElasticRod, [compatibility, constitutive, equilibrium])


def fixed_end_rod(elements: int) -> ElasticRod:
    """Create the unit-length, unit-rigidity, unit-distributed-load validation case.

    Length is 1 m, axial rigidity is 1 N, distributed axial load is 1 N/m.
    Prescribe the two endpoint displacements and interior nodal loads.
    The endpoint net nodal forces are unknown; no zero is inserted there.
    """
    if elements < _MIN_ELEMENTS:
        msg = "The validation rod requires at least two elements."
        raise ValueError(msg)
    spacing = 1.0 / elements
    make_rod = typing.cast("typing.Callable[..., ElasticRod]", ElasticRod)
    with preview("coordinate_connectivity"):
        return make_rod(
            axes=(coordinate_axis(NODE, range(elements + 1)), coordinate_axis(ELEMENT, range(elements))),
            displacement=tensor({0: 0.0, elements: 0.0}, over=NODE, partial=True, unit=meter),
            load=tensor(dict.fromkeys(range(1, elements), spacing), over=NODE, partial=True, unit=joule / meter),
            stiffness=(1.0 / spacing) * joule / meter**2,
        )
