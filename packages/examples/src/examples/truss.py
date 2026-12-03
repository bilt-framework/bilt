"""Small-displacement, pin-jointed elastic planar truss (m, kN)."""

import typing

from bilt import Implementation, Interface, Tensor, axis, domain, equation, field, system, tensor

NODE = axis("truss_node")
MEMBER = axis("member")
DIRECTION = axis("direction")

NodeVector = typing.Annotated[Tensor, domain(NODE, DIRECTION)]
MemberVector = typing.Annotated[Tensor, domain(MEMBER, DIRECTION)]
MemberScalar = typing.Annotated[Tensor, domain(MEMBER)]

START = tensor({"AB": "A", "AC": "A", "BC": "B"}, over=MEMBER)
END = tensor({"AB": "B", "AC": "C", "BC": "C"}, over=MEMBER)


@system
class Truss(metaclass=Interface):
    """Linear elastic members with pinned and roller supports."""

    position: Tensor = field()
    member_vector: Tensor = field()
    length: Tensor = field()
    direction: Tensor = field()
    axial_rigidity: Tensor = field()
    displacement: Tensor = field()
    extension: Tensor = field()
    axial_force: Tensor = field()
    member_force: Tensor = field()
    internal_force: Tensor = field()
    load: Tensor = field()
    fixed: Tensor = field()
    free: Tensor = field()
    support_scale: float = field()
    reaction: Tensor = field()


@equation
def geometry(position: NodeVector, member_vector: MemberVector) -> bool:
    """Gather each member's endpoints and form its undeformed vector."""
    return member_vector == position.sel(NODE, END) - position.sel(NODE, START)


@equation
def member_length(length: MemberScalar, member_vector: MemberVector) -> bool:
    """Calculate Euclidean member length."""
    return length == (member_vector**2).sum(DIRECTION) ** 0.5


@equation
def orientation(direction: MemberVector, member_vector: MemberVector, length: MemberScalar) -> bool:
    """Calculate the unit vector from start to end."""
    return direction == member_vector / length


@equation
def extension_balance(extension: MemberScalar, displacement: NodeVector, direction: MemberVector) -> bool:
    """Project relative nodal displacement along each member."""
    return extension == ((displacement.sel(NODE, END) - displacement.sel(NODE, START)) * direction).sum(DIRECTION)


@equation
def elasticity(
    axial_force: MemberScalar, extension: MemberScalar, axial_rigidity: MemberScalar, length: MemberScalar
) -> bool:
    """Apply the axial stiffness EA/L, with tension positive."""
    return axial_force == axial_rigidity * extension / length


@equation
def force_vector(member_force: MemberVector, axial_force: MemberScalar, direction: MemberVector) -> bool:
    """Broadcast axial forces across spatial directions."""
    return member_force == axial_force * direction


@equation
def nodal_force(internal_force: NodeVector, member_force: MemberVector) -> bool:
    """Accumulate equal and opposite member forces at their nodes."""
    return internal_force == (
        member_force.sum(MEMBER, group_by=START, into=NODE)
        - member_force.sum(MEMBER, group_by=END, into=NODE)
    )


@equation
def support_conditions(  # noqa: PLR0913, PLR0917
    displacement: NodeVector,
    internal_force: NodeVector,
    load: NodeVector,
    fixed: NodeVector,
    free: NodeVector,
    support_scale: float,
) -> bool:
    """Enforce zero displacement on supports and force balance on free degrees."""
    return fixed * support_scale * displacement + free * (internal_force + load) == 0.0


@equation
def support_reaction(reaction: NodeVector, internal_force: NodeVector, load: NodeVector) -> bool:
    """Recover the external support reaction from force equilibrium."""
    return reaction == -(internal_force + load)


truss_implementation = Implementation(
    Truss,
    [
        geometry,
        member_length,
        orientation,
        extension_balance,
        elasticity,
        force_vector,
        nodal_force,
        support_conditions,
        support_reaction,
    ],
)
