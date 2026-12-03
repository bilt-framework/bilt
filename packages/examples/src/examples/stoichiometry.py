"""Species balance through weighted tensor contraction."""

from bilt import Implementation, Interface, Tensor, axis, equation, field, system


SPECIES = axis("species")
REACTION = axis("reaction")


@system
class Chemistry(metaclass=Interface):
    coefficients: Tensor = field()
    extent: Tensor = field()
    changes: Tensor = field()


@equation
def species_balance(changes: Tensor, coefficients: Tensor, extent: Tensor) -> bool:
    return changes == (coefficients * extent).sum(REACTION)


chemistry_implementation = Implementation(Chemistry, [species_balance])
