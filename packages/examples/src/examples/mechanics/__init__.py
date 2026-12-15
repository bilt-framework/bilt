"""A minimal mechanics library and the designs built from it.

Written against proposed APIs (`bilt_proposals`): importing this package raises
`ProposalNotImplementedError` until inequalities exist in Bilt.
"""

from examples.mechanics._helical_spring import HelicalSpring, round_wire_helical_spring
from examples.mechanics._spring_design import SpringDesign, arora_spring_design

__all__ = ["HelicalSpring", "SpringDesign", "arora_spring_design", "round_wire_helical_spring"]
