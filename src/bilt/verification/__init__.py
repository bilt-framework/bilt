"""Opt-in mathematical verification of acausal models."""

from bilt.core._balance_evaluation import BalanceEvaluation, InvariantTerm
from bilt.core._counterexample_search import CounterexampleSearch
from bilt.core._deferred_gradients import GradientDerivation
from bilt.core._derivative_counterexample import DerivativeCounterexample
from bilt.core._homogeneous_invariants import HomogeneousInvariant
from bilt.core._point_counterexample import PointCounterexample
from bilt.core._property_verification import PropertyVerification

from ._conservation import (
    ConservationDiscovery,
    ConservationVerification,
    assess_expected_conservation,
    discover_conservation,
    verify_conservation,
)
from ._properties import PropertyReport, verify_properties
from ._theory import TheoryPropertyResult, TheoryReport, verify

__all__ = [
    "BalanceEvaluation",
    "ConservationDiscovery",
    "ConservationVerification",
    "CounterexampleSearch",
    "DerivativeCounterexample",
    "GradientDerivation",
    "HomogeneousInvariant",
    "InvariantTerm",
    "PointCounterexample",
    "PropertyReport",
    "PropertyVerification",
    "TheoryPropertyResult",
    "TheoryReport",
    "assess_expected_conservation",
    "discover_conservation",
    "verify",
    "verify_conservation",
    "verify_properties",
]
