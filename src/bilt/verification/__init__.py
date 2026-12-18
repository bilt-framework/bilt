"""Opt-in mathematical verification of acausal models."""

from bilt._backend._linear_diagnostics import (
    LinearSolveReport,
    LinearSystemDiagnostics,
    assess_linear_solution,
    capture_linear_solves,
)
from bilt.core._balance_evaluation import BalanceEvaluation, InvariantTerm
from bilt.core._counterexample_search import CounterexampleSearch
from bilt.core._deferred_gradients import GradientDerivation
from bilt.core._derivative_counterexample import DerivativeCounterexample
from bilt.core._homogeneous_invariants import HomogeneousInvariant
from bilt.core._point_counterexample import PointCounterexample
from bilt.core._property_verification import PropertyVerification
from bilt.core._system._coordinate_diagnostics import CoordinateAssembly, capture_coordinate_assemblies
from bilt.symbolic._algebra._coefficient_identification import CoefficientSolution
from bilt.symbolic._algebra._coefficient_sign import CoefficientSignConstraint

from ._coefficient_region import CoefficientBound, CoefficientRegion, assess_coefficient_region
from ._conservation import (
    ConservationDiscovery,
    ConservationVerification,
    assess_expected_conservation,
    discover_conservation,
    verify_conservation,
)
from ._constitutive_basis import ConstitutiveBasis, generate_constitutive_basis
from ._constitutive_synthesis import ConstitutiveSynthesis, ConstitutiveTerm, synthesize_constitutive
from ._identification import ConstitutiveIdentification, identify_constitutive
from ._properties import PropertyReport, verify_properties
from ._property_independence import PropertyContribution, PropertyIndependence, assess_property_independence
from ._theory import TheoryPropertyResult, TheoryReport, verify
from ._theory_identification import TheoryIdentification, identify_theory

__all__ = [
    "BalanceEvaluation",
    "CoefficientBound",
    "CoefficientRegion",
    "CoefficientSignConstraint",
    "CoefficientSolution",
    "ConservationDiscovery",
    "ConservationVerification",
    "ConstitutiveBasis",
    "ConstitutiveIdentification",
    "ConstitutiveSynthesis",
    "ConstitutiveTerm",
    "CoordinateAssembly",
    "CounterexampleSearch",
    "DerivativeCounterexample",
    "GradientDerivation",
    "HomogeneousInvariant",
    "InvariantTerm",
    "LinearSolveReport",
    "LinearSystemDiagnostics",
    "PointCounterexample",
    "PropertyContribution",
    "PropertyIndependence",
    "PropertyReport",
    "PropertyVerification",
    "TheoryIdentification",
    "TheoryPropertyResult",
    "TheoryReport",
    "assess_coefficient_region",
    "assess_expected_conservation",
    "assess_linear_solution",
    "assess_property_independence",
    "capture_coordinate_assemblies",
    "capture_linear_solves",
    "discover_conservation",
    "generate_constitutive_basis",
    "identify_constitutive",
    "identify_theory",
    "synthesize_constitutive",
    "verify",
    "verify_conservation",
    "verify_properties",
]
