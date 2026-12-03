"""Experimental diagnostics for Bilt models; API is not yet stable."""

from ._equation_audit import AuditReport, EquationCheck, audit_equations
from ._invariants import LinearInvariant, discover_linear_invariants
from ._symbolic_invariants import InvariantVerification, discover_verified_invariants, verify_linear_invariant

__all__ = [
    "AuditReport",
    "EquationCheck",
    "InvariantVerification",
    "LinearInvariant",
    "audit_equations",
    "discover_linear_invariants",
    "discover_verified_invariants",
    "verify_linear_invariant",
]
