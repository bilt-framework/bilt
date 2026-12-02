"""Proposal: equations that return an inequality.

Bilt states equalities in an `@equation` returning `==` (and, for one request, as a
known value). This proposal lets an `@equation` return an inequality too, and makes it
the one way to bound a port:

    @equation
    def radius_is_nonnegative(radius: Annotated[Quantity, LENGTH]) -> bool:
        return radius >= 0.0 * meter

A bound and an inequality constraint are the same thing. A bound whose value varies
between requests is written against a port, which the request gives a value:

    @equation
    def supply_is_not_exceeded(shipped_from: Shipments, supply: Shipments) -> bool:
        return shipped_from <= supply

The only change is in what `@equation` accepts: no decorator, keyword or type is added.
Optimization needs inequality constraints anyway, and an inequality may bound an
expression (`x + y <= limit`), which a bound declared on a single port could not.
Request-only bounds (`ContinuousUnknown(lower=...)`) were considered and left out: every
bound in the optimization examples is part of the problem's definition (see
`_unknowns.py`).

**Meaning.** An inequality never determines an unknown, so structural analysis does not
match it to one. (Today Bilt counts it like an equality, so `y == 2 * x` with `x >= 0`
is rejected as overconstrained.) What it does depends on the route Bilt takes:

- isolating a port analytically: a bound on that port selects among its branches, so
  `radius >= 0` takes the positive square root of `radius**2`;
- solving numerically: it bounds the solver;
- optimizing: it is a constraint (see `_objectives.py`);
- with every port known: it is a check, and a violated inequality is an error.

Strict and non-strict inequalities are accepted, and differ only in that check.

`!=` is not part of this proposal: it excludes a single value, so cannot bound a solve.

**Chained comparisons are one two-sided inequality.** A box on a port is one relation:

    @equation
    def x1_is_between_1_and_5(x1: float) -> bool:
        return 1.0 <= x1 <= 5.0

Python evaluates `a <= b <= c` as `a <= b and b <= c`, which needs a Python boolean, so
today the decorator fails ("Symbolic trees cannot be used as Python booleans"). Bilt
already reads an equation's source to rewrite `if` and `match`, so it can read a chained
comparison as the interval it means. Every comparison in the chain must be an
inequality pointing the same way (`<`/`<=`, or `>`/`>=`): `a <= b >= c` and chains
containing `==` are rejected, since they don't state an interval.

**`equation` (decorator).** The same as `bilt.equation`, except that it raises
`ProposalNotImplementedError` for a relation other than `==`, for a chained comparison,
and for an equation
returning a `Connection` (see `_connectors.py`); it exists so a module can import a
single `equation` for all its relations.
"""

import annotationlib
import ast
import inspect
import textwrap
import typing

import bilt
from bilt_proposals._connectors import Connection
from bilt_proposals._errors import not_implemented

if typing.TYPE_CHECKING:
    import collections.abc

    from bilt.core._equation import BasicEquation


def equation[R, **P](function: collections.abc.Callable[P, R]) -> BasicEquation[R, P]:
    """Decorate a function returning an equality or an inequality between ports, or a `Connection`."""
    returned = annotationlib.get_annotations(function, format=annotationlib.Format.FORWARDREF).get("return")
    if returned is Connection or typing.get_origin(returned) is Connection:
        not_implemented(f"an @equation returning a Connection ({getattr(function, '__name__', function)})")
    if _returns_a_chained_comparison(function):
        not_implemented(f"an @equation returning a chained comparison ({getattr(function, '__name__', function)})")
    declared = bilt.equation(function)
    tree = declared.__bilt_equation_tree__
    if tree.is_relation and not tree.is_equality:
        not_implemented(f"an @equation returning {tree.operator} ({declared.__bilt_name__})")
    return declared


def _returns_a_chained_comparison(function: collections.abc.Callable[..., object]) -> bool:
    """Whether `function` returns a comparison with more than one operator, such as `a <= x <= b`."""
    try:
        source = textwrap.dedent(inspect.getsource(function))
    except OSError, TypeError:
        return False
    return any(
        isinstance(node, ast.Return) and isinstance(node.value, ast.Compare) and len(node.value.ops) > 1
        for node in ast.walk(ast.parse(source))
    )
