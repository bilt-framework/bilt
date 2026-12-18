"""Extract a differential region and lower its instantaneous plans through the SCC analyser."""

import dataclasses
import functools
import operator
import typing

from bilt._backend import ODESolveBackend
from bilt._backend._callable import BackendCallable, BackendOutput
from bilt._backend._case import BackendCase
from bilt.core._deferred_gradients import resolve_deferred_gradients
from bilt.core._equation import BasicEquation
from bilt.core._errors import BiltAnalysisError, BiltDefinitionError
from bilt.core._evaluation_context import EvaluationContext, current_evaluation
from bilt.core._evaluation_request import EvaluationRequest
from bilt.core._port_declaration import PortDeclaration
from bilt.core._structural_analysis._causalization_block_solver._backend import CausalizationStructuralAnalyzer
from bilt.core._structural_analysis._causalization_block_solver._full_incidence_graph import FullIncidenceGraph
from bilt.core._structural_analysis._causalization_block_solver._structural_scope import StructuralAnalysis
from bilt.core._structural_analysis._causalization_block_solver._structural_validation import validate_structure
from bilt.core._symbolic_boundary import symbol_name, symbol_names
from bilt.symbolic._atoms import SymbolType
from bilt.symbolic._differential import (
    AT,
    DEFERRED_GRAD,
    has_automatic_gradient,
    has_deferred_gradient,
    is_automatic_gradient,
)
from bilt.symbolic._domains import Domain
from bilt.symbolic._tree import Tree, equality_tree, symbol_tree
from bilt.symbolic._walk import subtrees

if typing.TYPE_CHECKING:
    from collections.abc import Iterable, Mapping

    from bilt._backend import Backend
    from bilt.core._model_constituent import BiltModelConstituent

_PREFIX = "__bilt_ode_"
_SOLUTION = f"{_PREFIX}solution"


def _rate(state: str) -> str:
    return f"{_PREFIX}rate_{state}"


def _initial(state: str) -> str:
    return f"{_PREFIX}initial_{state}"


def _location(state: str) -> str:
    return f"{_PREFIX}location_{state}"


def _replace(tree: Tree, replacements: Mapping[Tree, Tree]) -> Tree:
    if tree in replacements:
        return replacements[tree]
    if tree.is_leaf:
        return tree
    return Tree(tree.head, tuple(_replace(child, replacements) for child in tree.args))


def _instantaneous_declaration(declaration: PortDeclaration) -> PortDeclaration:
    return dataclasses.replace(declaration, over_a_domain=False, required_domain=None)


def _rewrite(source: BasicEquation, tree: Tree, extra: Mapping[str, PortDeclaration]) -> BasicEquation:
    if any(declaration.required_domain is not None for declaration in source.__bilt_port_declarations__.values()):
        msg = "Differential equations require pointwise annotations, without explicit required domains."
        raise BiltDefinitionError(msg)
    declarations = {
        name: _instantaneous_declaration(declaration) for name, declaration in source.__bilt_port_declarations__.items()
    }
    return source.with_resolved_tree(tree, declarations | dict(extra))


@dataclasses.dataclass(frozen=True)
class ODERegion:
    """A local first-order IVP; still symbolic until an input boundary is supplied."""

    coordinate: str
    states: tuple[str, ...]
    rhs: tuple[BasicEquation, ...]
    initial: tuple[BasicEquation, ...]
    ordinary: tuple[BasicEquation, ...]
    _instantaneous_cache: dict[
        tuple[Backend, frozenset[str]], tuple[BackendCallable, BackendCallable, tuple[BasicEquation, ...]]
    ] = dataclasses.field(default_factory=dict, compare=False, repr=False)
    _independent_cache: dict[tuple[str, frozenset[str]], tuple[BasicEquation, ...] | None] = dataclasses.field(
        default_factory=dict, compare=False, repr=False
    )

    @classmethod
    def extract(cls, components: Iterable[BiltModelConstituent]) -> ODERegion | None:
        components = tuple(components)
        equations = tuple(component for component in components if isinstance(component, BasicEquation))
        conditions = {
            node for equation in equations for node in subtrees(equation.__bilt_equation_tree__) if node.head is AT
        }
        if not conditions:
            # A model without point conditions retains the existing algebraic
            # gradient semantics, independent of selector names or input rank.
            return None
        if len(equations) != len(components) or any(equation.__bilt_sub_systems__ for equation in equations):
            msg = "ODE preview requires local equations without transforms or subsystems."
            raise BiltDefinitionError(msg)
        states = {symbol_name(node.args[0]) for node in conditions}
        coordinates = {symbol_name(node.args[1]) for node in conditions}
        if len(coordinates) != 1 or states & coordinates:
            msg = "ODEs require first-order states and one distinct common independent coordinate."
            raise BiltDefinitionError(msg)
        coordinate = next(iter(coordinates))
        rates = {
            node
            for equation in equations
            for node in subtrees(equation.__bilt_equation_tree__)
            if is_automatic_gradient(node)
            and node.args[0].head.atom_type is SymbolType
            and symbol_name(node.args[0]) in states
            and symbol_name(node.args[1]) == coordinate
        }
        if {symbol_name(node.args[0]) for node in rates} != states:
            msg = "Every state initial condition requires a matching first-order grad(state, wrt=coordinate)."
            raise BiltDefinitionError(msg)
        return cls._from_equations(equations, tuple(sorted(states)), coordinate, rates)

    @classmethod
    def _from_equations(
        cls, equations: tuple[BasicEquation, ...], states: tuple[str, ...], coordinate: str, rates: set[Tree]
    ) -> ODERegion:
        rhs: list[BasicEquation] = []
        ordinary: list[BasicEquation] = []
        initial: dict[str, tuple[BasicEquation, BasicEquation]] = {}
        for equation in equations:
            tree = equation.__bilt_equation_tree__
            operations = {node for node in subtrees(tree) if node in rates or node.head is AT}
            if not tree.is_equality:
                msg = "ODE regions currently require equality equations."
                raise BiltDefinitionError(msg)
            if not operations:
                # Retain original domain constraints on ordinary equations.
                ordinary.append(equation)
            elif any(node.head is AT for node in operations):
                state, rows = _initial_rows(equation, operations, coordinate, states)
                if state in initial:
                    msg = f"Duplicate initial condition for {state!r}."
                    raise BiltDefinitionError(msg)
                initial[state] = rows
            else:
                rhs.append(_rate_row(equation, operations, coordinate))
        if set(initial) != set(states):
            msg = "Every evolving state requires exactly one initial condition."
            raise BiltDefinitionError(msg)
        return cls(
            coordinate,
            states,
            (*ordinary, *rhs),
            (*ordinary, *(row for state in states for row in initial[state])),
            tuple(ordinary),
        )

    @functools.cached_property
    def _rhs_analysis(self) -> StructuralAnalysis:
        return StructuralAnalysis(self.rhs)

    @functools.cached_property
    def _gradient_source_analysis(self) -> StructuralAnalysis:
        return StructuralAnalysis(row for row in self.ordinary if not has_deferred_gradient(row.__bilt_equation_tree__))

    def _gradient_reaches_state(self, rows: tuple[BasicEquation, ...]) -> bool:
        # An explicit symbolic boundary may expand a supplied expression
        # through ordinary sources that the request scope otherwise stops at.
        for row in rows:
            for node in subtrees(row.__bilt_equation_tree__):
                if node.head is DEFERRED_GRAD and not is_automatic_gradient(node):
                    boundary = frozenset(map(symbol_name, node.args[2:]))
                    scope = self._gradient_source_analysis.inspect(boundary, symbol_names(node.args[0]))
                    if scope.attributes & set(self.states):
                        return True
        return False

    def independent_equations(self, request: EvaluationRequest) -> tuple[BasicEquation, ...] | None:
        """Select ordinary constraints only when disconnected from differential unknowns."""
        boundary = frozenset(request.input_domains)
        key = (request.output, boundary)
        if key not in self._independent_cache:
            # Inspect before making trajectories available as inputs: doing
            # that first could hide constraints on the evolving states.
            scope = self._rhs_analysis.inspect(boundary, {request.output})
            differential = set(self.states) | {_rate(state) for state in self.states}
            rows = typing.cast("tuple[BasicEquation, ...]", scope.constraints)
            self._independent_cache[key] = (
                None if scope.attributes & differential or self._gradient_reaches_state(rows) else rows
            )
        return self._independent_cache[key]

    def algebraic_analyser(
        self,
        request: EvaluationRequest,
        equations: tuple[BasicEquation, ...],
        backend: Backend,
        *,
        allow_nonlinear: bool = False,
    ) -> CausalizationStructuralAnalyzer:
        """Plan an independent ordinary request using the usual algebraic solver."""
        resolved = self._resolve_algebraic(equations, set(request.input_domains))
        if any(has_automatic_gradient(row.__bilt_equation_tree__) for row in equations):
            # An unrelated trajectory grid is not part of a scalar gradient boundary.
            attributes = {name for row in (*equations, *resolved) for name in row.__bilt_parameters__}
            if any(not domain.is_scalar for name, domain in request.input_domains.items() if name in attributes):
                msg = "Automatic gradient resolution currently requires scalar input domains."
                raise BiltAnalysisError(msg)
        return CausalizationStructuralAnalyzer(resolved, backend, allow_nonlinear=allow_nonlinear)

    def analyse(self, request: EvaluationRequest, backend: Backend) -> BackendCase:
        """Create one outer solver operation with two ordinary scalar subplans."""
        if not isinstance(backend, ODESolveBackend):
            msg = "ODE solves require a backend with ODE capability (currently the Python backend)."
            raise BiltAnalysisError(msg)
        domains = request.input_domains
        coordinate_domain = domains.get(self.coordinate)
        if coordinate_domain is None or len(coordinate_domain.axes) != 1:
            msg = f"ODE coordinate {self.coordinate!r} must be a supplied one-dimensional tensor."
            raise BiltAnalysisError(msg)
        if current_evaluation().canonical_order != coordinate_domain:
            msg = "ODE regions currently support just one bound axis (the output coordinate)."
            raise BiltAnalysisError(msg)
        parameters = set(domains) - {self.coordinate}
        if parameters & set(self.states) or any(not domains[name].is_scalar for name in parameters):
            msg = "ODE inputs must be scalar parameters and the coordinate, not supplied states."
            raise BiltAnalysisError(msg)

        key = (backend, frozenset(parameters))
        if key not in self._instantaneous_cache:
            self._instantaneous_cache[key] = self._compile_instantaneous(parameters, backend)
        rhs, initial, ordinary = self._instantaneous_cache[key]
        case = _outer_case(request, self, rhs, initial, coordinate_domain, backend=backend)
        if request.output in self.states:
            return case
        # Ordinary downstream outputs use the regular planner over the
        # trajectories; the differential region is never reinterpreted as an
        # algebraic source. The outer cache can prune the solve if its states
        # have already been published on this instance.
        post_request = EvaluationRequest(request.output, domains | dict.fromkeys(self.states, coordinate_domain))
        post = CausalizationStructuralAnalyzer(ordinary, backend).analyse(post_request)
        return dataclasses.replace(
            case, intermediates=[*case.intermediates, *post.intermediates], outputs=(*case.outputs, *post.outputs)
        )

    def _compile_instantaneous(
        self, parameters: set[str], backend: Backend
    ) -> tuple[BackendCallable, BackendCallable, tuple[BasicEquation, ...]]:
        """Compile once per scalar boundary, independently of sample grids and target order."""
        rates = tuple(map(_rate, self.states))
        initials = tuple(map(_initial, self.states)) + tuple(map(_location, self.states))
        rhs_inputs = parameters | {self.coordinate, *self.states}
        # Resolve non-integrated gradients through ordinary algebraic rows
        # only; neither rate nor point-condition equations are source relations.
        resolved_rhs = self._resolve_algebraic(self.rhs, rhs_inputs)
        ordinary = resolved_rhs[: len(self.ordinary)]
        initial_rows = self._resolve_algebraic(self.initial[len(self.ordinary) :], parameters)
        # Inspect before fixing current states: otherwise a constraint solely
        # on evolving states would vanish from the instantaneous request.
        scope = StructuralAnalysis(resolved_rhs).inspect(parameters | {self.coordinate}, set(self.states) | set(rates))
        incidence = FullIncidenceGraph(scope.constraints)
        known = frozenset(incidence.attribute_nodes[name] for name in rhs_inputs if name in incidence.attribute_nodes)
        validate_structure(incidence.graph, frozenset(incidence.attribute_nodes.values()), known)
        init_scope = StructuralAnalysis((*ordinary, *initial_rows)).inspect(parameters, set(initials))
        if init_scope.attributes & {self.coordinate, *self.states}:
            msg = "Initial values and locations cannot depend on evolving state or coordinate values."
            raise BiltAnalysisError(msg)

        # Instantaneous scalar lowering must not inherit the trajectory axis.
        with EvaluationContext(isolated=True):
            rhs = _compile(scope.constraints, rates, rhs_inputs, backend)
            initial = _compile(init_scope.constraints, initials, parameters, backend)
        return rhs, initial, ordinary

    def _resolve_algebraic(self, rows: tuple[BasicEquation, ...], boundary: set[str]) -> tuple[BasicEquation, ...]:
        # Unique keys preserve distinct rows derived from the same initial
        # condition; only the original ordinary rows are valid sources.
        try:
            resolved = resolve_deferred_gradients(
                {f"{row.__bilt_name__}:{index}": row for index, row in enumerate(rows)},
                inputs=frozenset(boundary),
                sources=self.ordinary,
                evolving=frozenset(self.states),
            )
        except BiltDefinitionError as error:
            msg = f"Cannot resolve gradient in ODE region: {error}"
            raise BiltDefinitionError(msg) from error
        return typing.cast("tuple[BasicEquation, ...]", tuple(resolved.values()))


def _rate_row(equation: BasicEquation, operations: set[Tree], coordinate: str) -> BasicEquation:
    extras: dict[str, PortDeclaration] = {}
    replacements = {}
    declarations = equation.__bilt_port_declarations__
    for node in operations:
        state = symbol_name(node.args[0])
        name = _rate(state)
        replacements[node] = symbol_tree(name)
        if state in declarations and coordinate in declarations:
            extras[name] = PortDeclaration(declarations[state].dimensionality / declarations[coordinate].dimensionality)
    return _rewrite(equation, _replace(equation.__bilt_equation_tree__, replacements), extras)


def _initial_rows(
    equation: BasicEquation, operations: set[Tree], coordinate: str, states: tuple[str, ...]
) -> tuple[str, tuple[BasicEquation, BasicEquation]]:
    tree = equation.__bilt_equation_tree__
    if len(operations) != 1 or (node := next(iter(operations))).head is not AT or node not in (tree.left, tree.right):
        msg = "An initial condition must equate one at(state, wrt=coordinate, where=...) to its initial value."
        raise BiltDefinitionError(msg)
    state = symbol_name(node.args[0])
    value = tree.right if tree.left is node else tree.left
    location = node.args[2]
    if state not in states or (symbol_names(value) | symbol_names(location)) & {coordinate, *states}:
        msg = "Initial conditions must refer to an evolving state and depend only on fixed parameters."
        raise BiltDefinitionError(msg)
    declarations = equation.__bilt_port_declarations__
    state_decl = {_initial(state): _instantaneous_declaration(declarations[state])} if state in declarations else {}
    coord_decl = (
        {_location(state): _instantaneous_declaration(declarations[coordinate])} if coordinate in declarations else {}
    )
    return state, (
        _rewrite(equation, equality_tree(symbol_tree(_initial(state)), value), state_decl),
        _rewrite(equation, equality_tree(symbol_tree(_location(state)), location), coord_decl),
    )


def _compile(
    equations: tuple[BiltModelConstituent, ...], outputs: tuple[str, ...], inputs: set[str], backend: Backend
) -> BackendCallable:
    request = EvaluationRequest(outputs[0], {name: Domain.scalar() for name in inputs})
    analyser = CausalizationStructuralAnalyzer(equations, backend)
    case = analyser.analyse_many(request, outputs)
    selected = {output.port: output for output in case.outputs}
    if any(not selected[name].domain.is_scalar for name in outputs):
        msg = "Instantaneous ODE operations must have scalar outputs."
        raise BiltAnalysisError(msg)
    return backend.chain_case(
        dataclasses.replace(case, expose_intermediates=True, outputs=tuple(selected[name] for name in outputs))
    )


def _outer_case(  # noqa: PLR0913
    request: EvaluationRequest,
    region: ODERegion,
    rhs: BackendCallable,
    initial: BackendCallable,
    domain: Domain,
    *,
    backend: ODESolveBackend,
) -> BackendCase:
    parameters = tuple(sorted(request.input_domains))
    operation = BackendCallable(
        name=_SOLUTION,
        parameters=parameters,
        callable=functools.partial(backend.solve_ode, rhs, initial, region.states, region.coordinate, parameters),
    )
    projections = [
        BackendCallable(state, (_SOLUTION,), operator.itemgetter(index), output_domain=domain)
        for index, state in enumerate(region.states)
    ]
    return BackendCase(
        name=request.output,
        parameters=parameters,
        intermediates=[operation, *projections],
        return_name=request.output,
        outputs=tuple(BackendOutput(state, state, domain) for state in region.states),
    )
