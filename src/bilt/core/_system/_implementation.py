from bilt.core._system._lowering_and_lifting import generate_lifting_plan, lift_output, lower_inputs
from bilt.core._tensors._tensor_alignment import generate_alignment_plan

__all__ = ["Implementation"]

import contextlib
import dataclasses
import itertools
import types
import typing

from bilt.core._equation import BasicEquation
from bilt.core._errors import BiltAnalysisError
from bilt.core._evaluation_context import EvaluationContext, current_evaluation
from bilt.core._evaluation_request import EvaluationRequest
from bilt.core._port import mangle_inputs, mangle_name
from bilt.core._structural_analysis._causalization_block_solver._backend import CausalizationStructuralAnalyzer
from bilt.core._structural_analysis._causalization_block_solver._errors import BiltExecutionPlanError
from bilt.core._structural_analysis._causalization_block_solver._structural_scope import StructuralAnalysis
from bilt.core._sub_system import SubSystemConstituent
from bilt.core._system._dimensional_unification import check_dimensional_consistency
from bilt.core._system._errors import (
    BiltSubSystemConflictError,
    BiltSubSystemMismatchedImplementationError,
    BiltSubSystemMissingImplementationError,
    BiltSubSystemNameCollisionError,
    BiltSubSystemUnreferencedEntryError,
)
from bilt.core._system._input_validation import validate_inputs
from bilt.core._system._intermediate_reuse import reuse_plan_outputs
from bilt.core._tensors._tensors import _TensorBase
from bilt.symbolic._domains import Domain

if typing.TYPE_CHECKING:
    import collections.abc

    from bilt._backend import Backend, BackendCallable, BackendCase
    from bilt.core._interface import Interface
    from bilt.core._model_constituent import BiltModelConstituent
    from bilt.core._port_declaration import PortDeclaration
    from bilt.core._structural_analysis import StructuralAnalyser
    from bilt.symbolic._axes import Axis, Coordinate


_implementation_namespaces = itertools.count()


@dataclasses.dataclass(frozen=True)
class _CompilationRequest:
    output: str
    input_domains: frozenset[tuple[str, Domain]]
    backend: Backend
    expose_intermediates: bool
    reused_ports: frozenset[str] = frozenset()


@dataclasses.dataclass(frozen=True)
class _CompilationContext:
    canonical_order: Domain
    coordinate_signature: tuple[
        tuple[Axis, tuple[Coordinate, ...]],
        ...,
    ]
    planning_path: tuple[str, ...] = ()


class Implementation:
    """Register a collection of transforms as an implementation of a system."""

    def __init__(
        self,
        system: Interface,
        components: collections.abc.Iterable[BiltModelConstituent],
        *,
        internal_implementations: collections.abc.Mapping[str, Implementation] | None = None,
    ) -> None:
        self._system: Interface = system
        self._axis_namespace = f"{system.__bilt_name__}:{next(_implementation_namespaces)}"
        named_components = {component.__bilt_name__: component for component in components}

        internal = internal_implementations or {}

        sub_systems = _build_sub_system_constituents(named_components, internal)
        _validate_sub_systems(named_components, internal, sub_systems)
        self._components: types.MappingProxyType[str, BiltModelConstituent] = types.MappingProxyType(
            named_components | sub_systems
        )
        check_dimensional_consistency(system, self._components.values())
        self._port_declarations: dict[str, PortDeclaration] = {
            port: declaration
            for component in self._components.values()
            for port, declaration in component.__bilt_port_declarations__.items()
        } | system.__bilt_port_declarations__
        self._evaluation_cache: dict[
            _CompilationRequest,
            dict[_CompilationContext, BackendCallable],
        ] = {}
        self._plan_cache: dict[
            tuple[str, frozenset[tuple[str, Domain]], Backend, _CompilationContext], BackendCase
        ] = {}
        self._multi_plan_cache: dict[
            tuple[tuple[str, ...], frozenset[tuple[str, Domain]], Backend, _CompilationContext], BackendCase
        ] = {}
        self._multi_callable_cache: dict[
            tuple[tuple[str, ...], frozenset[tuple[str, Domain]], Backend, _CompilationContext, tuple[str, ...]],
            BackendCallable,
        ] = {}
        self._structural_analysis: StructuralAnalysis | None = None
        self._analysers: dict[Backend, StructuralAnalyser] = {}
        system.__bilt_system_registry__.add(self)

    @property
    def system(self) -> Interface:
        return self._system

    def structural_analysis(self) -> StructuralAnalysis:
        """Return backend-independent analysis of this implementation's structure."""
        if self._structural_analysis is None:
            self._structural_analysis = StructuralAnalysis(tuple(self._components.values()))
        return self._structural_analysis

    def analyser_for(self, backend: Backend) -> StructuralAnalyser:
        """The structural analyser for this implementation's components under ``backend``."""
        analyser = self._analysers.get(backend)
        if analyser is None:
            analyser = CausalizationStructuralAnalyzer(tuple(self._components.values()), backend)
            self._analysers[backend] = analyser
        return analyser

    def evaluate(self, inputs: dict[str, object], output: str, backend: Backend) -> object:
        """Calculate one output without retaining intermediate results."""
        return self._evaluate(inputs, output, backend, expose_intermediates=False)[output]

    def _evaluate_with_intermediates(
        self,
        inputs: dict[str, object],
        output: str,
        backend: Backend,
        *,
        cached: dict[str, object] | None = None,
    ) -> dict[str, object]:
        """Retain computed ports while keeping original inputs structurally authoritative."""
        return self._evaluate(inputs, output, backend, expose_intermediates=True, cached=cached)

    def _evaluate(
        self,
        inputs: dict[str, object],
        output: str,
        backend: Backend,
        *,
        expose_intermediates: bool,
        cached: dict[str, object] | None = None,
    ) -> dict[str, object]:
        validate_inputs(self._system.__bilt_name__, self._port_declarations, inputs)
        with EvaluationContext() as evaluation:
            evaluation.domains.bind_all(inputs.values())
            if output in inputs:
                return {output: inputs[output]}
            request = EvaluationRequest(
                output=output,
                input_domains={
                    name: value.domain if isinstance(value, _TensorBase) else Domain.scalar()
                    for name, value in inputs.items()
                },
            )
            available = frozenset(cached or {}) if expose_intermediates else frozenset()
            backend_callable = self.get_evaluation(
                request, backend, expose_intermediates=expose_intermediates, available_intermediates=available
            )
            parameters = set(backend_callable.parameters)
            # Only pass cached ports consumed by the validated, pruned plan.
            reused = {name: value for name, value in (cached or {}).items() if mangle_name(name) in parameters}
            required_inputs = {
                name: value for name, value in inputs.items() if mangle_name(name) in parameters
            } | reused
            return self._execute_callable(backend_callable, backend, required_inputs, output=output)

    def _execute_callable(
        self,
        compiled: BackendCallable,
        backend: Backend,
        required_inputs: dict[str, object],
        *,
        output: str,
    ) -> dict[str, object]:
        """Align, execute and lift using the same canonical order as the compiled plan."""
        evaluation = current_evaluation()
        scope = (
            evaluation.generated_execution_scope(compiled.generated_axes)
            if compiled.generated_axes
            else contextlib.nullcontext(evaluation)
        )
        with scope as execution:
            if any(
                isinstance(value, _TensorBase) and not set(value.domain.axes).issubset(execution.canonical_order.axes)
                for value in required_inputs.values()
            ):
                message = "Cannot align cached values with axes outside the compiled plan."
                raise BiltAnalysisError(message)
            lowered = lower_inputs(required_inputs)
            aligned = backend.apply_alignment(lowered, generate_alignment_plan(required_inputs))
            backend_inputs = mangle_inputs(aligned)
            if compiled.outputs is not None:
                raw_outputs = compiled.evaluate_outputs(backend_inputs)
                domains = {item.port: item.domain for item in compiled.outputs}
            else:
                raw_outputs = {output: compiled.evaluate(backend_inputs)}
                domains = {output: typing.cast("Domain", compiled.output_domain)}
            computed = {
                name: lift_output(value, generate_lifting_plan(domains[name], self._port_declarations.get(name)))
                for name, value in raw_outputs.items()
            }
            validate_inputs(self._system.__bilt_name__, self._port_declarations, computed)
            execution.domains.bind_all(computed.values())
            return computed

    def _evaluate_many_with_intermediates(
        self,
        inputs: dict[str, object],
        outputs: tuple[str, ...],
        backend: Backend,
        *,
        cached: dict[str, object] | None = None,
    ) -> dict[str, object]:
        """Jointly plan and evaluate outputs with a shared intermediate cache."""
        targets = tuple(dict.fromkeys(outputs))
        if not targets:
            return {}
        validate_inputs(self._system.__bilt_name__, self._port_declarations, inputs)
        with EvaluationContext() as evaluation:
            evaluation.domains.bind_all(inputs.values())
            known = inputs | (cached or {})
            missing = tuple(target for target in targets if target not in known)
            if not missing:
                return {}
            if len(missing) == 1:
                return self._evaluate_with_intermediates(inputs, missing[0], backend, cached=cached)

            request = EvaluationRequest(
                output=missing[0],
                input_domains={
                    name: value.domain if isinstance(value, _TensorBase) else Domain.scalar()
                    for name, value in inputs.items()
                },
            )
            context = _CompilationContext(
                canonical_order=evaluation.canonical_order,
                coordinate_signature=evaluation.domains.coordinate_signature(),
                planning_path=evaluation.planning_path,
            )
            key = (missing, frozenset(request.input_domains.items()), backend, context)
            plan = self._multi_plan_cache.get(key)
            if plan is None:
                analyser = self.analyser_for(backend)
                if isinstance(analyser, CausalizationStructuralAnalyzer) and hasattr(analyser, "analyse_many"):
                    # An incompatible joint matching can still have valid
                    # independent routes; the existing cache provides fallback.
                    with contextlib.suppress(BiltExecutionPlanError), self._planning_scope():
                        plan = analyser.analyse_many(request, missing)
                if plan is None:
                    return self._fallback_multi_targets(inputs, missing, backend, cached=cached)
                self._multi_plan_cache[key] = plan

            case = reuse_plan_outputs(plan, frozenset(cached or {}), required_ports=missing)
            compile_key = (*key, tuple(item.name for item in case.intermediates))
            callable_ = self._multi_callable_cache.get(compile_key)
            if callable_ is None:
                callable_ = backend.chain_case(dataclasses.replace(case, expose_intermediates=True))
                self._multi_callable_cache[compile_key] = callable_

            parameters = set(callable_.parameters)
            required_inputs = {name: value for name, value in inputs.items() if mangle_name(name) in parameters} | {
                name: value for name, value in (cached or {}).items() if mangle_name(name) in parameters
            }
            return self._execute_callable(callable_, backend, required_inputs, output=missing[0])

    def _fallback_multi_targets(
        self,
        inputs: dict[str, object],
        targets: tuple[str, ...],
        backend: Backend,
        *,
        cached: dict[str, object] | None = None,
    ) -> dict[str, object]:
        """Retain intermediate results but use independent, validated routes."""
        discovered = dict(cached or {})
        computed: dict[str, object] = {}
        for target in targets:
            if target in discovered:
                continue
            step = self._evaluate_with_intermediates(inputs, target, backend, cached=discovered)
            if target not in step:
                msg = f"Evaluating {target!r} did not produce the requested value."
                raise RuntimeError(msg)
            if collisions := step.keys() & (inputs.keys() | discovered.keys()):
                msg = f"Evaluating {target!r} recomputed available ports: {sorted(collisions)}."
                raise RuntimeError(msg)
            computed.update(step)
            discovered.update(step)
        return computed

    def _planning_scope(self) -> contextlib.AbstractContextManager[None]:
        evaluation = current_evaluation()
        if evaluation.planning_path:
            return contextlib.nullcontext()
        return evaluation.planning_scope(self._axis_namespace)

    def get_evaluation(
        self,
        request: EvaluationRequest,
        backend: Backend,
        *,
        expose_intermediates: bool = False,
        available_intermediates: frozenset[str] = frozenset(),
    ) -> BackendCallable:
        evaluation = current_evaluation()
        compilation_context = _CompilationContext(
            canonical_order=evaluation.canonical_order,
            coordinate_signature=evaluation.domains.coordinate_signature(),
            planning_path=evaluation.planning_path,
        )
        plan_key = (request.output, frozenset(request.input_domains.items()), backend, compilation_context)
        planned_case = self._plan_cache.get(plan_key)
        if planned_case is None:
            with self._planning_scope():
                planned_case = self.analyser_for(backend).analyse(request)
            self._plan_cache[plan_key] = planned_case

        case = reuse_plan_outputs(planned_case, available_intermediates) if expose_intermediates else planned_case
        computed_names = {item.backend_name for item in case.outputs}
        reused_ports = frozenset(
            item.port
            for item in planned_case.outputs
            if item.backend_name in case.parameters and item.backend_name not in computed_names
        )
        compilation_request = _CompilationRequest(
            output=request.output,
            input_domains=frozenset(request.input_domains.items()),
            backend=backend,
            expose_intermediates=expose_intermediates,
            reused_ports=reused_ports,
        )
        cached_evaluations = self._evaluation_cache.get(compilation_request)
        if cached_evaluations is not None:
            cached = cached_evaluations.get(compilation_context)
            if cached is not None:
                return cached

        # A single-result plan has nothing extra to retain. Keep its backend
        # callable single-valued to avoid tuple creation and output mapping.
        expose_outputs = expose_intermediates and len(case.outputs) > 1
        backend_callable = backend.chain_case(dataclasses.replace(case, expose_intermediates=expose_outputs))
        if planned_case.intermediates:
            output_domain = next(
                operation.output_domain
                for operation in reversed(planned_case.intermediates)
                if operation.name == planned_case.return_name
            )
        else:
            output_domain = request.input_domains[request.output]
        backend_callable.output_domain = output_domain
        self._evaluation_cache.setdefault(compilation_request, {})[compilation_context] = backend_callable
        return backend_callable

    def __enter__(self) -> typing.Self:
        self._system.__bilt_system_implementation_default__.append(self)
        return self

    def __exit__(self, *_: object) -> None:
        self._system.__bilt_system_implementation_default__.pop()

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Implementation):
            return NotImplemented

        return self.system == other.system and self._components == other._components

    def __hash__(self) -> int:
        return hash(
            (
                self.system,
                frozenset(self._components.items()),
            )
        )

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(system={self.system}, transforms={frozenset(self._components.values())!r})"


def _required_sub_system_interfaces(
    components: collections.abc.Iterable[BiltModelConstituent],
) -> dict[str, Interface]:
    """Read off the equations which interface each sub-system they have as a parameter ."""
    required: dict[str, Interface] = {}
    for component in components:
        if isinstance(component, BasicEquation):
            for name, interface in component.__bilt_sub_systems__.items():
                declared = required.setdefault(name, interface)
                if declared is not interface:
                    raise BiltSubSystemConflictError(name, declared.__bilt_name__, interface.__bilt_name__)
    return required


def _build_sub_system_constituents(
    components: collections.abc.Mapping[str, BiltModelConstituent],
    internal_implementations: collections.abc.Mapping[str, Implementation],
) -> dict[str, SubSystemConstituent]:
    """Collect the sub-systems into `SubSystemConstituents` ensuring no name collisions."""
    constituents = {
        name: constituent for name, constituent in components.items() if isinstance(constituent, SubSystemConstituent)
    }
    for name, implementation in internal_implementations.items():
        if name in components:
            raise BiltSubSystemNameCollisionError(name)
        constituents[name] = SubSystemConstituent(name=name, implementation=implementation)
    return constituents


def _validate_sub_systems(
    components: collections.abc.Mapping[str, BiltModelConstituent],
    internal_implementations: collections.abc.Mapping[str, Implementation],
    sub_systems: collections.abc.Mapping[str, SubSystemConstituent],
) -> None:
    """Validate we have exactly as many internal sub-systems as we need."""
    required_interfaces = _required_sub_system_interfaces(components.values())

    for name, interface in required_interfaces.items():
        constituent = sub_systems.get(name)
        if constituent is None:
            raise BiltSubSystemMissingImplementationError(
                name, interface.__bilt_name__, sorted(internal_implementations)
            )
        if constituent.interface is not interface:
            raise BiltSubSystemMismatchedImplementationError(
                name, interface.__bilt_name__, constituent.interface.__bilt_name__
            )

    for name in internal_implementations:
        if name not in required_interfaces:
            raise BiltSubSystemUnreferencedEntryError(name, sorted(required_interfaces))
