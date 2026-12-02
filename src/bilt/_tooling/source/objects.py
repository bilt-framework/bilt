"""Shared conservative recognition of explicitly known Bilt object kinds."""

import ast
import typing
from collections import Counter
from contextlib import contextmanager

from bilt._tooling.source.lexical import (
    FunctionReturn,
    InferredKind,
    LexicalVisitor,
    SystemClass,
    SystemValue,
    TypeAliasEvidence,
    import_entries,
)
from bilt._tooling.source.obsolete_api import QUANTITY_KINDS, QUANTITY_TENSOR, TENSOR

if typing.TYPE_CHECKING:
    import symtable
    from collections.abc import Generator

    from bilt._tooling.source.lexical import Binding, ValueKind

OBJECTS = frozenset(
    {
        *QUANTITY_KINDS,
        "bilt.Implementation",
        "bilt.Number",
        "bilt.Tensor",
        "bilt.PYTHON_BACKEND",
        "bilt.JAX_BACKEND",
        "bilt.equation",
        "bilt.transform",
        "bilt.tensor",
        "bilt.Domain",
        "bilt.Dim",
        "bilt.CoordinateAxis",
        "bilt.Axis",
    }
)
_FACTORIES = {
    **{name: name for name in OBJECTS},
    "bilt.tensor": "bilt.Tensor",
    "bilt.domain": "bilt.Domain",
    "bilt.as_domain": "bilt.Domain",
    "bilt.dim": "bilt.Dim",
    "bilt.axis": "bilt.Axis",
    "bilt.coordinate_axis": "bilt.CoordinateAxis",
    "bilt.symbolic.dim": "bilt.Dim",
    "bilt.symbolic.axis": "bilt.Axis",
    "bilt.symbolic.domain": "bilt.Domain",
    "bilt.symbolic.as_domain": "bilt.Domain",
    "bilt.symbolic.CoordinateAxis": "bilt.CoordinateAxis",
    "bilt.symbolic.coordinate_axis": "bilt.CoordinateAxis",
}
_PROPERTIES = {
    ("bilt.Tensor", "domain"): "bilt.Domain",
    ("bilt.QuantityTensor", "domain"): "bilt.Domain",
    ("bilt.QuantityTensor", "value"): "bilt.Tensor",
}


_TENSOR_KINDS = frozenset({TENSOR, QUANTITY_TENSOR})
_ISINSTANCE_ARGS = 2
_FIELD_GUARD_BOUNDARIES = (
    ast.For,
    ast.AsyncFor,
    ast.While,
    ast.Try,
    ast.TryStar,
    ast.With,
    ast.AsyncWith,
    ast.Match,
    ast.Await,
    ast.Yield,
    ast.YieldFrom,
)


def _module_value_candidates(tree: ast.Module) -> set[str]:
    candidates: set[str] = set()
    for statement in tree.body:
        if isinstance(statement, ast.Assign):
            candidates.update(target.id for target in statement.targets if isinstance(target, ast.Name))
        elif isinstance(statement, ast.AnnAssign) and isinstance(statement.target, ast.Name):
            candidates.add(statement.target.id)
        elif isinstance(statement, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            candidates.add(statement.name)
        elif isinstance(statement, ast.TypeAlias) and isinstance(statement.name, ast.Name):
            candidates.add(statement.name.id)
    return candidates


def _stable_module_values(tree: ast.Module) -> set[str]:
    candidates = _module_value_candidates(tree)
    writes: Counter[str] = Counter()
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and isinstance(node.ctx, (ast.Store, ast.Del)):
            writes[node.id] += 1
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            writes[node.name] += 1
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            writes.update(alias.asname or alias.name.partition(".")[0] for alias in node.names)
        elif isinstance(node, ast.Global):
            writes.update(node.names)
    return {name for name in candidates if writes[name] == 1}


def _without_field_guards(binding: Binding) -> Binding:
    return SystemValue(binding.system) if isinstance(binding, SystemValue) else binding


class ObjectVisitor(LexicalVisitor):
    """Track known object kinds without turning instances into callable references."""

    def __init__(self, source: str, tree: ast.Module, *, package: str = "") -> None:
        super().__init__(source, tree, package=package)
        self.module_bindings = self.scope.bindings
        self.stable_values = _stable_module_values(tree)
        self.has_bilt_import = any(
            reference == "bilt" or reference.startswith("bilt.")
            for node in ast.walk(tree)
            if isinstance(node, (ast.Import, ast.ImportFrom))
            for _, reference, _ in import_entries(node, package)
        )

    def canonical_reference(self, reference: str) -> Binding:
        return reference

    @typing.override
    def binding(self, node: ast.expr | None) -> Binding:
        reference = super().binding(node)
        if isinstance(reference, str):
            return self.canonical_reference(reference)
        if reference is not None:
            return reference
        if isinstance(node, ast.Name) and node.id not in self.scope.bindings:
            return self._parameter_binding(node.id)
        if isinstance(node, ast.Call):
            return self._call_binding(node)
        if isinstance(node, ast.Attribute):
            return self._attribute_binding(node)
        return None

    def _attribute_binding(self, node: ast.Attribute) -> InferredKind | None:
        owner = self.binding(node.value)
        if isinstance(owner, SystemValue):
            return owner.field_kind(node.attr)
        if isinstance(owner, InferredKind) and (result := _PROPERTIES.get((owner.name, node.attr))) is not None:
            return InferredKind(result)
        return None

    def _call_binding(self, node: ast.Call) -> ValueKind | None:
        if (
            isinstance(node.func, ast.Attribute)
            and node.func.attr in {"convert_to", "cast_to"}
            and isinstance(owner := self.binding(node.func.value), InferredKind)
            and owner.name in QUANTITY_KINDS
        ):
            return owner
        callee = self.binding(node.func)
        if isinstance(callee, FunctionReturn):
            return callee.kind
        if isinstance(callee, SystemClass):
            return SystemValue(callee)
        if isinstance(callee, str) and (result := _FACTORIES.get(callee)) is not None:
            return InferredKind(result)
        return None

    def _parameter_binding(self, name: str) -> InferredKind | None:
        members = self.scope.parameter_members.get(name, set())
        if len(members) == 1 and members <= OBJECTS:
            return InferredKind(next(iter(members)))
        return InferredKind("bilt.Quantity") if members and members <= QUANTITY_KINDS else None

    @typing.override
    def annotation_binding(self, node: ast.expr | None) -> ValueKind | None:
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            try:
                return self.annotation_binding(ast.parse(node.value, mode="eval").body)
            except SyntaxError:
                return None
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.BitOr):
            left = self.annotation_binding(node.left)
            right = self.annotation_binding(node.right)
            if (
                isinstance(left, InferredKind)
                and isinstance(right, InferredKind)
                and {left.name, right.name} <= QUANTITY_KINDS
            ):
                return InferredKind("bilt.Quantity")
        if (
            isinstance(node, ast.Subscript)
            and self.resolve(node.value) == "typing.Annotated"
            and isinstance(node.slice, ast.Tuple)
            and node.slice.elts
        ):
            return self.annotation_binding(node.slice.elts[0])
        return self._named_annotation(node)

    def _named_annotation(self, node: ast.expr | None) -> ValueKind | None:
        binding = self.binding(node)
        if isinstance(binding, TypeAliasEvidence):
            return binding.kind
        if isinstance(binding, SystemClass):
            return SystemValue(binding)
        return InferredKind(binding) if isinstance(binding, str) and binding in OBJECTS else None

    @typing.override
    def union_members(self, node: ast.expr | None) -> set[str]:
        members = super().union_members(node)
        if not members and isinstance(kind := self.annotation_binding(node), InferredKind):
            return {kind.name}
        return members

    def _guard_key(self, value: ast.expr) -> tuple[str, str | None] | None:
        if isinstance(value, ast.Name):
            scope = self.scope
            if value.id in scope.parameter_members or (
                value.id in scope.bindings and (scope.allowed is None or value.id in scope.allowed)
            ):
                return value.id, None
        if isinstance(value, ast.Attribute) and isinstance(value.value, ast.Name):
            owner = self.binding(value.value)
            if isinstance(owner, SystemValue) and owner.field_kind(value.attr) is not None:
                return value.value.id, value.attr
        return None

    def _tensor_guard(self, test: ast.expr) -> dict[tuple[str, str | None], InferredKind]:
        """Recognise unshadowed isinstance checks on visible values and system fields."""
        if (
            not isinstance(test, ast.Call)
            or not self.is_builtin_call(test, "isinstance")
            or len(test.args) != _ISINSTANCE_ARGS
            or test.keywords
        ):
            return {}
        value, target = test.args
        key = self._guard_key(value)
        targets = target.elts if isinstance(target, ast.Tuple) else (target,)
        kinds = {self.resolve(item) for item in targets}
        if key is None or not kinds or not kinds <= _TENSOR_KINDS:
            return {}
        # Both tensor protocols share the domain and named-axis methods.
        kind = QUANTITY_TENSOR if kinds == {QUANTITY_TENSOR} else TENSOR
        return {key: InferredKind(kind)}

    def _pure_condition(self, test: ast.expr) -> bool:
        """Bound compound analysis to conditions without arbitrary executable calls."""
        if isinstance(test, ast.BoolOp):
            return all(self._pure_condition(value) for value in test.values)
        if isinstance(test, ast.UnaryOp) and isinstance(test.op, ast.Not):
            return self._pure_condition(test.operand)
        return isinstance(test, (ast.Name, ast.Constant)) or bool(self._tensor_guard(test))

    def _condition_evidence(self, test: ast.expr, *, truth: bool) -> dict[tuple[str, str | None], InferredKind]:
        if isinstance(test, ast.UnaryOp) and isinstance(test.op, ast.Not):
            return self._condition_evidence(test.operand, truth=not truth)
        if not isinstance(test, ast.BoolOp):
            return self._tensor_guard(test) if truth else {}
        if not self._pure_condition(test):
            return {}
        first, *rest = test.values
        evidence = self._condition_evidence(first, truth=truth)
        require_all = isinstance(test.op, ast.And) == truth
        for value in rest:
            other = self._condition_evidence(value, truth=truth)
            if require_all:
                evidence.update(other)
            else:
                evidence = {key: kind for key, kind in evidence.items() if other.get(key) == kind}
        return evidence

    def _narrowed_bindings(self, test: ast.expr, *, truth: bool) -> dict[str, Binding]:
        bindings: dict[str, Binding] = {}
        for (name, field), kind in self._condition_evidence(test, truth=truth).items():
            if field is None:
                bindings[name] = kind
                continue
            owner = bindings.get(name, self.scope.bindings.get(name))
            if isinstance(owner, SystemValue):
                fields = dict(owner.narrowed)
                fields[field] = kind
                bindings[name] = SystemValue(owner.system, tuple(fields.items()))
        return bindings

    @typing.override
    @contextmanager
    def condition_guard(self, test: ast.expr, *, truth: bool) -> Generator[None]:
        narrowed = self._narrowed_bindings(test, truth=truth)
        scope = self.scope
        allowed = scope.allowed
        previous = {name: scope.bindings[name] for name in narrowed if name in scope.bindings}
        scope.bindings.update(narrowed)
        if allowed is not None:
            scope.allowed = allowed | narrowed.keys()
        try:
            yield
        finally:
            for name, kind in narrowed.items():
                # Keep assignments for the lexical control-flow join.
                if scope.bindings.get(name) is kind:
                    if name in previous:
                        scope.bindings[name] = previous[name]
                    else:
                        scope.bindings.pop(name, None)
            scope.allowed = allowed

    def _narrow_tensor(self, test: ast.expr, *, truth: bool) -> None:
        narrowed = self._narrowed_bindings(test, truth=truth)
        self.scope.bindings.update(narrowed)
        if self.scope.allowed is not None:
            self.scope.allowed = self.scope.allowed | narrowed.keys()

    def _forget_field_guards(self) -> None:
        """Discard temporary field evidence at operations that may change values."""
        for name, binding in self.scope.bindings.items():
            if isinstance(binding, SystemValue) and binding.narrowed:
                self.scope.bindings[name] = SystemValue(binding.system)

    @typing.override
    def visit(self, node: ast.AST) -> None:
        boundary = isinstance(node, _FIELD_GUARD_BOUNDARIES)
        if boundary:
            self._forget_field_guards()
        super().visit(node)
        if boundary or self._may_change_fields(node):
            self._forget_field_guards()

    def _may_change_fields(self, node: ast.AST) -> bool:
        if isinstance(node, ast.Call):
            return not (self.is_builtin_call(node, "isinstance") or self._axis_names_read(node))
        return isinstance(node, (ast.Attribute, ast.Subscript)) and isinstance(node.ctx, (ast.Store, ast.Del))

    def _axis_names_read(self, node: ast.Call) -> bool:
        """Recognise read-only materialisation of names from a known Bilt domain."""
        if not self.is_builtin_call(node, "tuple") or node.keywords or len(node.args) != 1:
            return False
        match node.args[0]:
            case ast.GeneratorExp(
                elt=ast.Call(args=[ast.Name(id=argument)], keywords=[]) as conversion,
                generators=[
                    ast.comprehension(
                        target=ast.Name(id=target),
                        iter=ast.Attribute(attr="dims" | "axes", value=domain),
                        ifs=[],
                        is_async=0,
                    )
                ],
            ):
                return (
                    argument == target
                    and target != "str"
                    and self.is_builtin_call(conversion, "str")
                    and self.object_kind(domain) == "bilt.Domain"
                )
            case _:
                return False

    @typing.override
    def visit_Assert(self, node: ast.Assert) -> None:
        self.generic_visit(node)
        self._narrow_tensor(node.test, truth=True)

    @typing.override
    def visit_If(self, node: ast.If) -> None:
        super().visit_If(node)
        # Only the false path reaches the following statement.
        if not node.orelse and len(node.body) == 1 and isinstance(node.body[0], (ast.Return, ast.Raise)):
            self._narrow_tensor(node.test, truth=False)

    @typing.override
    def function_binding(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> Binding:
        # Limit evidence to direct, stable module helpers, not methods, generators,
        # async functions, or functions whose decorators may change their result.
        if (
            not isinstance(node, ast.FunctionDef)
            or node not in self.tree.body
            or node.name not in self.stable_values
            or node.decorator_list
            or any(isinstance(item, (ast.Yield, ast.YieldFrom)) for item in ast.walk(node))
        ):
            return None
        kind = self.annotation_binding(node.returns)
        if kind is None:
            kind = self._forwarded_system(node)
        return FunctionReturn(kind) if kind is not None else None

    def _forwarded_system(self, node: ast.FunctionDef) -> SystemValue | None:
        """Resolve the terminal factory call of a supported wrapper."""
        name = self._forwarded_factory_name(node)
        if name is None:
            return None
        callee = self.scope.bindings.get(name)
        if isinstance(callee, str):
            callee = self.canonical_reference(callee)
        if isinstance(callee, SystemClass):
            return SystemValue(callee)
        if isinstance(callee, FunctionReturn) and isinstance(callee.kind, SystemValue):
            return SystemValue(callee.kind.system)
        return None

    def _forwarded_factory_name(self, node: ast.FunctionDef) -> str | None:
        """Require a single terminal call through a stable module-level binding."""
        if not (isinstance(node.returns, ast.Name) and node.returns.id == "object" and self.builtin_visible("object")):
            return None
        *prefix, last = node.body
        if not (
            isinstance(last, ast.Return) and isinstance(last.value, ast.Call) and isinstance(last.value.func, ast.Name)
        ):
            return None
        name = last.value.func.id
        table = self.lexical.function(node)
        if table is None or name not in table.get_identifiers() or not table.lookup(name).is_global():
            return None
        if not all(self._factory_setup(statement, table) for statement in prefix):
            return None
        if name not in self.lexical.globals_for(node, table) and name not in self.stable_values:
            return None
        return name if self.lexical.global_in_children(name) else None

    @staticmethod
    def _factory_setup(statement: ast.stmt, table: symtable.SymbolTable) -> bool:
        """Accept only docstrings and ordinary local setup assignments."""
        if isinstance(statement, ast.Expr):
            return isinstance(statement.value, ast.Constant) and isinstance(statement.value.value, str)
        return isinstance(statement, ast.Assign) and all(
            isinstance(target, ast.Name)
            and table.lookup(target.id).is_local()
            and not table.lookup(target.id).is_global()
            for target in statement.targets
        )

    def _system_class(self, node: ast.ClassDef) -> SystemClass | None:
        """Collect explicit fields from a simple, stable Bilt system declaration."""
        if (
            node not in self.tree.body
            or node.name not in self.stable_values
            or node.bases
            or node.type_params
            or len(node.decorator_list) != 1
            or self.resolve(node.decorator_list[0]) != "bilt.system"
            or any(
                keyword.arg != "metaclass" or self.resolve(keyword.value) != "bilt.Interface"
                for keyword in node.keywords
            )
        ):
            return None
        fields: dict[str, InferredKind] = {}
        seen: set[str] = set()
        for statement in node.body:
            if isinstance(statement, ast.Pass) or (
                isinstance(statement, ast.Expr) and isinstance(statement.value, ast.Constant)
            ):
                continue
            if not isinstance(statement, ast.AnnAssign) or not isinstance(statement.target, ast.Name):
                return None
            name = statement.target.id
            if name in seen:
                return None
            seen.add(name)
            kind = self.annotation_binding(statement.annotation)
            if isinstance(kind, InferredKind):
                fields[name] = kind
        return SystemClass(tuple(fields.items()))

    @typing.override
    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        kind = self._system_class(node)
        super().visit_ClassDef(node)
        if kind is not None:
            self.scope.bindings[node.name] = kind

    @typing.override
    def visit_TypeAlias(self, node: ast.TypeAlias) -> None:
        self.generic_visit(node)
        if (
            isinstance(node.name, ast.Name)
            and node in self.tree.body
            and node.name.id in self.stable_values
            and not node.type_params
            and (kind := self.annotation_binding(node.value)) is not None
        ):
            self.scope.bindings[node.name.id] = TypeAliasEvidence(kind)

    def object_kind(self, node: ast.expr) -> str | None:
        binding = self.binding(node)
        if isinstance(binding, InferredKind):
            return binding.name
        return binding if isinstance(binding, str) else None

    @typing.override
    def function_bindings(
        self, node: ast.FunctionDef | ast.AsyncFunctionDef | ast.Lambda, table: symtable.SymbolTable
    ) -> dict[str, Binding]:
        bindings = super().function_bindings(node, table)
        bindings.update(
            {
                name: _without_field_guards(self.module_bindings[name])
                for name in self.stable_values.intersection(self.module_bindings)
                if name not in table.get_identifiers() or table.lookup(name).is_global()
            }
        )
        if not isinstance(node, ast.Lambda):
            self._bind_system_parameters(node, table, bindings)
        return bindings

    def _bind_system_parameters(
        self, node: ast.FunctionDef | ast.AsyncFunctionDef, table: symtable.SymbolTable, bindings: dict[str, Binding]
    ) -> None:
        stable = self._parameter_members(node, table)
        for argument in (*node.args.posonlyargs, *node.args.args, *node.args.kwonlyargs):
            if argument.arg in stable and isinstance(kind := self.annotation_binding(argument.annotation), SystemValue):
                bindings[argument.arg] = kind

    @typing.override
    def local_names(self, node: ast.FunctionDef | ast.AsyncFunctionDef, table: symtable.SymbolTable) -> set[str]:
        return super().local_names(node, table) | {
            name
            for name in table.get_identifiers()
            if table.lookup(name).is_local()
            and table.lookup(name).is_assigned()
            and not table.lookup(name).is_imported()
        }
