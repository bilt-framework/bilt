"""Behaviour shared by backends that run the transform AST in this Python process."""

__all__ = ["InProcessPythonMixin", "PythonIntrinsicBindings"]

import ast
import contextlib
import contextvars
import dataclasses
import typing

from bilt._backend._callable import BackendCallable
from bilt._backend._errors import BiltCompilationError, BiltUnsupportedNodeError
from bilt._backend._linear_solve import (
    LINEAR_BASIS_INTRINSIC_NAME,
    LINEAR_EXPAND_INTRINSIC_NAME,
    LINEAR_SOLVE_INTRINSIC_NAME,
    LINEAR_ZERO_INTRINSIC_NAME,
)
from bilt.core._to_ast import (
    GROUP_SUM_INTRINSIC_NAME,
    ISEL_INTRINSIC_NAME,
    MASK_AND_INTRINSIC_NAME,
    MASK_NOT_INTRINSIC_NAME,
    MASK_OR_INTRINSIC_NAME,
    MAX_INTRINSIC_NAME,
    MEAN_INTRINSIC_NAME,
    MIN_INTRINSIC_NAME,
    PROD_INTRINSIC_NAME,
    ROLL_INTRINSIC_NAME,
    SUM_INTRINSIC_NAME,
    WHERE_INTRINSIC_NAME,
)

if typing.TYPE_CHECKING:
    from collections.abc import Callable, Generator
    from types import CodeType

    from bilt.symbolic._tree import Tree

type EquationCodeKey = tuple[Tree, str, tuple[str, ...]]


@dataclasses.dataclass(frozen=True, slots=True)
class _CompiledFunction:
    code: CodeType
    name: str
    parameters: tuple[str, ...]


@dataclasses.dataclass(slots=True)
class _EquationCodeScope:
    entries: dict[EquationCodeKey, _CompiledFunction] | None


_equation_codes: contextvars.ContextVar[_EquationCodeScope | None] = contextvars.ContextVar(
    "bilt_equation_codes", default=None
)


@contextlib.contextmanager
def equation_code_scope() -> Generator[None]:
    """Reuse equation bytecode while an evaluation batch is active."""
    existing = _equation_codes.get()
    if existing is not None and existing.entries is not None:
        yield
        return

    scope = _EquationCodeScope({})
    token = _equation_codes.set(scope)
    try:
        yield
    finally:
        scope.entries = None
        _equation_codes.reset(token)


@dataclasses.dataclass(frozen=True, slots=True)
class PythonIntrinsicBindings:
    """Backend implementations of Bilt intrinsics."""

    isel: typing.Callable[..., typing.Any]
    roll: typing.Callable[..., typing.Any]
    mean: typing.Callable[..., typing.Any]
    sum: typing.Callable[..., typing.Any]
    min: typing.Callable[..., typing.Any]
    max: typing.Callable[..., typing.Any]
    prod: typing.Callable[..., typing.Any]
    where: typing.Callable[..., typing.Any]
    mask_and: typing.Callable[..., typing.Any]
    mask_or: typing.Callable[..., typing.Any]
    mask_not: typing.Callable[..., typing.Any]
    group_sum: typing.Callable[..., typing.Any] | None = None
    linear_solve: typing.Callable[..., typing.Any] | None = None

    linear_basis: typing.Callable[..., typing.Any] | None = None
    linear_expand: typing.Callable[..., typing.Any] | None = None
    linear_zero: typing.Callable[..., typing.Any] | None = None

    def namespace(self) -> dict[str, typing.Any]:
        namespace = {
            ISEL_INTRINSIC_NAME: self.isel,
            ROLL_INTRINSIC_NAME: self.roll,
            MEAN_INTRINSIC_NAME: self.mean,
            SUM_INTRINSIC_NAME: self.sum,
            MIN_INTRINSIC_NAME: self.min,
            MAX_INTRINSIC_NAME: self.max,
            PROD_INTRINSIC_NAME: self.prod,
            WHERE_INTRINSIC_NAME: self.where,
            MASK_AND_INTRINSIC_NAME: self.mask_and,
            MASK_OR_INTRINSIC_NAME: self.mask_or,
            MASK_NOT_INTRINSIC_NAME: self.mask_not,
        }
        if self.group_sum is not None:
            namespace[GROUP_SUM_INTRINSIC_NAME] = self.group_sum
        if self.linear_solve is not None:
            namespace[LINEAR_SOLVE_INTRINSIC_NAME] = self.linear_solve
        if self.linear_basis is not None:
            namespace[LINEAR_BASIS_INTRINSIC_NAME] = self.linear_basis
        if self.linear_expand is not None:
            namespace[LINEAR_EXPAND_INTRINSIC_NAME] = self.linear_expand
        if self.linear_zero is not None:
            namespace[LINEAR_ZERO_INTRINSIC_NAME] = self.linear_zero
        return namespace


class InProcessPythonMixin:
    """Rewrites the transform AST, then compiles and executes it on the host interpreter rather than out of process."""

    ast_transformer: ast.NodeTransformer
    compilation_namespace: dict[str, typing.Any]
    intrinsic_bindings: PythonIntrinsicBindings

    def transpile_linear_solve(self, function_definition: ast.FunctionDef) -> BackendCallable:
        """Compile a solve using this backend's intrinsic and compilation policy."""
        if self.intrinsic_bindings.linear_solve is None:
            message = "The selected backend does not support linear blocks."
            raise BiltUnsupportedNodeError(message)
        namespace = self.intrinsic_bindings.namespace()
        for node in ast.walk(function_definition):
            if (
                isinstance(node, ast.Name)
                and node.id in (LINEAR_BASIS_INTRINSIC_NAME, LINEAR_EXPAND_INTRINSIC_NAME, LINEAR_ZERO_INTRINSIC_NAME)
                and node.id not in namespace
            ):
                message = "The selected backend does not support joint tensor linear blocks."
                raise BiltUnsupportedNodeError(message)
        # The enclosing case is compiled as a whole. Avoid an additional
        # zero-argument JIT boundary around constant systems.
        function_definition.__dict__["_bilt_inline"] = True
        return self.transpile(function_definition)

    def transpile(self, function_definition: ast.FunctionDef) -> BackendCallable:
        """Rewrite the definition with `ast_transformer`, then compile and exec it into `compilation_namespace`."""
        compiled = self._compile_function(function_definition)
        return self._bind_function(
            compiled, typing.cast("dict[str, object]", getattr(function_definition, "_bilt_runtime_bindings", {}))
        )

    def transpile_equation(
        self, key: EquationCodeKey, make_definition: Callable[[], ast.FunctionDef]
    ) -> BackendCallable:
        """Compile a generated equation for the Python backend with fresh globals."""
        scope = _equation_codes.get()
        entries = scope.entries if scope is not None else None
        if entries is None or type(self.ast_transformer) is not ast.NodeTransformer:
            return self.transpile(make_definition())
        compiled = entries.get(key)
        if compiled is None:
            # Generated equation definitions use only the backend's namespace
            # and intrinsics, supplied separately each time the code is bound.
            compiled = self._compile_function(make_definition())
            entries[key] = compiled
        return self._bind_function(compiled, {})

    def _compile_function(self, function_definition: ast.FunctionDef) -> _CompiledFunction:
        transformed = self.ast_transformer.visit(function_definition)
        module = ast.Module(body=[transformed], type_ignores=[])
        ast.fix_missing_locations(module)

        try:
            code = compile(module, "<backend_compile>", "exec")
        except Exception as e:
            msg = f"Error when trying to compile transformed function '{function_definition.name}' threw error: {e}"
            raise BiltCompilationError(msg) from e
        return _CompiledFunction(
            code=code,
            name=function_definition.name,
            parameters=tuple(arg.arg for arg in function_definition.args.args),
        )

    def _bind_function(self, compiled: _CompiledFunction, runtime_bindings: dict[str, object]) -> BackendCallable:
        namespace: dict[str, typing.Any] = {
            **self.compilation_namespace,
            **runtime_bindings,
            **self.intrinsic_bindings.namespace(),
        }
        exec(compiled.code, namespace)  # noqa: S102
        return BackendCallable(
            name=compiled.name,
            parameters=compiled.parameters,
            callable=namespace[compiled.name],
        )
