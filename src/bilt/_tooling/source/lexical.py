"""Conservative lexical source analysis shared by Bilt tooling."""

import ast
import builtins
import symtable
import typing
from contextlib import contextmanager
from dataclasses import dataclass, replace

if typing.TYPE_CHECKING:
    from collections.abc import Generator


def import_entries(statement: ast.Import | ast.ImportFrom, package: str = "") -> Generator[tuple[str, str, str]]:
    """Yield the local name, bound reference and full imported path."""
    if isinstance(statement, ast.Import):
        for alias in statement.names:
            name = alias.asname or alias.name.partition(".")[0]
            yield name, alias.name if alias.asname else name, alias.name
        return
    module = statement.module or ""
    if statement.level:
        parts = package.split(".") if package else []
        if statement.level > len(parts):
            return
        module = ".".join((*parts[: len(parts) - statement.level + 1], *([module] if module else [])))
    for alias in statement.names:
        path = f"{module}.{alias.name}"
        yield alias.asname or alias.name, path, path


def _import_names(statement: ast.Import | ast.ImportFrom, package: str = "") -> dict[str, str]:
    return {name: reference for name, reference, _ in import_entries(statement, package) if name != "*"}


def _stable_imports(
    statements: list[ast.stmt], table: symtable.SymbolTable, node: ast.AST, package: str = ""
) -> set[str]:
    """Use only unconditional, uniquely bound imports; never infer control flow."""
    candidates = {
        name
        for statement in statements
        if isinstance(statement, (ast.Import, ast.ImportFrom))
        for name in _import_names(statement, package)
    }
    counts: dict[str, int] = {}
    for item in ast.walk(node):
        if isinstance(item, (ast.Import, ast.ImportFrom)):
            for name in _import_names(item, package):
                counts[name] = counts.get(name, 0) + 1
    return {
        name
        for name in candidates.intersection(table.get_identifiers())
        if counts[name] == 1
        and table.lookup(name).is_imported()
        and not table.lookup(name).is_assigned()
        and not table.lookup(name).is_namespace()
    }


def _written_names(node: ast.AST) -> set[str]:
    """Overapproximate names that may be rebound, including nested writes."""
    names: set[str] = set()
    for item in ast.walk(node):
        if isinstance(item, ast.Name) and isinstance(item.ctx, (ast.Store, ast.Del)):
            names.add(item.id)
        elif isinstance(item, (ast.Import, ast.ImportFrom)):
            names.update(alias.asname or alias.name.partition(".")[0] for alias in item.names)
        elif isinstance(
            item, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.ExceptHandler, ast.MatchAs, ast.MatchStar)
        ):
            if item.name is not None:
                names.add(item.name)
        elif isinstance(item, ast.MatchMapping) and item.rest is not None:
            names.add(item.rest)
    return names


def _annotation_operands(tree: ast.Module) -> set[ast.expr]:
    """Find direct union operands in annotations, not executable or metadata expressions."""
    pending: list[ast.expr] = []
    for node in ast.walk(tree):
        if isinstance(node, (ast.arg, ast.AnnAssign)) and node.annotation is not None:
            pending.append(node.annotation)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.returns is not None:
            pending.append(node.returns)
    operands: set[ast.expr] = set()
    while pending:
        node = pending.pop()
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.BitOr):
            operands.update((node.left, node.right))
            pending.extend((node.left, node.right))
    return operands


class LexicalScopes:
    """Conservative lexical bindings for source analysis, independent of runtime values."""

    def __init__(self, source: str, tree: ast.Module, *, package: str = "") -> None:
        root = symtable.symtable(source, "<source>", "exec")
        self.root = root
        self.functions: dict[tuple[str, int], list[symtable.SymbolTable]] = {}
        self.names = set(root.get_identifiers())
        self.shadowed: set[str] = set()
        self._index(root)
        globals_written = {name for node in ast.walk(tree) if isinstance(node, ast.Global) for name in node.names}
        stable = _stable_imports(tree.body, root, tree, package) - globals_written
        self.builtin_names = (
            set(dir(builtins))
            - globals_written
            - {name for name in root.get_identifiers() if root.lookup(name).is_local()}
        )
        if any(
            isinstance(node, ast.ImportFrom) and any(alias.name == "*" for alias in node.names)
            for node in ast.walk(tree)
        ):
            stable.clear()
            self.builtin_names.clear()
        imports: dict[str, str] = {}
        self.lines: dict[str, int] = {}
        for statement in tree.body:
            if isinstance(statement, (ast.Import, ast.ImportFrom)):
                imports.update(_import_names(statement, package))
                for name in _import_names(statement, package):
                    self.lines[name] = statement.lineno
        self.bindings = {name: value for name, value in imports.items() if name in stable}
        self.type_only = self._type_only_imports(tree, root, package, globals_written)
        self.annotation_operands = _annotation_operands(tree) if self.type_only else set()

    def _type_only_imports(
        self, tree: ast.Module, root: symtable.SymbolTable, package: str, globals_written: set[str]
    ) -> dict[str, tuple[str, int]]:
        """Recognise unique direct imports under a stable module-level TYPE_CHECKING guard."""
        guarded: list[ast.stmt] = []
        for statement in tree.body:
            if not isinstance(statement, ast.If) or statement.orelse:
                continue
            test = statement.test
            if isinstance(test, ast.Name):
                name, suffix = test.id, ""
            elif isinstance(test, ast.Attribute) and isinstance(test.value, ast.Name):
                name, suffix = test.value.id, f".{test.attr}"
            else:
                continue
            reference = self.bindings.get(name)
            if reference is None or reference + suffix != "typing.TYPE_CHECKING" or self.lines[name] >= test.lineno:
                continue
            guarded.extend(item for item in statement.body if isinstance(item, (ast.Import, ast.ImportFrom)))
        if not guarded:
            return {}
        stable = _stable_imports(guarded, root, tree, package) - globals_written - self.shadowed
        return {
            name: (reference, statement.lineno)
            for statement in guarded
            if isinstance(statement, (ast.Import, ast.ImportFrom))
            for name, reference in _import_names(statement, package).items()
            if name in stable
        }

    def global_in_children(self, name: str) -> bool:
        """Check that no nested compiler scope binds or captures this name locally."""

        def check(table: symtable.SymbolTable) -> bool:
            return all(
                (name not in child.get_identifiers() or child.lookup(name).is_global()) and check(child)
                for child in table.get_children()
            )

        return check(self.root)

    def _index(self, table: symtable.SymbolTable) -> None:
        for child in table.get_children():
            self.names.update(child.get_identifiers())
            self.shadowed.update(symbol.get_name() for symbol in child.get_symbols() if symbol.is_local())
            if child.get_type() == symtable.SymbolTableType.FUNCTION:
                # Python versions may expose the compiler name "<lambda>".
                name = child.get_name()
                key = ("lambda" if name == "<lambda>" else name, child.get_lineno())
                self.functions.setdefault(key, []).append(child)
            self._index(child)

    def function(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> symtable.SymbolTable | None:
        tables = self.functions.get((node.name, node.lineno), [])
        return tables[0] if len(tables) == 1 else None

    def globals_for(
        self, node: ast.FunctionDef | ast.AsyncFunctionDef | ast.Lambda, table: symtable.SymbolTable
    ) -> set[str]:
        return {
            name
            for name in self.bindings
            if self.lines[name] < node.lineno
            and (name not in table.get_identifiers() or table.lookup(name).is_global())
        }


@dataclass(frozen=True, slots=True)
class InferredKind:
    """Evidence of an object's kind, not a reference to its constructor."""

    name: str


@dataclass(frozen=True, slots=True)
class SystemClass:
    """Explicit field evidence from a Bilt system declaration."""

    fields: tuple[tuple[str, InferredKind], ...]


@dataclass(frozen=True, slots=True)
class SystemValue:
    """An instance of a recognised Bilt system, not its constructor."""

    system: SystemClass
    narrowed: tuple[tuple[str, InferredKind], ...] = ()

    def field_kind(self, name: str) -> InferredKind | None:
        """Prefer temporary guard evidence to the declared kind."""
        return dict(self.narrowed).get(name) or dict(self.system.fields).get(name)


type ValueKind = InferredKind | SystemValue


@dataclass(frozen=True, slots=True)
class TypeAliasEvidence:
    """Annotation-only evidence, not a callable constructor."""

    kind: ValueKind


@dataclass(frozen=True, slots=True)
class FunctionReturn:
    """A callable's annotated return kind, distinct from the returned object."""

    kind: ValueKind


type Binding = str | ValueKind | FunctionReturn | SystemClass | TypeAliasEvidence | None


@dataclass
class Scope:
    """Bindings and visibility for one lexical scope."""

    bindings: dict[str, Binding]
    allowed: set[str] | None
    parameter_members: dict[str, set[str]]
    builtin_names: set[str]
    in_class: bool = False


class LexicalVisitor(ast.NodeVisitor):
    """Traverse lexical scopes without importing or executing the source."""

    def __init__(self, source: str, tree: ast.Module, *, package: str = "") -> None:
        self.tree = tree
        self.package = package
        self.lexical = LexicalScopes(source, tree, package=package)
        self.scope = Scope({}, None, {}, self.lexical.builtin_names)
        self.names = self.lexical.names

    def unresolved_scope(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
        """Hook for consumers that need to report an ambiguous scope."""

    def builtin_visible(self, name: str) -> bool:
        """Return whether a builtin is unshadowed in the current scope."""
        return name in self.scope.builtin_names

    def is_builtin_call(self, node: ast.Call, *names: str) -> bool:
        """Recognise a direct call to an unshadowed builtin."""
        return isinstance(node.func, ast.Name) and node.func.id in names and self.builtin_visible(node.func.id)

    @contextmanager
    def _scope(self, scope: Scope) -> Generator[None]:
        outer = self.scope
        self.scope = scope
        try:
            yield
        finally:
            self.scope = outer

    def resolve(self, node: ast.expr | None) -> str | None:
        """Resolve references without treating inferred objects as constructors."""
        binding = self.binding(node)
        return binding if isinstance(binding, str) else None

    def annotation_reference(self, node: ast.expr) -> str | None:
        """Allow type-only evidence for direct annotation union operands only."""
        reference = self.resolve(node)
        if reference is not None or node not in self.lexical.annotation_operands:
            return reference
        return self._type_only_reference(node)

    def _type_only_reference(self, node: ast.expr) -> str | None:
        if isinstance(node, ast.Name):
            imported = self.lexical.type_only.get(node.id)
            if imported is not None and imported[1] < node.lineno:
                return imported[0]
        elif isinstance(node, ast.Attribute) and (parent := self._type_only_reference(node.value)) is not None:
            return f"{parent}.{node.attr}"
        return None

    def binding(self, node: ast.expr | None) -> Binding:
        """Resolve lexical binding evidence; subclasses may infer object kinds."""
        if isinstance(node, ast.Name):
            if self.scope.allowed is not None and node.id not in self.scope.allowed:
                return None
            return self.scope.bindings.get(node.id)
        if isinstance(node, ast.Attribute) and (parent := self.resolve(node.value)) is not None:
            return f"{parent}.{node.attr}"
        return None

    def bind_import(self, node: ast.Import | ast.ImportFrom, name: str, reference: str, path: str) -> None:  # noqa: ARG002
        """Record an import; subclasses may inspect its full path."""
        if name != "*":
            self.scope.bindings[name] = reference

    def _visit_import(self, node: ast.Import | ast.ImportFrom) -> None:
        for name, reference, path in import_entries(node, self.package):
            self.bind_import(node, name, reference, path)

    @typing.override
    def visit_Import(self, node: ast.Import) -> None:
        self._visit_import(node)

    @typing.override
    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        self._visit_import(node)

    @contextmanager
    def condition_guard(self, test: ast.expr, *, truth: bool) -> Generator[None]:  # noqa: ARG002 - subclass hook
        """Optional type evidence limited to one branch of a condition."""
        yield

    @typing.override
    def visit_IfExp(self, node: ast.IfExp) -> None:
        self.visit(node.test)
        with self.condition_guard(node.test, truth=True):
            self.visit(node.body)
        with self.condition_guard(node.test, truth=False):
            self.visit(node.orelse)

    @typing.override
    def visit_If(self, node: ast.If) -> None:
        self.visit(node.test)
        bindings = self.scope.bindings
        before = bindings.copy()
        with self.condition_guard(node.test, truth=True):
            for statement in node.body:
                self.visit(statement)
        body = bindings.copy()
        bindings.clear()
        bindings.update(before)
        with self.condition_guard(node.test, truth=False):
            for statement in node.orelse:
                self.visit(statement)
        # A reference survives the join only when both branches agree.
        for name in body.keys() | bindings.keys():
            if body.get(name) != bindings.get(name):
                bindings[name] = None

    def _invalidate(self, names: set[str]) -> None:
        # Keep unknown bindings explicit so consumers cannot fall back to prior evidence.
        if "*" in names:
            names = names | self.scope.bindings.keys()
        self.scope.bindings.update(dict.fromkeys(names))

    def _loop(self, node: ast.For | ast.AsyncFor | ast.While) -> None:
        # A for iterable is evaluated once, before the first iteration.
        if isinstance(node, (ast.For, ast.AsyncFor)):
            self.visit(node.iter)
        writes = _written_names(node)
        # The body and while condition may execute after any previous iteration.
        self._invalidate(writes)
        self.visit(node.test if isinstance(node, ast.While) else node.target)
        for statement in node.body:
            self.visit(statement)
        # The loop may execute zero times or exit before a later assignment.
        self._invalidate(writes)
        for statement in node.orelse:
            self.visit(statement)
        self._invalidate(writes)

    @typing.override
    def visit_For(self, node: ast.For) -> None:
        self._loop(node)

    @typing.override
    def visit_AsyncFor(self, node: ast.AsyncFor) -> None:
        self._loop(node)

    @typing.override
    def visit_While(self, node: ast.While) -> None:
        self._loop(node)

    def _try(self, node: ast.Try | ast.TryStar) -> None:
        writes = _written_names(node)
        for statement in node.body:
            self.visit(statement)
        # A handler can run after any prefix of the try suite. Except-star
        # handlers can also run after another handler. Do not assume either.
        for handler in node.handlers:
            self._invalidate(writes)
            self.visit(handler)
        # Preserve only evidence independent of this whole construct when
        # entering else/finally or continuing after the statement.
        for suite in (node.orelse, node.finalbody):
            self._invalidate(writes)
            for statement in suite:
                self.visit(statement)
        self._invalidate(writes)

    @typing.override
    def visit_Try(self, node: ast.Try) -> None:
        self._try(node)

    @typing.override
    def visit_TryStar(self, node: ast.TryStar) -> None:
        self._try(node)

    @typing.override
    def visit_ExceptHandler(self, node: ast.ExceptHandler) -> None:
        if node.type is not None:
            self.visit(node.type)
        if node.name is not None:
            self._invalidate({node.name})
        for statement in node.body:
            self.visit(statement)
        if node.name is not None:
            self._invalidate({node.name})

    @typing.override
    def visit_Name(self, node: ast.Name) -> None:
        if isinstance(node.ctx, (ast.Store, ast.Del)):
            self.scope.bindings[node.id] = None

    @typing.override
    def visit_Assign(self, node: ast.Assign) -> None:
        self.visit(node.value)
        reference = self.binding(node.value)
        elements = self._unpacking_bindings(node.value)
        for target in node.targets:
            self.visit(target)
            if isinstance(target, ast.Name):
                self.scope.bindings[target.id] = reference
            elif (
                isinstance(target, (ast.Tuple, ast.List))
                and elements is not None
                and len(target.elts) == len(elements)
                and all(isinstance(item, ast.Name) for item in target.elts)
            ):
                for item, binding in zip(target.elts, elements, strict=True):
                    if isinstance(item, ast.Name):
                        self.scope.bindings[item.id] = binding

    def _unpacking_bindings(self, value: ast.expr) -> tuple[Binding, ...] | None:
        """Only unpack explicit sequences without starred or assignment expressions."""
        if not isinstance(value, (ast.Tuple, ast.List)) or any(
            isinstance(item, (ast.Starred, ast.NamedExpr)) for item in ast.walk(value)
        ):
            return None
        return tuple(self.binding(item) for item in value.elts)

    @typing.override
    def visit_AnnAssign(self, node: ast.AnnAssign) -> None:
        reference = self.binding(node.value)
        self.generic_visit(node)
        if isinstance(node.target, ast.Name):
            self.scope.bindings[node.target.id] = reference or self.annotation_binding(node.annotation)

    def annotation_binding(self, node: ast.expr | None) -> Binding:  # noqa: ARG002 - subclass hook
        """Optional value-type evidence for annotated assignments."""
        return None

    def function_binding(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> Binding:  # noqa: ARG002 - subclass hook
        """Optional binding for a decorated function."""
        return None

    def function_bindings(
        self, node: ast.FunctionDef | ast.AsyncFunctionDef | ast.Lambda, table: symtable.SymbolTable
    ) -> dict[str, Binding]:
        """Bindings visible when entering a function or lambda."""
        return {name: self.lexical.bindings[name] for name in self.lexical.globals_for(node, table)}

    def local_names(self, node: ast.FunctionDef | ast.AsyncFunctionDef, table: symtable.SymbolTable) -> set[str]:
        """Names that can acquire bindings in a function body."""
        return _stable_imports(node.body, table, node, self.package)

    def union_members(self, node: ast.expr | None) -> set[str]:
        """Recognise direct union members, preserving unknown alternatives as an empty string."""
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.BitOr):
            return (self.union_members(node.left) or {""}) | (self.union_members(node.right) or {""})
        if (
            isinstance(node, ast.Subscript)
            and self.resolve(node.value) == "typing.Union"
            and isinstance(node.slice, ast.Tuple)
        ):
            return set().union(*(self.union_members(item) or {""} for item in node.slice.elts))
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            try:
                return self.union_members(ast.parse(node.value, mode="eval").body)
            except SyntaxError:
                return set()
        kind = self.resolve(node)
        return {kind} if kind is not None else set()

    def _parameter_members(
        self, node: ast.FunctionDef | ast.AsyncFunctionDef, table: symtable.SymbolTable
    ) -> dict[str, set[str]]:
        """Record direct union members of parameters without local reassignment."""
        nonlocals = {name for item in ast.walk(node) if isinstance(item, ast.Nonlocal) for name in item.names}
        arguments = (*node.args.posonlyargs, *node.args.args, *node.args.kwonlyargs)
        return {
            argument.arg: self.union_members(argument.annotation)
            for argument in arguments
            if argument.arg in table.get_identifiers()
            and not table.lookup(argument.arg).is_assigned()
            and argument.arg not in nonlocals
        }

    def _visible_builtins(self, table: symtable.SymbolTable) -> set[str]:
        return {
            name
            for name in self.lexical.builtin_names
            if name not in table.get_identifiers() or table.lookup(name).is_global()
        }

    @typing.override
    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self._function(node)

    @typing.override
    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        self._function(node)

    def _function(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
        # Defaults, decorators and annotations belong to the enclosing scope.
        for decorator in node.decorator_list:
            self.visit(decorator)
        self.visit(node.args)
        if node.returns is not None:
            self.visit(node.returns)
        self.scope.bindings[node.name] = self.function_binding(node)

        table = self.lexical.function(node)
        if table is None:
            self.unresolved_scope(node)
            return
        parameters = self._parameter_members(node, table)
        global_bindings = self.function_bindings(node, table)
        local_names = self.local_names(node, table)
        scope = Scope(global_bindings, set(global_bindings) | local_names, parameters, self._visible_builtins(table))
        with self._scope(scope):
            for statement in node.body:
                self.visit(statement)

    @typing.override
    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        for expression in (*node.decorator_list, *node.bases, *node.keywords):
            self.visit(expression)
        self.scope.bindings[node.name] = None
        scope = replace(
            self.scope, bindings=self.scope.bindings.copy(), in_class=True, parameter_members={}, builtin_names=set()
        )
        with self._scope(scope):
            for statement in node.body:
                self.visit(statement)

    @typing.override
    def visit_Lambda(self, node: ast.Lambda) -> None:
        self.visit(node.args)
        tables = self.lexical.functions.get(("lambda", node.lineno), [])
        if len(tables) != 1:
            return
        table = tables[0]
        global_bindings = self.function_bindings(node, table)
        scope = Scope(global_bindings, set(global_bindings), {}, self._visible_builtins(table))
        with self._scope(scope):
            self.visit(node.body)

    def _comprehension(self, node: ast.ListComp | ast.SetComp | ast.DictComp | ast.GeneratorExp) -> None:
        # The first iterable is evaluated in the surrounding scope; every target
        # is local to the comprehension body, including later generator targets.
        first, *rest = node.generators
        self.visit(first.iter)
        if self.scope.in_class:
            # Class suites are not closure scopes for comprehension bodies.
            return
        blocked = {
            item.id
            for generator in node.generators
            for item in ast.walk(generator.target)
            if isinstance(item, ast.Name) and isinstance(item.ctx, ast.Store)
        }
        blocked.update(
            item.target.id
            for item in ast.walk(node)
            if isinstance(item, ast.NamedExpr) and isinstance(item.target, ast.Name)
        )
        allowed = set(self.lexical.bindings) if self.scope.allowed is None else self.scope.allowed
        scope = replace(
            self.scope,
            bindings=self.scope.bindings.copy(),
            allowed=allowed - blocked,
            parameter_members={
                name: members for name, members in self.scope.parameter_members.items() if name not in blocked
            },
            builtin_names=self.scope.builtin_names - blocked,
        )
        with self._scope(scope):
            for condition in first.ifs:
                self.visit(condition)
            for generator in rest:
                self.visit(generator.iter)
                for condition in generator.ifs:
                    self.visit(condition)
            if isinstance(node, ast.DictComp):
                self.visit(node.key)
                if node.value is not None:
                    self.visit(node.value)
            else:
                self.visit(node.elt)
        for item in ast.walk(node):
            if isinstance(item, ast.NamedExpr) and isinstance(item.target, ast.Name):
                self.scope.bindings[item.target.id] = None

    @typing.override
    def visit_ListComp(self, node: ast.ListComp) -> None:
        self._comprehension(node)

    @typing.override
    def visit_SetComp(self, node: ast.SetComp) -> None:
        self._comprehension(node)

    @typing.override
    def visit_DictComp(self, node: ast.DictComp) -> None:
        self._comprehension(node)

    @typing.override
    def visit_GeneratorExp(self, node: ast.GeneratorExp) -> None:
        self._comprehension(node)
