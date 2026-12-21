"""Baselines for symbolic operations ahead of the native compiler migration."""

import dataclasses
import typing
from contextlib import ExitStack
from unittest.mock import patch

import pytest
from benchmark_trials import benchmark_trials
from pytest_benchmark.fixture import BenchmarkFixture  # noqa: TC002 - runtime fixture resolution

from bilt import Domain, Implementation, Interface, Tensor, axis, equation, field, system
from bilt._backend._python._backend import PYTHON_BACKEND
from bilt.core._evaluation_context import EvaluationContext
from bilt.core._evaluation_request import EvaluationRequest
from bilt.core._structural_analysis import _realize as realizer
from bilt.core._structural_analysis._block_classification import classify_coupled_block
from bilt.core._structural_analysis._linear_block import extract_qualified_linear_block
from bilt.core._structural_analysis._linear_operator import LinearOperatorBlock
from bilt.core._structural_analysis._qualified_block import QualifiedBlock, QualifiedEquation
from bilt.core._symbolic_boundary import symbol_names
from bilt.symbolic._algebra._affine import as_affine
from bilt.symbolic._atoms import ADD, INV, MUL, NEG
from bilt.symbolic._compiler_session import symbolic_compiler_scope
from bilt.symbolic._differentiation import jvp_tree
from bilt.symbolic._expressions import Expr
from bilt.symbolic._isolation import _isolate as isolation
from bilt.symbolic._isolation._isolate import _isolate_affine_reference, _isolate_reference, isolate
from bilt.symbolic._native_ir import NativeEquationForest, NativeExpressionGraph
from bilt.symbolic._tree import Tree, equality_tree, int_tree, symbol_tree
from bilt.symbolic._walk import count_occurrences, subtrees

if typing.TYPE_CHECKING:
    from collections.abc import Callable

    from bilt._backend import BackendCallable
    from bilt.core._structural_analysis._linear_block import LinearBlock
    from bilt.symbolic._algebra._affine import AffineForm
    from bilt.symbolic._isolation._types import IsolatedTree
    from bilt.symbolic._native_ir import NativeBlockClassification


@dataclasses.dataclass
class _SymbolicTrial[T]:
    operation: Callable[[], T]
    verify: Callable[[T], None]
    results: list[T] = dataclasses.field(default_factory=list)
    checked: bool = False
    resources: ExitStack = dataclasses.field(default_factory=ExitStack)

    def analyse(self) -> None:
        self.results.append(self.operation())

    def check(self) -> dict[str, object]:
        assert len(self.results) == 1
        self.verify(self.results[0])
        self.checked = True
        return {}

    def close(self) -> None:
        self.results.clear()
        self.resources.close()


def _measure[T](  # noqa: PLR0913 - explicit benchmark metadata
    benchmark: BenchmarkFixture,
    request: pytest.FixtureRequest,
    prepare: Callable[[], _SymbolicTrial[T]],
    *,
    operation: str,
    size: int,
    scope: str,
) -> None:
    benchmark.group = "symbolic-" + operation
    benchmark.extra_info.update(
        operation=operation,
        size=size,
        timing_scope=scope,
        isolation="fresh trial per round; shared interpreter and weak interners; no global cache reset",
    )
    benchmark_trials(benchmark, prepare, rounds=request.config.getoption("search_rounds"))


def _names(size: int) -> tuple[str, ...]:
    return tuple(f"_native_benchmark_{index}" for index in range(size))


@pytest.mark.parametrize("size", (16, 128, 1024))
@pytest.mark.parametrize("warm", (False, True), ids=("construct", "intern-hit"))
def test_symbolic_construction(
    benchmark: BenchmarkFixture, request: pytest.FixtureRequest, size: int, *, warm: bool
) -> None:
    names = _names(size)

    def build() -> Tree:
        return Tree(ADD, tuple(symbol_tree(name) for name in names))

    def prepare() -> _SymbolicTrial[Tree]:
        # Only the warm trial retains the entire input DAG before timing.
        retained = build() if warm else None

        def verify(result: Tree) -> None:
            assert result.head is ADD
            assert tuple(child.head.value for child in result.args) == names
            assert build() is result
            assert retained is None or result is retained

        return _SymbolicTrial(build, verify)

    _measure(
        benchmark,
        request,
        prepare,
        operation="intern-hit" if warm else "construct",
        size=size,
        scope="atom and tree construction; retained expression for hits only",
    )


@pytest.mark.parametrize("size", (16, 128, 1024))
@pytest.mark.parametrize("operation", ("subtrees", "occurrences"))
def test_symbolic_traversal(
    benchmark: BenchmarkFixture, request: pytest.FixtureRequest, size: int, operation: str
) -> None:
    def prepare() -> _SymbolicTrial[int]:
        target = symbol_tree("_native_benchmark_target")
        terms = tuple(Tree(MUL, (target, symbol_tree(name))) for name in _names(size))
        # Every product appears twice, but is represented by a single interned node.
        tree = Tree(ADD, terms + terms)

        expected = 2 * size + 2 if operation == "subtrees" else 2 * size

        def run() -> int:
            if operation == "subtrees":
                return len(subtrees(tree))
            return count_occurrences(tree, target)

        def verify(result: int) -> None:
            assert result == expected

        return _SymbolicTrial(run, verify)

    _measure(benchmark, request, prepare, operation=operation, size=size, scope="traversal of an existing shared DAG")


@pytest.mark.parametrize("size", (16, 128))
def test_symbolic_affine(benchmark: BenchmarkFixture, request: pytest.FixtureRequest, size: int) -> None:
    def prepare() -> _SymbolicTrial[AffineForm]:
        names = _names(size)
        coefficients = {name: int_tree(index + 2) for index, name in enumerate(names)}
        constant = int_tree(7)
        terms = tuple(Tree(MUL, (coefficient, symbol_tree(name))) for name, coefficient in coefficients.items())
        tree = Tree(ADD, (*terms, constant))
        unknowns = frozenset(names)

        def verify(result: AffineForm) -> None:
            assert result.coefficients == coefficients
            assert result.constant is constant

        return _SymbolicTrial(lambda: as_affine(tree, unknowns), verify)

    _measure(benchmark, request, prepare, operation="affine", size=size, scope="affine extraction from an existing sum")


@pytest.mark.parametrize("size", (16, 128))
def test_symbolic_isolation(benchmark: BenchmarkFixture, request: pytest.FixtureRequest, size: int) -> None:
    def prepare() -> _SymbolicTrial[IsolatedTree]:
        target = symbol_tree("_native_benchmark_target")
        rhs = symbol_tree("_native_benchmark_rhs")
        terms = tuple(symbol_tree(name) for name in _names(size))
        equation = equality_tree(Tree(ADD, (target, *terms)), rhs)
        expression = Expr(target)

        def verify(result: IsolatedTree) -> None:
            # Expected rearrangement: target = rhs - sum(terms).
            expected = Tree(ADD, (rhs, Tree(NEG, (Tree(ADD, terms),))))
            assert result.as_tree() is equality_tree(target, expected)

        return _SymbolicTrial(lambda: isolate(equation, expression), verify)

    _measure(benchmark, request, prepare, operation="isolation", size=size, scope="isolation from an existing equality")


def _isolation_resources(*, reference: bool, inverse: bool = False) -> ExitStack:
    resources = ExitStack()
    if reference and inverse:
        resources.enter_context(patch.object(realizer, "isolate", _isolate_reference))
    elif reference:
        resources.enter_context(patch.object(isolation, "_isolate_affine", _isolate_affine_reference))
    return resources


@pytest.mark.parametrize("size", (2, 16, 128))
@pytest.mark.parametrize("reference", (True, False), ids=("reference", "native"))
def test_native_affine_isolation(
    benchmark: BenchmarkFixture, request: pytest.FixtureRequest, size: int, *, reference: bool
) -> None:
    """Compare complete repeated-target isolation, including simplification and transfer."""

    def prepare() -> _SymbolicTrial[IsolatedTree]:
        target = symbol_tree("_native_isolation_target")
        rhs = symbol_tree("_native_isolation_rhs")
        coefficients = tuple(symbol_tree(name) for name in _names(size))
        equation = equality_tree(Tree(ADD, tuple(Tree(MUL, (target, a)) for a in coefficients)), rhs)
        expression = Expr(target)
        expected = equality_tree(target, Tree(MUL, (rhs, Tree(INV, (Tree(ADD, coefficients),)))))

        def verify(result: IsolatedTree) -> None:
            assert result.as_tree() is expected

        return _SymbolicTrial(
            lambda: isolate(equation, expression), verify, resources=_isolation_resources(reference=reference)
        )

    benchmark.extra_info["strategy"] = "reference" if reference else "native"
    _measure(
        benchmark,
        request,
        prepare,
        operation="repeated-target-isolation",
        size=size,
        scope="complete isolate from an existing equality, including import and RHS translation",
    )


@pytest.mark.parametrize("size", (0, 1, 8, 32))
@pytest.mark.parametrize("reference", (True, False), ids=("reference", "native"))
def test_native_inverse_isolation(
    benchmark: BenchmarkFixture, request: pytest.FixtureRequest, size: int, *, reference: bool
) -> None:
    """Compare full inverse-rule isolation from a leaf through nested inversions."""

    def prepare() -> _SymbolicTrial[IsolatedTree]:
        target = symbol_tree("_native_inverse_target")
        rhs = symbol_tree("_native_inverse_rhs")
        expression = Expr(target)
        lhs = target
        for index, name in enumerate(_names(size)):
            lhs = Tree(ADD if index % 2 == 0 else MUL, (lhs, symbol_tree(name)))
        equation = equality_tree(lhs, rhs)
        expected = _isolate_reference(equation, expression).as_tree()

        def verify(result: IsolatedTree) -> None:
            assert result.as_tree() is expected

        isolator = _isolate_reference if reference else isolate
        return _SymbolicTrial(lambda: isolator(equation, expression), verify)

    benchmark.extra_info["strategy"] = "reference" if reference else "native"
    _measure(
        benchmark,
        request,
        prepare,
        operation="inverse-rule-isolation",
        size=size,
        scope="complete single-occurrence isolation of an existing equality",
    )


@system
class _AffineIsolationModel(metaclass=Interface):
    x: float = field()
    y: float = field()
    a: float = field()
    b: float = field()
    c: float = field()
    d: float = field()


@equation
def _affine_isolation_balance(x: float, a: float, b: float, c: float, d: float) -> bool:
    return a * x + b == c * x + d


@equation
def _affine_isolation_link(x: float, y: float, a: float) -> bool:
    return y + a * y == x


@equation
def _inverse_isolation_balance(x: float, a: float, b: float, c: float, d: float) -> bool:
    return a * (x + b) == c + d


@equation
def _inverse_isolation_link(x: float, y: float, a: float, b: float) -> bool:
    return a * y + b == x


@pytest.mark.parametrize("output", ("x", "y"), ids=("direct", "chained"))
@pytest.mark.parametrize("reference", (True, False), ids=("reference", "native"))
def test_scalar_affine_compilation(
    benchmark: BenchmarkFixture, request: pytest.FixtureRequest, output: str, *, reference: bool
) -> None:
    """Time actual cold planning and lowering for repeated-target equations."""

    def prepare() -> _SymbolicTrial[BackendCallable]:
        model = Implementation(_AffineIsolationModel, [_affine_isolation_balance, _affine_isolation_link])
        inputs = {"a": 3.0, "b": 2.0, "c": 1.0, "d": 10.0}
        evaluation = EvaluationRequest(output=output, input_domains={name: Domain.scalar() for name in inputs})
        resources = _isolation_resources(reference=reference)
        resources.enter_context(EvaluationContext())

        def verify(compiled: BackendCallable) -> None:
            assert compiled.output_domain == Domain.scalar()
            assert compiled.evaluate(inputs) == pytest.approx(4.0 if output == "x" else 1.0)

        return _SymbolicTrial(lambda: model.get_evaluation(evaluation, PYTHON_BACKEND), verify, resources=resources)

    benchmark.extra_info["strategy"] = "reference" if reference else "native"
    _measure(
        benchmark,
        request,
        prepare,
        operation="scalar-affine-compilation",
        size=1 if output == "x" else 2,
        scope="cold Bilt planning, isolation, lowering and callable construction",
    )


@pytest.mark.parametrize("output", ("x", "y"), ids=("direct", "chained"))
@pytest.mark.parametrize("reference", (True, False), ids=("reference", "native"))
def test_scalar_inverse_compilation(
    benchmark: BenchmarkFixture, request: pytest.FixtureRequest, output: str, *, reference: bool
) -> None:
    """Time cold planning and lowering for single-occurrence scalar equations."""

    def prepare() -> _SymbolicTrial[BackendCallable]:
        model = Implementation(_AffineIsolationModel, [_inverse_isolation_balance, _inverse_isolation_link])
        inputs = {"a": 2.0, "b": 1.0, "c": 2.0, "d": 8.0}
        evaluation = EvaluationRequest(output=output, input_domains={name: Domain.scalar() for name in inputs})

        def verify(compiled: BackendCallable) -> None:
            assert compiled.output_domain == Domain.scalar()
            assert compiled.evaluate(inputs) == pytest.approx(4.0 if output == "x" else 1.5)

        with _isolation_resources(reference=reference, inverse=True) as resources:
            resources.enter_context(EvaluationContext())
            return _SymbolicTrial(
                lambda: model.get_evaluation(evaluation, PYTHON_BACKEND), verify, resources=resources.pop_all()
            )

    benchmark.extra_info["strategy"] = "reference" if reference else "native"
    _measure(
        benchmark,
        request,
        prepare,
        operation="scalar-inverse-compilation",
        size=1 if output == "x" else 2,
        scope="cold Bilt planning, inverse isolation, lowering and callable construction",
    )


type _ForestReuseResult = tuple[NativeBlockClassification | None, NativeBlockClassification | None, Tree, Tree]


@pytest.mark.parametrize("size", (1, 16, 128))
@pytest.mark.parametrize("shared", (False, True), ids=("fresh-imports", "shared-forest"))
def test_symbolic_forest_reuse(
    benchmark: BenchmarkFixture, request: pytest.FixtureRequest, size: int, *, shared: bool
) -> None:
    """Classify overlapping blocks then isolate rows, with or without request ownership."""

    def prepare() -> _SymbolicTrial[_ForestReuseResult]:
        x, y, z = (symbol_tree(f"_forest_{name}") for name in ("x", "y", "z"))
        common = Tree(ADD, tuple(symbol_tree(name) for name in _names(size)))
        rows = tuple(
            equality_tree(
                Tree(ADD, (Tree(MUL, (target, symbol_tree(f"_forest_a{index}"))), common)),
                symbol_tree(f"_forest_rhs{index}"),
            )
            for index, target in enumerate((x, y, z))
        )
        first, second = ("_forest_x", "_forest_y"), ("_forest_y", "_forest_z")
        expected = (_isolate_reference(rows[1], Expr(y)).as_tree(), _isolate_reference(rows[2], Expr(z)).as_tree())
        expected_blocks = (
            NativeEquationForest.from_equations(rows[:2]).classify(first),
            NativeEquationForest.from_equations(rows[1:]).classify(second),
        )
        assert all(block is not None and block.affine is not None for block in expected_blocks)

        def run() -> _ForestReuseResult:
            if shared:
                with symbolic_compiler_scope() as session:
                    before = session.classify(rows[:2], first)
                    after = session.classify(rows[1:], second)
                    return before, after, isolate(rows[1], Expr(y)).as_tree(), isolate(rows[2], Expr(z)).as_tree()
            before = NativeEquationForest.from_equations(rows[:2]).classify(first)
            after = NativeEquationForest.from_equations(rows[1:]).classify(second)
            return before, after, isolate(rows[1], Expr(y)).as_tree(), isolate(rows[2], Expr(z)).as_tree()

        def verify(result: _ForestReuseResult) -> None:
            assert result[:2] == expected_blocks
            assert all(actual is wanted for actual, wanted in zip(result[2:], expected, strict=True))

        return _SymbolicTrial(run, verify)

    _measure(
        benchmark,
        request,
        prepare,
        operation="cross-pass-forest-reuse",
        size=size,
        scope="two overlapping native block classifications and two scalar isolations, including all imports",
    )


@pytest.mark.parametrize("size", (16, 128))
def test_symbolic_differentiation(benchmark: BenchmarkFixture, request: pytest.FixtureRequest, size: int) -> None:
    def prepare() -> _SymbolicTrial[Tree]:
        target = symbol_tree("_native_benchmark_target")
        coefficients = tuple(symbol_tree(name) for name in _names(size))
        tree = Tree(ADD, tuple(Tree(MUL, (target, coefficient)) for coefficient in coefficients))
        tangents = {"_native_benchmark_target": int_tree(1)}

        def verify(result: Tree) -> None:
            # d(sum(target * coefficient))/d(target) = sum(coefficients).
            assert result is Tree(ADD, coefficients)

        return _SymbolicTrial(lambda: jvp_tree(tree, tangents), verify)

    _measure(
        benchmark,
        request,
        prepare,
        operation="differentiation",
        size=size,
        scope="directional derivative of an existing DAG",
    )


@pytest.mark.parametrize("size", (16, 128, 1024))
def test_native_dag_import(benchmark: BenchmarkFixture, request: pytest.FixtureRequest, size: int) -> None:
    def prepare() -> _SymbolicTrial[NativeExpressionGraph]:
        target = symbol_tree("_native_benchmark_target")
        terms = tuple(Tree(MUL, (target, symbol_tree(name))) for name in _names(size))
        tree = Tree(ADD, terms + terms)
        expected_nodes = 2 * size + 2
        expected_atoms = size + 3

        def verify(result: NativeExpressionGraph) -> None:
            assert result.dag.node_count == expected_nodes
            assert result.dag.atom_count == expected_atoms
            root = result.dag.roots[0]
            assert result.trees[root] is tree
            _, children = result.dag.node(root)
            assert children[:size] == children[size:]

        return _SymbolicTrial(lambda: NativeExpressionGraph.from_trees((tree,)), verify)

    _measure(
        benchmark,
        request,
        prepare,
        operation="native-dag-import",
        size=size,
        scope="bulk import of an existing shared DAG, including Python extraction and FFI",
    )


@pytest.mark.parametrize("size", (16, 128, 1024))
@pytest.mark.parametrize("mode", ("python", "native-reused", "native-import"))
def test_forest_dependencies(benchmark: BenchmarkFixture, request: pytest.FixtureRequest, size: int, mode: str) -> None:
    def prepare() -> _SymbolicTrial[tuple[frozenset[str], ...]]:
        names = _names(size)
        common = Tree(ADD, tuple(symbol_tree(name) for name in names))
        extra = tuple(f"_native_benchmark_root_{index}" for index in range(16))
        roots = tuple(Tree(MUL, (common, symbol_tree(name))) for name in extra)
        retained = NativeExpressionGraph.from_trees(roots) if mode == "native-reused" else None
        expected = tuple(frozenset((*names, name)) for name in extra)

        def run() -> tuple[frozenset[str], ...]:
            if mode == "python":
                return tuple(frozenset(symbol_names(root)) for root in roots)
            graph = retained if retained is not None else NativeExpressionGraph.from_trees(roots)
            return graph.symbol_dependencies()

        def verify(result: tuple[frozenset[str], ...]) -> None:
            assert result == expected

        return _SymbolicTrial(run, verify)

    _measure(
        benchmark,
        request,
        prepare,
        operation="forest-dependencies",
        size=size,
        scope=f"{mode}: 16 roots sharing a common symbolic sum, including name translation",
    )


@pytest.mark.parametrize("size", (16, 128, 1024))
@pytest.mark.parametrize("mode", ("python", "native-reused", "native-import"))
def test_forest_occurrences(benchmark: BenchmarkFixture, request: pytest.FixtureRequest, size: int, mode: str) -> None:
    def prepare() -> _SymbolicTrial[tuple[int, ...]]:
        target = symbol_tree("_native_benchmark_target")
        common = Tree(ADD, tuple(Tree(MUL, (target, symbol_tree(name))) for name in _names(size)))
        roots = tuple(Tree(ADD, (common,) * count) for count in range(1, 17))
        retained = NativeExpressionGraph.from_trees(roots) if mode == "native-reused" else None
        expected = tuple(size * count for count in range(1, 17))

        def run() -> tuple[int, ...]:
            if mode == "python":
                return tuple(count_occurrences(root, target) for root in roots)
            graph = retained if retained is not None else NativeExpressionGraph.from_trees(roots)
            return graph.occurrence_counts(target)

        def verify(result: tuple[int, ...]) -> None:
            assert result == expected

        return _SymbolicTrial(run, verify)

    _measure(
        benchmark,
        request,
        prepare,
        operation="forest-occurrences",
        size=size,
        scope=f"{mode}: 16 roots with repeated references to a common symbolic expression",
    )


@pytest.mark.parametrize("size", (16, 128, 1024))
@pytest.mark.parametrize("mode", ("native-reused", "native-import"))
def test_native_unique_traversal(
    benchmark: BenchmarkFixture, request: pytest.FixtureRequest, size: int, mode: str
) -> None:
    # Same shared DAG and result as the existing Python subtrees benchmark.
    def prepare() -> _SymbolicTrial[int]:
        target = symbol_tree("_native_benchmark_target")
        terms = tuple(Tree(MUL, (target, symbol_tree(name))) for name in _names(size))
        root = Tree(ADD, terms + terms)
        retained = NativeExpressionGraph.from_trees((root,)) if mode == "native-reused" else None
        expected = 2 * size + 2

        def run() -> int:
            graph = retained if retained is not None else NativeExpressionGraph.from_trees((root,))
            return len(graph.dag.subtrees(graph.dag.roots[0]))

        def verify(result: int) -> None:
            assert result == expected

        return _SymbolicTrial(run, verify)

    _measure(
        benchmark,
        request,
        prepare,
        operation="subtrees",
        size=size,
        scope=f"{mode}: unique traversal of the existing shared DAG, returning the number of distinct nodes",
    )


@equation
def _benchmark_balance(x: float, y: float, p: float) -> bool:
    return x + y == p


@equation
def _benchmark_difference(x: float, y: float, q: float) -> bool:
    return x - y == q


@pytest.mark.parametrize("size", (1, 8, 32))
@pytest.mark.parametrize(
    ("mode", "passes"),
    (("python", 1), ("native", 1), ("python", 3), ("native", 3), ("native-uncached", 3)),
    ids=("single-python", "single-native", "three-pass-python", "three-pass-native", "three-pass-native-uncached"),
)
def test_affine_block_boundary(
    benchmark: BenchmarkFixture, request: pytest.FixtureRequest, size: int, mode: str, passes: int
) -> None:
    """Measure the extraction seam, including native import and result translation."""

    def prepare() -> _SymbolicTrial[LinearBlock]:
        paths = tuple(f"block{index}" for index in range(size))
        rows = tuple(
            QualifiedEquation(source, (path,))
            for path in paths
            for source in (_benchmark_balance, _benchmark_difference)
        )
        unknowns = tuple(f"{path}.{name}" for path in paths for name in ("x", "y"))
        block = QualifiedBlock(rows, unknowns)
        expected_rhs = tuple(symbol_tree(f"{path}.{name}") for path in paths for name in ("p", "q"))
        one, zero = int_tree(1), int_tree(0)
        minus_one = Tree(NEG, (one,))
        expected_coefficients = tuple(
            (zero,) * (2 * pair) + (one, sign) + (zero,) * (2 * (size - pair - 1))
            for pair in range(size)
            for sign in (one, minus_one)
        )

        def verify(result: LinearBlock) -> None:
            assert result.block is block
            assert result.unknowns == unknowns
            assert result.coefficients == expected_coefficients
            assert result.rhs == expected_rhs

        def uncached() -> LinearBlock:
            with symbolic_compiler_scope(native_affine=True):
                return extract_qualified_linear_block(block)

        def run() -> LinearBlock:
            if mode == "native-uncached":
                result = uncached()
                for _ in range(passes - 1):
                    result = uncached()
                return result
            with symbolic_compiler_scope(native_affine=mode == "native"):
                result = extract_qualified_linear_block(block)
                for _ in range(passes - 1):
                    result = extract_qualified_linear_block(block)
                return result

        return _SymbolicTrial(run, verify)

    _measure(
        benchmark,
        request,
        prepare,
        operation=f"affine-block-boundary-{passes}-pass",
        size=size,
        scope=(f"{mode}: extract all coefficients and RHS from 2*size ordered qualified rows {passes} time(s)"),
    )


_NATIVE_TENSOR_AXIS = axis("native_tensor_benchmark")


@equation
def _benchmark_tensor_total(x: Tensor, y: float) -> bool:
    return x.sum(_NATIVE_TENSOR_AXIS) == y


@equation
def _benchmark_tensor_balance(x: Tensor, y: float, p: Tensor) -> bool:
    return x + y == p


@pytest.mark.parametrize("size", (1, 8, 32))
@pytest.mark.parametrize("mode", ("python", "native", "native-uncached"))
def test_tensor_block_boundary(
    benchmark: BenchmarkFixture, request: pytest.FixtureRequest, size: int, mode: str
) -> None:
    """Measure classification and source retention for repeated tensor blocks."""

    def prepare() -> _SymbolicTrial[LinearOperatorBlock]:
        paths = tuple(f"block{index}" for index in range(size))
        rows = tuple(
            QualifiedEquation(source, (path,))
            for path in paths
            for source in (_benchmark_tensor_total, _benchmark_tensor_balance)
        )
        unknowns = tuple(f"{path}.{name}" for path in paths for name in ("x", "y"))
        block = QualifiedBlock(rows, unknowns)
        expected = tuple((row.tree.left, row.tree.right) for row in block.rows)

        def classify() -> LinearOperatorBlock:
            result = classify_coupled_block(block)
            assert isinstance(result, LinearOperatorBlock)
            return result

        def run() -> LinearOperatorBlock:
            if mode == "native-uncached":

                def fresh() -> LinearOperatorBlock:
                    with symbolic_compiler_scope(native_affine=True):
                        return classify()

                fresh()
                fresh()
                return fresh()
            with symbolic_compiler_scope(native_affine=mode == "native"):
                classify()
                classify()
                return classify()

        def verify(result: LinearOperatorBlock) -> None:
            assert result.block is block
            assert result.unknowns == unknowns
            assert result.equations == expected

        return _SymbolicTrial(run, verify)

    benchmark.extra_info.update(
        affine_strategy="python" if mode == "python" else mode,
        tensor_strategy="native",
    )
    _measure(
        benchmark,
        request,
        prepare,
        operation="tensor-block-boundary-three-pass",
        size=size,
        scope=f"{mode}: classify 2*size ordered qualified tensor rows three times",
    )
