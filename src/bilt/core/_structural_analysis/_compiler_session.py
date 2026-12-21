"""Request-local symbolic compiler ownership, shared by planning and lowering."""

import contextlib
import contextvars
import typing
from collections import OrderedDict

if typing.TYPE_CHECKING:
    from collections.abc import Generator

    from bilt.symbolic._native_ir import AffineRows, NativeBlockClassification, NativeEquationForest, OperatorFailure
    from bilt.symbolic._tree import Tree

_MAX_FORESTS = 16
_MAX_CLASSIFICATIONS_PER_FOREST = 4
# Do not retain a dense matrix larger than this per cached formulation.
_MAX_CACHED_CELLS = 65_536


class _CachedBlockForest:
    """Retain a native forest and a small cache of completed classifications.

    Equation trees are immutable and interned. The distinct roots identify
    mathematical rows, not their source equations. The caller retains and
    validates source identity, instance path, and every row's multiplicity.
    """

    def __init__(self, equations: tuple[Tree, ...]) -> None:
        from bilt.symbolic._native_ir import NativeEquationForest  # noqa: PLC0415 - lazy native compiler import

        self.roots = tuple(dict.fromkeys(equations))
        self.indices = {root: index for index, root in enumerate(self.roots)}
        self.compiler: NativeEquationForest = NativeEquationForest.from_equations(self.roots)
        self.classifications: OrderedDict[tuple[str, ...], NativeBlockClassification | None] = OrderedDict()
        self.operator_verdicts: OrderedDict[tuple[str, ...], tuple[OperatorFailure | None, ...]] = OrderedDict()

    def operator_errors(
        self, equations: tuple[Tree, ...], unknowns: tuple[str, ...]
    ) -> tuple[OperatorFailure | None, ...]:
        # Reuse the combined classification when it already validated tensors;
        # otherwise query the same graph without constructing affine forms.
        classification = self.classifications.get(unknowns)
        if classification is not None and classification.operator_errors:
            self.classifications.move_to_end(unknowns)
            result = classification.operator_errors
        elif unknowns in self.operator_verdicts:
            self.operator_verdicts.move_to_end(unknowns)
            result = self.operator_verdicts[unknowns]
        else:
            result = self.compiler.operator_errors(unknowns)
            self.operator_verdicts[unknowns] = result
            if len(self.operator_verdicts) > _MAX_CLASSIFICATIONS_PER_FOREST:
                self.operator_verdicts.popitem(last=False)
        return result if equations == self.roots else tuple(result[self.indices[row]] for row in equations)

    def classify(self, equations: tuple[Tree, ...], unknowns: tuple[str, ...]) -> NativeBlockClassification | None:
        if unknowns in self.classifications:
            self.classifications.move_to_end(unknowns)
            result = self.classifications[unknowns]
        else:
            result = self.compiler.classify(unknowns)
            if self.compiler.supported_payloads and (
                result is None or result.affine is None or len(self.roots) * len(unknowns) <= _MAX_CACHED_CELLS
            ):
                self.classifications[unknowns] = result
                if len(self.classifications) > _MAX_CLASSIFICATIONS_PER_FOREST:
                    self.classifications.popitem(last=False)
        if result is None or equations == self.roots:
            return result

        # Reapply the caller's row order, including repeated source trees.
        return result.reordered(tuple(self.indices[row] for row in equations))


class BlockCompilerSession:
    """Own native forests and backend-independent classification results for one request."""

    def __init__(self, *, native_affine: bool) -> None:
        self.native_affine = native_affine
        self._forests: OrderedDict[frozenset[Tree], _CachedBlockForest] = OrderedDict()

    def extract_affine(self, equations: tuple[Tree, ...], unknowns: tuple[str, ...]) -> AffineRows | None:
        """Strict affine extraction, sharing the block classification."""
        result = self.classify(equations, unknowns)
        return result.affine if result is not None else None

    def classify(self, equations: tuple[Tree, ...], unknowns: tuple[str, ...]) -> NativeBlockClassification | None:
        """Reuse identical source forests across matching, planning and realisation."""
        return self._forest(equations).classify(equations, unknowns)

    def operator_errors(
        self, equations: tuple[Tree, ...], unknowns: tuple[str, ...]
    ) -> tuple[OperatorFailure | None, ...]:
        """Reuse native tensor validation independently of the affine strategy."""
        return self._forest(equations).operator_errors(equations, unknowns)

    def _forest(self, equations: tuple[Tree, ...]) -> _CachedBlockForest:
        key = frozenset(equations)
        if key in self._forests:
            self._forests.move_to_end(key)
            forest = self._forests[key]
        else:
            forest = _CachedBlockForest(equations)
            self._forests[key] = forest
            if len(self._forests) > _MAX_FORESTS:
                self._forests.popitem(last=False)
        return forest


_session: contextvars.ContextVar[BlockCompilerSession | None] = contextvars.ContextVar(
    "bilt_block_compiler_session", default=None
)


def current_block_compiler() -> BlockCompilerSession | None:
    return _session.get()


@contextlib.contextmanager
def block_compiler_scope(*, native_affine: bool | None = None) -> Generator[BlockCompilerSession]:
    """Share a compiler with nested analyses and release it when the request ends.

    The native strategy is the default. The private reference strategy is
    retained for differential tests and comparative benchmarks, selected at
    the outer scope, not separately by planning and lowering. The cache contains only immutable symbolic
    evidence: numerical domains, failure knowledge, callables and values are
    deliberately not cached here.
    """
    existing = _session.get()
    if existing is not None:
        if native_affine is not None and native_affine != existing.native_affine:
            message = "Cannot change the block compiler strategy within an active request."
            raise ValueError(message)
        yield existing
        return

    session = BlockCompilerSession(native_affine=native_affine is not False)
    token = _session.set(session)
    try:
        yield session
    finally:
        _session.reset(token)
