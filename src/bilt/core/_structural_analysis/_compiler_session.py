"""Request-local symbolic compiler ownership, shared by planning and lowering."""

import contextlib
import contextvars
import typing
from collections import OrderedDict

if typing.TYPE_CHECKING:
    from collections.abc import Generator

    from bilt.symbolic._native_ir import AffineRows, NativeAffineForest
    from bilt.symbolic._tree import Tree

_MAX_FORESTS = 16
_MAX_FORMS_PER_FOREST = 4
# Do not retain a dense matrix larger than this per cached formulation.
_MAX_CACHED_CELLS = 65_536


class _CachedAffineForest:
    """Retain a native forest and a small cache of completed affine forms.

    Equation trees are immutable and interned. The distinct roots identify
    mathematical rows, not their source equations. The caller retains and
    validates source identity, instance path, and every row's multiplicity.
    """

    def __init__(self, equations: tuple[Tree, ...]) -> None:
        from bilt.symbolic._native_ir import NativeAffineForest  # noqa: PLC0415 - lazy native compiler import

        self.roots = tuple(dict.fromkeys(equations))
        self.indices = {root: index for index, root in enumerate(self.roots)}
        self.compiler: NativeAffineForest = NativeAffineForest.from_equations(self.roots)
        self.forms: OrderedDict[tuple[str, ...], AffineRows | None] = OrderedDict()

    def extract(self, equations: tuple[Tree, ...], unknowns: tuple[str, ...]) -> AffineRows | None:
        if unknowns in self.forms:
            self.forms.move_to_end(unknowns)
            result = self.forms[unknowns]
        else:
            result = self.compiler.extract(unknowns)
            if self.compiler.supported_payloads and (
                result is None or len(self.roots) * len(unknowns) <= _MAX_CACHED_CELLS
            ):
                self.forms[unknowns] = result
                if len(self.forms) > _MAX_FORMS_PER_FOREST:
                    self.forms.popitem(last=False)
        if result is None or equations == self.roots:
            return result

        # Reapply the caller's row order, including repeated source trees.
        coefficients, rhs = result
        indices = tuple(self.indices[row] for row in equations)
        return tuple(coefficients[index] for index in indices), tuple(rhs[index] for index in indices)


class BlockCompilerSession:
    """Own native forests and backend-independent affine results for one request."""

    def __init__(self, *, native_affine: bool) -> None:
        self.native_affine = native_affine
        self._forests: OrderedDict[frozenset[Tree], _CachedAffineForest] = OrderedDict()

    def extract_affine(self, equations: tuple[Tree, ...], unknowns: tuple[str, ...]) -> AffineRows | None:
        """Reuse identical source forests across matching, planning and realisation."""
        key = frozenset(equations)
        if key in self._forests:
            self._forests.move_to_end(key)
            forest = self._forests[key]
        else:
            forest = _CachedAffineForest(equations)
            self._forests[key] = forest
            if len(self._forests) > _MAX_FORESTS:
                self._forests.popitem(last=False)
        return forest.extract(equations, unknowns)


_session: contextvars.ContextVar[BlockCompilerSession | None] = contextvars.ContextVar(
    "bilt_block_compiler_session", default=None
)


def current_block_compiler() -> BlockCompilerSession | None:
    return _session.get()


@contextlib.contextmanager
def block_compiler_scope(*, native_affine: bool | None = None) -> Generator[BlockCompilerSession]:
    """Share a compiler with nested analyses and release it when the request ends.

    The experimental strategy is selected at the outer scope, not separately
    by planning and lowering. The cache contains only immutable symbolic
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

    session = BlockCompilerSession(native_affine=native_affine is True)
    token = _session.set(session)
    try:
        yield session
    finally:
        _session.reset(token)
