"""Extract symbolic linear systems from blocks of primitive equations."""

__all__ = ["BiltLinearBlockError", "LinearBlock", "extract_linear_block", "extract_qualified_linear_block"]

import dataclasses
import typing

from bilt.core._equation import BasicEquation
from bilt.core._errors import BiltAnalysisError
from bilt.core._structural_analysis._compiler_session import block_compiler_scope
from bilt.core._structural_analysis._plan import PlanBlock, PlanStep
from bilt.symbolic._algebra._affine import AffineAnalysisError, as_affine, subtract_affine
from bilt.symbolic._algebra._expr_ops import BINARY_ARG_COUNT, negate, zero

if typing.TYPE_CHECKING:
    from collections.abc import Iterable, Iterator

    from bilt.core._structural_analysis._compiler_session import BlockCompilerSession
    from bilt.core._structural_analysis._qualified_block import QualifiedBlock, QualifiedEquation
    from bilt.symbolic._native_ir import AffineFailure
    from bilt.symbolic._tree import Tree


class BiltLinearBlockError(BiltAnalysisError):
    """A block has no supported affine extraction.

    This does not prove mathematical nonlinearity or rule out other execution
    strategies. The original affine-analysis error is retained as the cause.
    """


@dataclasses.dataclass(frozen=True)
class LinearBlock:
    """Symbolic ``coefficients @ unknowns = rhs``, retaining the source block.

    Local columns and rows follow sorted output order. Qualified blocks
    preserve the explicit column and row order supplied by the caller.
    Coefficients and right-hand sides contain no block unknowns, but may depend
    nonlinearly on external inputs. No rank, numerical or tensor-shape analysis
    is performed here.
    """

    block: PlanBlock | QualifiedBlock
    unknowns: tuple[str, ...]
    coefficients: tuple[tuple[Tree, ...], ...]
    rhs: tuple[Tree, ...]

    @property
    def row_steps(self) -> tuple[PlanStep, ...]:
        """Return the original matched steps corresponding to the matrix rows."""
        if not isinstance(self.block, PlanBlock):
            message = "Qualified linear rows retain their sources in block.rows, rather than local plan steps."
            raise TypeError(message)
        return tuple(sorted(self.block.steps, key=lambda step: step.output))

    @property
    def inputs(self) -> frozenset[str]:
        """Return external dependencies retained from the source block."""
        return self.block.inputs


@dataclasses.dataclass(frozen=True, slots=True)
class _EquationRow:
    """A validated equality with its original row identity and diagnostic label."""

    source: PlanStep | QualifiedEquation
    tree: Tree
    label: str


@dataclasses.dataclass(frozen=True, slots=True)
class _BlockInput:
    """The algebraic compiler boundary, independent of any numerical backend.

    The ordered sources retain original equation identity (and instance path
    for qualified rows). The caller's block is retained for translating results.
    """

    block: PlanBlock | QualifiedBlock
    unknowns: tuple[str, ...]
    sources: tuple[PlanStep | QualifiedEquation, ...]

    @classmethod
    def from_block(cls, block: PlanBlock | QualifiedBlock) -> typing.Self:
        if isinstance(block, PlanBlock):
            steps = tuple(sorted(block.steps, key=lambda step: step.output))
            unknowns = tuple(step.output for step in steps)
            if len(set(unknowns)) != len(steps):
                message = "Cannot extract a linear block with duplicate output assignments."
                raise BiltLinearBlockError(message)
            return cls(block, unknowns, steps)

        if len(block.rows) != len(block.unknowns):
            message = "A qualified linear solve requires equally many primitive rows and unknowns."
            raise BiltLinearBlockError(message)
        return cls(block, block.unknowns, block.rows)

    def validated_rows(self) -> Iterator[_EquationRow]:
        """Validate rows in extraction order, retaining existing diagnostics."""
        seen: set[int] = set()
        for row in self.sources:
            if isinstance(row, PlanStep):
                equation = row.operation
                if not isinstance(equation, BasicEquation):
                    message = (
                        f"Cannot extract a linear block for {row.output!r}: "
                        f"{type(equation).__name__} is not a primitive equation."
                    )
                    raise BiltLinearBlockError(message)
                if id(equation) in seen:
                    message = f"Cannot use equation {equation.__bilt_name__!r} more than once in a linear block."
                    raise BiltLinearBlockError(message)
                seen.add(id(equation))
                if row.output not in equation.__bilt_parameters__:
                    message = f"Equation {equation.__bilt_name__!r} does not declare block output {row.output!r}."
                    raise BiltLinearBlockError(message)
                tree = equation.__bilt_equation_tree__
                label = equation.__bilt_name__
            else:
                tree = row.tree
                label = row.label

            if not tree.is_equality or len(tree.args) != BINARY_ARG_COUNT:
                message = f"Equation {label!r} is not a binary equality."
                raise BiltLinearBlockError(message)
            yield _EquationRow(row, tree, label)

    def extract(
        self,
        rows: Iterable[_EquationRow],
    ) -> LinearBlock:
        """Extract ordered rows using the reference Python implementation."""
        coefficients = []
        rhs = []
        symbols = frozenset(self.unknowns)
        for row in rows:
            try:
                form = subtract_affine(
                    as_affine(row.tree.left, symbols),
                    as_affine(row.tree.right, symbols),
                )
            except AffineAnalysisError as error:
                raise self.affine_error(row) from error
            coefficients.append(tuple(form.coefficients.get(name, zero()) for name in self.unknowns))
            rhs.append(negate(form.constant))
        return LinearBlock(self.block, self.unknowns, tuple(coefficients), tuple(rhs))

    def affine_error(self, row: _EquationRow) -> BiltLinearBlockError:
        unknown_label = "block unknowns" if isinstance(self.block, PlanBlock) else "unknowns"
        message = (
            f"Cannot extract a supported affine form for equation {row.label!r} with {unknown_label} {self.unknowns!r}."
        )
        return BiltLinearBlockError(message)


def _native_affine_error(failure: AffineFailure, unknowns: tuple[str, ...]) -> AffineAnalysisError:
    """Format a definite rejection against the original offending source tree."""
    kind, tree = failure
    if kind == "nonlinear":
        return AffineAnalysisError(f"Expression is nonlinear in {sorted(unknowns)!r}: {tree!s}.")
    if kind == "unsupported":
        return AffineAnalysisError(f"Unsupported symbol-dependent expression: {tree!s}.")
    message = f"Unexpected native affine diagnostic: {kind!r}."
    raise RuntimeError(message)


def _extract_prepared(prepared: _BlockInput, rows: list[_EquationRow], compiler: BlockCompilerSession) -> LinearBlock:
    result = compiler.classify(tuple(row.tree for row in rows), prepared.unknowns)
    if result is not None:
        if result.affine is not None:
            coefficients, rhs = result.affine
            return LinearBlock(prepared.block, prepared.unknowns, coefficients, rhs)
        for row, failure in zip(rows, result.affine_failures, strict=True):
            if failure is None:
                continue
            if failure[0] == "fallback":
                break
            raise prepared.affine_error(row) from _native_affine_error(failure, prepared.unknowns)

    # Only indeterminate analysis needs Python arithmetic. Do not replay a
    # definite rejection; it already identifies the precise failing subtree.
    return prepared.extract(rows)


def _extract_block(block: PlanBlock | QualifiedBlock) -> LinearBlock:
    prepared = _BlockInput.from_block(block)
    with block_compiler_scope() as compiler:
        if not compiler.native_affine:
            return prepared.extract(prepared.validated_rows())

        # Native analysis of a valid prefix retains the lazy reference
        # ordering, even if a subsequent source row is malformed.
        rows: list[_EquationRow] = []
        try:
            rows.extend(prepared.validated_rows())
        except BiltLinearBlockError:
            if rows:
                _extract_prepared(prepared, rows, compiler)
            raise
        return _extract_prepared(prepared, rows, compiler)


def extract_linear_block(block: PlanBlock) -> LinearBlock:
    """Extract coefficients from original equalities without isolating them.

    Only primitive equation steps are supported. Transforms and opaque subsystem
    routes are rejected; child equations must be expanded and qualified by the
    caller before they can participate in a joint linear system.

    Unsupported affine expressions raise ``BiltLinearBlockError``. Zero rows
    and linearly dependent equations are retained for later solve diagnostics.
    The active compiler session selects the private affine strategy.
    """
    return _extract_block(block)


def extract_qualified_linear_block(block: QualifiedBlock) -> LinearBlock:
    """Extract a square pointwise affine system from source-preserving qualified rows."""
    return _extract_block(block)
