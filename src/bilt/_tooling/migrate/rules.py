"""Migration rules for the Bilt 0.5 quantity and tensor axis API."""

import ast
import shutil
import subprocess
import sys
import typing

from bilt._tooling.migrate.cleanup import CleanupOptions, retained_import_notes
from bilt._tooling.migrate.engine import migrate as _migrate
from bilt._tooling.migrate.engine import migrate_source as _migrate_source
from bilt._tooling.migrate.renames import RenameApiRule
from bilt._tooling.migrate.review import migrate_scalar_boundary, review_quantity_shapes
from bilt._tooling.source.obsolete_api import (
    AXIS_RENAMES,
    QUANTITY_TENSOR,
    QUANTITY_TYPES,
    TENSOR,
    legacy_tensor_runtime_check,
    obsolete_constructor,
)

if typing.TYPE_CHECKING:
    from pathlib import Path

    from bilt._tooling.migrate.engine import Migration, MigrationContext, MigrationNode, MigrationRule
    from bilt._tooling.source.project import SourceSelection

_DIMENSIONS = frozenset(
    {
        "AMOUNT",
        "AREA",
        "CHARGE",
        "CONDUCTANCE",
        "CURRENCY",
        "CURRENT",
        "DIMENSIONLESS",
        "DYNAMIC_VISCOSITY",
        "ENERGY",
        "FORCE",
        "LENGTH",
        "LUMINOSITY",
        "MASS",
        "POWER",
        "PRESSURE",
        "RESISTANCE",
        "TEMPERATURE",
        "TIME",
        "VOLTAGE",
        "VOLUME",
    }
)


def _arguments(node: ast.Call, parameters: tuple[str, ...]) -> dict[str, ast.expr] | None:
    if len(node.args) > len(parameters) or any(isinstance(arg, ast.Starred) for arg in node.args):
        return None
    result = dict(zip(parameters, node.args, strict=False))
    for keyword in node.keywords:
        if keyword.arg is None or keyword.arg not in parameters or keyword.arg in result:
            return None
        result[keyword.arg] = keyword.value
    return result


def _rewrite_quantity(node: ast.Call, context: MigrationContext) -> bool:
    args = _arguments(node, ("value", "unit"))
    # Keep evaluation order: unit= before value= may have side effects.
    if args is None or tuple(args) != ("value", "unit"):
        return False
    value, unit = args.values()
    return context.editor.replace_binary(node, value, "*", unit)


def _rewrite_tensor(node: ast.Call, context: MigrationContext, kind: str) -> bool:
    scalar = kind == "bilt.Tensor.scalar"
    parameters = ("value", "unit") if scalar else ("values", "domain", "unit")
    args = _arguments(node, parameters)
    if args is None or parameters[0] not in args or (not scalar and "domain" not in args):
        return False
    if kind == QUANTITY_TENSOR and "unit" not in args:
        return False
    if b"#" in context.editor.text(node):
        return False
    factory = context.ensure_import("bilt", "tensor")
    parts = [
        (("values" if name == "value" else name).encode() + b"=" + context.editor.render(arg))
        for name, arg in args.items()
    ]
    if scalar and next(iter(args)) == "value":
        parts[0] = context.editor.render(args["value"])
    return context.editor.replace_expression(node, factory + b"(" + b", ".join(parts) + b")")


def _migrate_constructor(node: MigrationNode, context: MigrationContext) -> None:
    if not isinstance(node, ast.Call) or (kind := obsolete_constructor(node, context)) is None:
        return
    if kind in QUANTITY_TYPES and _rewrite_quantity(node, context):
        return
    if kind in {TENSOR, QUANTITY_TENSOR, "bilt.Tensor.scalar"} and _rewrite_tensor(node, context, kind):
        return
    # Number and any unsupported construction require an explicit shape decision.
    context.note(node, f"review obsolete {kind} constructor manually")


def _simplify_quantity_union(node: MigrationNode, context: MigrationContext) -> None:
    """Simplify the old scalar-or-tensor quantity union."""
    if not isinstance(node, ast.BinOp) or not isinstance(node.op, ast.BitOr):
        return
    left = context.annotation_reference(node.left)
    right = context.annotation_reference(node.right)
    if left in QUANTITY_TYPES and right == QUANTITY_TENSOR:
        context.editor.replace_expression(node, context.editor.render(node.left))
    elif right in QUANTITY_TYPES and left == QUANTITY_TENSOR:
        context.editor.replace_expression(node, context.editor.render(node.right))


def _migrate_dimensioned_tensor_annotation(node: MigrationNode, context: MigrationContext) -> None:
    """Use the dimensioned tensor protocol for explicit physical dimensions."""
    if (
        not isinstance(node, ast.Subscript)
        or context.resolve(node.value) != "typing.Annotated"
        or not isinstance(node.slice, ast.Tuple)
        or not node.slice.elts
    ):
        return
    base, *metadata = node.slice.elts
    if context.resolve(base) != TENSOR:
        return
    for item in metadata:
        path = context.resolve(item)
        if path is not None and path.startswith("bilt.units.dimensions.") and path.rsplit(".", 1)[-1] in _DIMENSIONS:
            context.editor.replace(base, context.ensure_import("bilt", "QuantityTensor"))
            return


def _tensor_runtime_review(node: ast.Call, context: MigrationContext) -> str:
    """Describe direct shape dispatch without inferring the intended unit contract."""
    parent = context.parents.get(node)
    value = node.args[0]
    if (
        isinstance(parent, ast.IfExp)
        and parent.test is node
        and isinstance(parent.body, ast.Attribute)
        and parent.body.attr in {"domain", "shape", "ndim", "values"}
        and isinstance(parent.body.value, ast.Name)
        and isinstance(value, ast.Name)
        and parent.body.value.id == value.id
    ):
        return (
            f"review Tensor runtime check in .{parent.body.attr} dispatch; "
            "confirm whether both Tensor and QuantityTensor should enter the tensor branch"
        )
    return "review Tensor runtime check for unit-bearing values"


def _migrate_tensor_runtime_check(node: MigrationNode, context: MigrationContext) -> None:
    """Preserve legacy runtime checks for explicitly mixed tensor parameters."""
    if not isinstance(node, ast.Call):
        return
    broad = legacy_tensor_runtime_check(node, context)
    if broad is None:
        return
    if broad:
        target = node.args[1]
        quantity_tensor = context.ensure_import("bilt", "QuantityTensor")
        if context.editor.replace(target, b"(" + context.editor.text(target) + b", " + quantity_tensor + b")"):
            return
    context.note(node, _tensor_runtime_review(node, context))


QUANTITY_RULES: tuple[MigrationRule, ...] = (
    _migrate_constructor,
    _simplify_quantity_union,
    _migrate_dimensioned_tensor_annotation,
    _migrate_tensor_runtime_check,
    migrate_scalar_boundary,
)


MIGRATION_RULES: tuple[MigrationRule, ...] = (*QUANTITY_RULES, RenameApiRule(AXIS_RENAMES))


_REMOVABLE_IMPORTS = QUANTITY_TYPES | {TENSOR, QUANTITY_TENSOR}
_CLEANUP = CleanupOptions(removable_imports=_REMOVABLE_IMPORTS)


def _review(original: str, migrated: str) -> tuple[str, ...]:
    return (
        *review_quantity_shapes(migrated),
        *retained_import_notes(original, migrated, _REMOVABLE_IMPORTS),
    )


def migrate_source(source: str) -> Migration:
    """Apply the Bilt 0.5 API migration to a Python source string."""
    return _migrate_source(source, MIGRATION_RULES, cleanup=_CLEANUP, review=_review)


def _format_with_ruff(source: str) -> str:
    executable = shutil.which("ruff")
    if executable is None:
        msg = "Ruff is required for --format; install it in the project environment"
        raise ValueError(msg)
    result = subprocess.run(  # noqa: S603
        [executable, "format", "--stdin-filename", "migration.py", "-"],
        input=source,
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode:
        msg = f"Ruff formatting failed: {result.stderr.strip()}"
        raise ValueError(msg)
    return result.stdout


def migrate(
    target: Path,
    *,
    write: bool,
    format_source: bool = False,
    selection: SourceSelection | None = None,
) -> int:
    """Preview or apply the Bilt 0.5 API migration."""
    if format_source and shutil.which("ruff") is None:
        sys.stderr.write("Ruff is required for --format; install it in the project environment\n")
        return 2
    cleanup = CleanupOptions(
        removable_imports=_REMOVABLE_IMPORTS,
        formatter=_format_with_ruff if format_source else None,
    )
    return _migrate(target, MIGRATION_RULES, write=write, selection=selection, cleanup=cleanup, review=_review)
