"""Apply qualified API renames without rebuilding surrounding syntax."""

import ast
import typing
from dataclasses import dataclass

from bilt._tooling.migrate.cleanup import has_dynamic_access, string_identifiers

if typing.TYPE_CHECKING:
    from bilt._tooling.migrate.engine import MigrationContext, MigrationNode
    from bilt._tooling.source.obsolete_api import ApiRenames


def _local_references(node: ast.ImportFrom, old: str, new: str, context: MigrationContext) -> list[ast.Name] | None:
    """Prove a clean local rename, or retain the existing binding as an alias."""
    if (
        node not in context.tree.body
        or (context.path is not None and context.path.name == "__init__.py")
        or new in context.names
        or context.lexical.bindings.get(old) != f"{node.module}.{old}"
        or not context.lexical.global_in_children(old)
        or has_dynamic_access(context.tree)
    ):
        return None
    references: list[ast.Name] = []
    for item in ast.walk(context.tree):
        if isinstance(item, ast.Constant) and isinstance(item.value, str) and old in string_identifiers(item.value):
            return None
        if isinstance(item, ast.Name) and item.id == old:
            if (
                not isinstance(item.ctx, ast.Load)
                or item.lineno <= node.lineno
                or context.editor.text(item) != old.encode()
            ):
                return None
            references.append(item)
    return references or None


@dataclass(frozen=True, slots=True)
class RenameApiRule:
    renames: ApiRenames

    def __call__(self, node: MigrationNode, context: MigrationContext) -> None:
        retained_alias = False
        for match in self.renames.findings(node, context):
            if match.suspected:
                context.review_notes.append(f"{match.node.lineno}: {match.message}")
                continue
            if match.reason is not None:
                context.note(match.node, match.reason)
                continue
            if match.positional is not None:
                context.editor.positionalize(match.positional)
                continue
            replacement = match.new
            if isinstance(node, ast.ImportFrom) and isinstance(match.node, ast.alias) and match.node.asname is None:
                references = _local_references(node, match.old, match.new, context)
                if references is None:
                    replacement = f"{match.new} as {match.old}"
                    retained_alias = True
                elif context.editor.replace_identifier(match.node, match.old, replacement):
                    context.names.add(match.new)
                    for reference in references:
                        context.editor.replace_identifier(reference, match.old, match.new)
                    continue
                else:
                    continue
            context.editor.replace_identifier(
                match.node, match.old, replacement, at_end=isinstance(match.node, ast.Attribute)
            )
        if retained_alias and isinstance(node, ast.ImportFrom):
            context.editor.split_import_aliases(node)
