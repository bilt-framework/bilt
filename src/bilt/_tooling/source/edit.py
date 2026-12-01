"""UTF-8 source editing and composition, independent of lexical analysis."""

import ast
import re
from dataclasses import dataclass

from bilt._tooling.source.expressions import binary_expression, contextual_expression


@dataclass(frozen=True, slots=True)
class Edit:
    start: int
    end: int
    replacement: bytes


def _apply_edits(source: bytes, edits: list[Edit], *, offset: int = 0) -> bytes:
    """Apply non-overlapping edits in reverse source order."""
    boundary = offset + len(source)
    for edit in sorted(edits, key=lambda item: (item.start, item.end), reverse=True):
        if not offset <= edit.start <= edit.end <= boundary:
            msg = "Overlapping migration edits"
            raise ValueError(msg)
        source = source[: edit.start - offset] + edit.replacement + source[edit.end - offset :]
        boundary = edit.start
    return source


type SourceNode = ast.expr | ast.alias | ast.keyword | ast.ImportFrom


class SourceEditor:
    """Plan and apply source edits without resolving Python names."""

    def __init__(self, source: str, notes: list[str]) -> None:
        self.source = source.encode()
        self.offsets = [0]
        for line in self.source.splitlines(keepends=True):
            self.offsets.append(self.offsets[-1] + len(line))
        self.edits: list[Edit] = []
        self.notes = notes

    def _span(self, node: SourceNode) -> tuple[int, int]:
        assert node.end_lineno is not None  # noqa: S101
        assert node.end_col_offset is not None  # noqa: S101
        return (
            self.offsets[node.lineno - 1] + node.col_offset,
            self.offsets[node.end_lineno - 1] + node.end_col_offset,
        )

    def text(self, node: SourceNode) -> bytes:
        """Return original UTF-8 source bytes of an expression."""
        start, end = self._span(node)
        return self.source[start:end]

    def render(self, node: SourceNode) -> bytes:
        """Render a source span including already planned edits to its children."""
        start, end = self._span(node)
        edits = [edit for edit in self.edits if start <= edit.start and edit.end <= end]
        return _apply_edits(self.source[start:end], edits, offset=start)

    def replace(self, node: SourceNode, replacement: bytes, *, multiline: bool = False) -> bool:
        """Replace an expression without discarding comments."""
        original = self.text(node)
        if b"#" in original or (not multiline and (b"\n" in original or b"\r" in original)):
            self.notes.append(f"{node.lineno}: review multiline or commented expression manually")
            return False
        start, end = self._span(node)
        self.edits = [edit for edit in self.edits if not (start <= edit.start and edit.end <= end)]
        self.edits.append(Edit(start, end, replacement))
        return True

    def replace_identifier(self, node: SourceNode, old: str, replacement: str, *, at_end: bool = False) -> bool:
        """Edit an identifier at the start or end of a node, preserving surrounding trivia."""
        start, end = self._span(node)
        original = old.encode()
        if at_end:
            start = end - len(original)
        else:
            end = start + len(original)
        if self.source[start:end] != original:
            self.notes.append(f"{node.lineno}: review spelling of {old!r} manually")
            return False
        self.edits.append(Edit(start, end, replacement.encode()))
        return True

    def split_import_aliases(self, node: ast.ImportFrom) -> None:
        """Separate retained aliases in a simple public import after identifier edits."""
        original = self.text(node)
        if node.col_offset or b"#" in original:
            return
        statement = ast.parse(self.render(node).decode()).body[0]
        if not isinstance(statement, ast.ImportFrom):
            return
        prefix = f"from {statement.module} import "
        direct = [alias.name for alias in statement.names if alias.asname is None]
        aliases = [f"{alias.name} as {alias.asname}" for alias in statement.names if alias.asname is not None]
        if not direct or not aliases:
            return
        newline = b"\r\n" if b"\r\n" in self.source else b"\n"
        if b"\n" in original:
            separator = newline.decode()
            imports = [
                prefix + "(" + separator + "".join(f"    {name},{separator}" for name in direct) + ")",
                *(prefix + "(" + separator + f"    {alias},{separator})" for alias in aliases),
            ]
        else:
            imports = [prefix + ", ".join(direct), *(prefix + alias for alias in aliases)]
        self.replace(node, newline.join(item.encode() for item in imports), multiline=True)

    def positionalize(self, keywords: tuple[ast.keyword, ...]) -> bool:
        """Remove ordered keyword labels atomically, preserving values and trivia."""
        edits: list[Edit] = []
        for keyword in keywords:
            start, end = self._span(keyword)
            prefix = re.match(rb"[a-z]+[ \t]*=[ \t]*", self.source[start:end])
            if prefix is None:
                self.notes.append(f"{keyword.lineno}: review positional tensor arguments manually")
                return False
            edits.append(Edit(start, start + prefix.end(), b""))
        self.edits.extend(edits)
        return True

    def replace_expression(self, node: ast.expr, replacement: bytes) -> bool:
        """Replace an expression, adding grouping only where the grammar requires it."""
        start, end = self._span(node)
        try:
            rendered = contextual_expression(self.source, start, end, replacement)
        except ValueError as error:
            self.notes.append(f"{node.lineno}: {error}")
            return False
        return self.replace(node, rendered, multiline=True)

    def replace_binary(self, node: ast.expr, left: ast.expr, operator: str, right: ast.expr) -> bool:
        """Replace an expression with a binary operation, preserving nested edits."""
        try:
            replacement = binary_expression(self.render(left), operator, self.render(right))
        except ValueError as error:
            self.notes.append(f"{node.lineno}: {error}")
            return False
        return self.replace_expression(node, replacement)

    def insert_imports(self, tree: ast.Module, imports: dict[tuple[str, str], str]) -> None:
        """Insert reserved imports after the docstring and future imports."""
        if not imports:
            return
        body = tree.body
        index = 0
        if ast.get_docstring(tree) is not None:
            index = 1
        while index < len(body):
            statement = body[index]
            if not isinstance(statement, ast.ImportFrom) or statement.module != "__future__":
                break
            index += 1
        if index == len(body):
            return
        offset = self.offsets[body[index].lineno - 1]
        if index and body[index - 1].end_lineno == body[index].lineno:
            msg = "Cannot insert imports after a same-line docstring or future import"
            raise ValueError(msg)
        newline = b"\r\n" if b"\r\n" in self.source else b"\n"
        source = b"".join(
            (f"from {module} import {member}" + (f" as {name}" if member != name else "")).encode() + newline
            for (module, member), name in sorted(imports.items())
        )
        self.edits.append(Edit(offset, offset, source))

    def finish(self) -> str:
        """Apply the planned edits and validate the resulting Python syntax."""
        result = _apply_edits(self.source, self.edits).decode()
        ast.parse(result)
        return result
