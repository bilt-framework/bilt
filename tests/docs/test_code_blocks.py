import ast
import re
import runpy
import shlex
import textwrap
import tomllib
import typing
from pathlib import Path
from urllib.parse import urlsplit

import pytest

from bilt._tooling.check.api import scan_api

if typing.TYPE_CHECKING:
    from collections.abc import Iterator

ROOT = Path(__file__).resolve().parents[2]
DOCS = ROOT / "docs"
README = ROOT / "README.md"
MODELLING_SKILL = ROOT / ".agents" / "skills" / "bilt" / "SKILL.md"
PACKAGE_INDEX = "bilt=https://bilt-framework.github.io/bilt/packages/"
DOCS_URL = "https://bilt-framework.github.io/bilt/"

OPENING_FENCE = re.compile(r"^\s{0,3}(`{3,}|~{3,})(?:\s*)(python|py)\b(.*)$")
EXEC_OPTION = re.compile(r"""\bexec\s*=\s*["']?(on|off|true|false|1|0|yes|no)["']?""")

SOURCE_OPTION = re.compile(r"""\bsource\s*=\s*["']?(above|below|block|tabbed-left|tabbed-right|console)\b""")
HIDDEN_SETUP = "<!-- markdown-exec: hidden setup -->"
SESSION_OPTION = re.compile(r"""\bsession\s*=\s*["']([^"']+)["']""")


def python_blocks(path: Path) -> Iterator[tuple[int, str, str]]:
    lines = path.read_text(encoding="utf-8").splitlines()
    active_fence = None
    python_start: tuple[int, str] | None = None

    for line_number, line in enumerate(lines, start=1):
        if active_fence is not None:
            marker, length = active_fence
            if re.fullmatch(
                rf"\s{{0,3}}{re.escape(marker)}{{{length},}}\s*",
                line,
            ):
                if python_start is not None:
                    start, options = python_start
                    yield start, options, textwrap.dedent("\n".join(lines[start : line_number - 1])) + "\n"
                active_fence = None
                python_start = None
            continue

        match = re.match(r"^\s{0,3}(`{3,}|~{3,})", line)
        if not match:
            continue

        fence = match.group(1)
        active_fence = (fence[0], len(fence))

        opening = OPENING_FENCE.match(line)
        if opening:
            python_start = (line_number, opening.group(3))

    assert python_start is None, f"{path}: unclosed Python fence"


def python_fences(path: Path) -> Iterator[tuple[int, str]]:
    for line_number, options, _ in python_blocks(path):
        yield line_number, options


@pytest.mark.parametrize(
    "path",
    sorted(DOCS.rglob("*.md")),
    ids=lambda path: str(path.relative_to(DOCS)),
)
def test_python_fences_have_execution_policy(path: Path) -> None:
    lines = path.read_text(encoding="utf-8").splitlines()
    for line_number, options in python_fences(path):
        execution = EXEC_OPTION.search(options)
        assert execution, f'{path}:{line_number}: Python block must specify exec="on" or exec="off"'

        if execution.group(1) in {"on", "true", "1", "yes"}:
            previous = next(
                (line.strip() for line in reversed(lines[: line_number - 1]) if line.strip()),
                "",
            )
            assert SOURCE_OPTION.search(options) or previous == HIDDEN_SETUP, (
                f'{path}:{line_number}: executable Python must specify source="above" '
                "or be explicitly marked as hidden setup"
            )


# Migration examples deliberately teach historical syntax; internal developer
# documentation is not a consumer API contract.
USER_DOCUMENTS = (
    README,
    MODELLING_SKILL,
    *(
        path
        for path in sorted(DOCS.rglob("*.md"))
        if path.relative_to(DOCS).parts[0] != "development"
        and path.relative_to(DOCS).as_posix() != "getting-started/migrate-0.5.md"
    ),
)


@pytest.mark.parametrize("path", USER_DOCUMENTS, ids=lambda path: str(path.relative_to(ROOT)))
def test_consumer_examples_use_public_api(path: Path) -> None:
    sessions: dict[str, str] = {}
    for line, options, code in python_blocks(path):
        execution = EXEC_OPTION.search(options)
        session = SESSION_OPTION.search(options)
        # A non-executed snippet is independent of a markdown-exec session.
        # Executed snippets share earlier imports and bindings in that session.
        prefix = sessions.get(session.group(1), "") if session else ""
        source = prefix + code
        # The equation guide also illustrates the return annotation alone.
        if path == DOCS / "guide/equations-and-acausal-modelling.md" and code.strip() == "-> bool":
            assert execution is not None
            assert execution.group(1) == "off"
            continue
        checked = scan_api(source, ast.parse(source), str(path.relative_to(ROOT)), "", {})
        assert not checked.diagnostics, f"{path}:{line}: {checked.diagnostics}"
        assert not checked.warnings, f"{path}:{line}: {checked.warnings}"
        if session and execution and execution.group(1) in {"on", "true", "1", "yes"}:
            sessions[session.group(1)] = source + "\n"


def test_readme_model(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    examples = list(python_blocks(README))
    assert examples
    for index, (_, _, code) in enumerate(examples):
        source = tmp_path / f"readme_example_{index}.py"
        source.write_text(code, encoding="utf-8")
        runpy.run_path(str(source))
    assert capsys.readouterr().out.splitlines() == ["40.0", "100.0"]


@pytest.mark.parametrize(
    "path",
    (
        README,
        DOCS / "getting-started/first-model.md",
        DOCS / "guide/backends.md",
    ),
    ids=lambda path: str(path.relative_to(ROOT)),
)
def test_wheel_installation_commands(path: Path) -> None:
    text = path.read_text(encoding="utf-8")
    commands = [shlex.split(line) for line in text.splitlines() if line.startswith("uv add ")]
    wheel_commands = [command for command in commands if command[2].startswith("bilt") and " @ " not in command[2]]
    assert wheel_commands, f"{path}: missing wheel installation example"
    for command in wheel_commands:
        assert "--index" in command
        assert command[command.index("--index") + 1] == PACKAGE_INDEX
        assert "--no-build-package" in command
        assert command[command.index("--no-build-package") + 1] == "bilt"
    if path == DOCS / "guide/backends.md":
        assert any(command[2] == "bilt[jax]" for command in wheel_commands)
    else:
        minimum = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]["requires-python"]
        assert f"uv init --python {minimum.removeprefix('>=')} " in text


@pytest.mark.parametrize("path", (README, MODELLING_SKILL), ids=lambda path: str(path.relative_to(ROOT)))
def test_consumer_reference_links_target_documentation(path: Path) -> None:
    # The strict Zensical build checks links within the site; these two files
    # are outside it. Resolve their public reference URLs against local docs.
    content = path.read_text(encoding="utf-8")
    links = re.findall(r"\]\((https://bilt-framework\.github\.io/bilt/[^)\s]*)\)", content)
    links.extend(re.findall(r'href="(https://bilt-framework\.github\.io/bilt/[^"\s]*)"', content))
    assert links
    for link in links:
        relative = urlsplit(link).path.removeprefix(urlsplit(DOCS_URL).path).strip("/")
        # Published channels share the same source-relative page layout.
        channel, _, page = relative.partition("/")
        if channel in {"preview", "dev"}:
            relative = page
        if not relative:
            continue
        assert (DOCS / relative).with_suffix(".md").is_file() or (DOCS / relative / "index.md").is_file(), link


def test_preview_features_are_separate_from_stable_api() -> None:
    config = tomllib.loads((ROOT / "zensical.toml").read_text(encoding="utf-8"))
    navigation = {key: value for section in config["project"]["nav"] for key, value in section.items()}
    stable_pages = {page for item in navigation["API reference"] for page in item.values()}

    def pages(items: list[dict[str, object]]) -> Iterator[str]:
        for item in items:
            for value in item.values():
                if isinstance(value, str):
                    yield value
                elif isinstance(value, list):
                    yield from pages(value)

    preview_pages = set(pages(navigation["Preview features"]))
    assert all(page.startswith("api/") for page in stable_pages)
    assert all(page.startswith("preview-features/") for page in preview_pages)
    assert preview_pages == {path.relative_to(DOCS).as_posix() for path in (DOCS / "preview-features").glob("*.md")}
    assert not (DOCS / "preview").exists(), "preview is reserved for the release-candidate site"
    for page in stable_pages:
        for line, _, code in python_blocks(DOCS / page):
            assert not any(
                isinstance(node, ast.Call)
                and (
                    (isinstance(node.func, ast.Name) and node.func.id == "preview")
                    or any(keyword.arg == "preview" for keyword in node.keywords)
                )
                for node in ast.walk(ast.parse(code))
            ), f"{page}:{line}: preview examples belong in the preview feature reference"
