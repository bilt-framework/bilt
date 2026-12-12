"""Execute displayed documentation models from real, isolated Python modules."""

import atexit
import importlib.util
import re
import sys
import tempfile
import typing
from io import StringIO
from pathlib import Path

if typing.TYPE_CHECKING:
    from types import ModuleType

_MODEL_FENCE = re.compile(r'^```python exec="off"\n(.*?)^```[ \t]*$', re.MULTILINE | re.DOTALL)


def _after_marker(text: str, name: str) -> str:
    marker = f"<!-- model-source: {name} -->"
    if text.count(marker) != 1:
        msg = f"Expected exactly one {marker}"
        raise ValueError(msg)
    return text.split(marker, 1)[1]


def model_source(path: str | Path, *, blocks: tuple[str, ...] = (), preamble: str = "") -> str:
    """Extract displayed model source, either a marked range or ordered named blocks."""
    text = Path(path).read_text(encoding="utf-8")
    if blocks:
        sources = []
        for name in blocks:
            section = _after_marker(text, name).lstrip("\n")
            match = _MODEL_FENCE.match(section)
            if match is None:
                msg = f"{path}: expected a displayed Python block after marker {name!r}"
                raise ValueError(msg)
            sources.append(match.group(1))
    else:
        start = _after_marker(text, "start")
        _after_marker(text, "end")
        section, end, _ = start.partition("<!-- model-source: end -->")
        if not end:
            msg = f"{path}: model-source end marker must follow start"
            raise ValueError(msg)
        sources = _MODEL_FENCE.findall(section)
        if not sources:
            msg = f"{path}: no displayed model source"
            raise ValueError(msg)
    return "\n\n".join([preamble, *sources]).lstrip("\n")


def load_model(
    path: str | Path,
    *,
    blocks: tuple[str, ...] = (),
    preamble: str = "",
    module_name: str | None = None,
) -> ModuleType:
    """Load the displayed definitions and retain their source until process exit.

    Bilt inspects relationship source and resolves runtime annotations. Use a
    unique, registered module instead of executing a string or overwriting a
    shared temporary file. An explicit module name supports examples whose
    displayed transforms import their own module.
    """
    source = model_source(path, blocks=blocks, preamble=preamble)
    directory = tempfile.TemporaryDirectory(prefix="bilt_docs_")
    atexit.register(directory.cleanup)
    module_path = Path(directory.name) / "model.py"
    module_path.write_text(source, encoding="utf-8")
    spec = importlib.util.spec_from_file_location(module_name or Path(directory.name).name, module_path)
    if spec is None or spec.loader is None:
        msg = f"Cannot load documentation model from {module_path}"
        raise ImportError(msg)
    module = importlib.util.module_from_spec(spec)
    previous = sys.modules.get(spec.name)
    sys.modules[spec.name] = module
    try:
        spec.loader.exec_module(module)
    except BaseException:
        if previous is None:
            del sys.modules[spec.name]
        else:
            sys.modules[spec.name] = previous
        directory.cleanup()
        raise
    return module


def render_plot() -> str:
    """Return the current Matplotlib figure as SVG for markdown-exec to print."""
    # The example chooses the non-interactive backend before importing pyplot.
    from matplotlib import pyplot as plt  # noqa: PLC0415

    buffer = StringIO()
    plt.savefig(buffer, format="svg", bbox_inches="tight")
    plt.close()
    # Drop the XML declaration and doctype: the result is embedded in HTML.
    svg = buffer.getvalue()
    return svg[svg.index("<svg") :]
