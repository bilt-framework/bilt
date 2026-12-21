"""One native dependency-planning boundary for local and qualified steps."""

import typing

from bilt._native import plan_dependencies

if typing.TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Mapping
    from collections.abc import Set as AbstractSet


def dependency_blocks[Step](
    steps: Mapping[str, Step],
    available: AbstractSet[str],
    targets: tuple[str, ...],
    inputs: Callable[[Step], Iterable[str]],
) -> tuple[tuple[tuple[Step, ...], bool], ...] | str:
    """Return ordered blocks or the first attribute with no producer.

    IDs are local to this query. Producer IDs are ordered by output name
    for deterministic scheduling. Other attributes are interned on demand;
    the sidecar retains all original step objects and exact Python names.
    """
    if all(name in available for name in targets):
        return ()
    names = sorted(steps)
    ids = {name: index for index, name in enumerate(names)}

    def intern(name: str) -> int:
        if name not in ids:
            ids[name] = len(names)
            names.append(name)
        return ids[name]

    rows: list[list[int] | None] = [
        None if name in available else [intern(dependency) for dependency in inputs(steps[name])]
        for name in names[: len(steps)]
    ]
    supplied = [intern(name) for name in available]
    requested = [intern(name) for name in targets]
    rows.extend([None] * (len(names) - len(rows)))
    blocks, missing = plan_dependencies(rows, supplied, requested)
    if missing is not None:
        return names[missing]
    return tuple((tuple(steps[names[index]] for index in block), cyclic) for block, cyclic in blocks)
