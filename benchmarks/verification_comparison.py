"""Record comparable bounded-search work outside benchmark timing."""

# ruff: noqa: INP001 - standalone benchmark helper.

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import MutableMapping

    from bilt.verification import PropertyVerification


def record_search(
    extra: MutableMapping[str, object],
    counterexamples: bool,  # noqa: FBT001
    results: tuple[PropertyVerification | None, ...],
) -> None:
    """Record mode, search coverage and work without pooling benchmark modes."""
    extra["verification_mode"] = "search" if counterexamples else "proof"
    searches = tuple(
        result.counterexample for result in results if result is not None and result.counterexample is not None
    )
    extra["searched_properties"] = len(searches)
    extra["examined_points"] = sum(search.examined for search in searches)
    extra["rejected_witnesses"] = sum(search.rejected for search in searches)
    extra["exhausted_searches"] = sum(search.exhausted for search in searches)
    extra["validated_witnesses"] = sum(search.status == "disproven" for search in searches)
    extra["max_counterexample_points"] = 256 if counterexamples else None
