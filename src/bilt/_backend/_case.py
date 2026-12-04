import dataclasses
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from bilt._backend import BackendCallable
    from bilt._backend._callable import BackendOutput
    from bilt.core._structural_analysis._plan import AnalysisPlan
    from bilt.core._structural_analysis._qualified_block import QualifiedPlan


@dataclasses.dataclass
class BackendCase:
    """Pipeline that optionally returns named intermediate ports as a positional tuple."""

    name: str
    parameters: tuple[str, ...]
    intermediates: list[BackendCallable]
    return_name: str
    outputs: tuple[BackendOutput, ...] = ()
    expose_intermediates: bool = False
    # Original validated structural plan, before any cached-output pruning.
    analysis_plan: AnalysisPlan | QualifiedPlan | None = dataclasses.field(default=None, repr=False, compare=False)
