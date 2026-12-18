"""Errors for backend compilation and evaluation."""

__all__ = [
    "BiltBackendError",
    "BiltCompilationError",
    "BiltInvalidInitialGuessesError",
    "BiltLinearSolveError",
    "BiltMissingInitialGuessesError",
    "BiltNonlinearConvergenceError",
    "BiltNonlinearSolveError",
    "BiltUnsupportedNodeError",
    "BiltUnsupportedSolveError",
]

from bilt._base_error import BiltError


class BiltBackendError(BiltError):
    """Base error for backend compilation and evaluation failures."""


class BiltUnsupportedNodeError(BiltBackendError):
    """Raised when a backend does not support a particular operation node."""


class BiltCompilationError(BiltBackendError):
    """Raised when compilation to a backend fails."""


class BiltLinearSolveError(BiltBackendError):
    """A linear system could not be evaluated safely."""

    def __init__(self, problem: str) -> None:
        self.problem = problem
        super().__init__(f"Cannot solve linear block: {problem}.")


class BiltNonlinearSolveError(BiltBackendError):
    """A nonlinear solve could not be configured or executed safely."""

    def __init__(self, problem: str) -> None:
        self.problem = problem
        super().__init__(f"Cannot solve nonlinear block: {problem}.")


class BiltMissingInitialGuessesError(BiltNonlinearSolveError):
    """A structurally valid numerical block needs starting values."""

    def __init__(self, unknowns: tuple[str, ...], equations: tuple[str, ...], missing: tuple[str, ...]) -> None:
        self.unknowns = unknowns
        self.equations = equations
        self.missing = missing
        super().__init__(
            f"missing initial guesses {missing!r} for unknowns {unknowns!r}, equations {equations!r}; "
            "supply them through solve_options(initial_guesses=...)"
        )


class BiltInvalidInitialGuessesError(BiltNonlinearSolveError):
    """A starting value has incompatible units, shape or numerical value."""

    def __init__(self, port: str, problem: str) -> None:
        self.port = port
        super().__init__(f"invalid initial guess for {port!r}: {problem}")


class BiltUnsupportedSolveError(BiltNonlinearSolveError):
    """The selected backend or installation lacks a required solver capability."""


class BiltNonlinearConvergenceError(BiltNonlinearSolveError):
    """A numerical solve did not produce a finite residual-checked root."""
