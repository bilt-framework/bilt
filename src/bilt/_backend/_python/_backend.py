import ast
import functools
import inspect
import typing

import numpy as np

from bilt._backend import BackendCallable, BackendCase
from bilt._backend._base_backend import ActivatableBackendMixin
from bilt._backend._in_process_python_mixin import InProcessPythonMixin, PythonIntrinsicBindings
from bilt._backend._linear_assembly import expand_linear_coefficient, linear_basis, linear_zero
from bilt._backend._linear_solve import numpy_solve_linear
from bilt._backend._nonlinear_solve import solve_nonlinear
from bilt._backend._python._ode import solve_ode

if typing.TYPE_CHECKING:
    from collections.abc import Callable

    from bilt._solve_options import SolveOptions
from bilt._backend._ndarray_alignment_mixin import NDArrayAlignmentMixin


def _isel(
    value: np.ndarray,
    index: int | tuple[int, ...],
    *,
    axis: int,
    target_axis: int | None = None,
) -> np.ndarray:
    if target_axis is not None:
        selected = np.take(value, np.asarray(index, dtype=int), axis=axis)
        return np.swapaxes(selected, axis, target_axis)
    return np.take(value, [index], axis=axis)


def _group_sum(value: np.ndarray, positions: tuple[int, ...], *, axis: int, target_axis: int, size: int) -> np.ndarray:
    moved = np.moveaxis(value, axis, 0)
    result = np.zeros((size, *moved.shape[1:]), dtype=moved.dtype)
    np.add.at(result, np.asarray(positions, dtype=int), moved)
    return np.swapaxes(np.moveaxis(result, 0, axis), axis, target_axis)


class PythonBackend(InProcessPythonMixin, ActivatableBackendMixin, NDArrayAlignmentMixin):
    """Python backend implementation of the Bilt backend interface."""

    def __init__(self) -> None:
        self.ast_transformer = ast.NodeTransformer()
        self.compilation_namespace = {
            "__builtins__": __builtins__,
        }
        self.intrinsic_bindings = PythonIntrinsicBindings(
            isel=_isel,
            roll=np.roll,
            group_sum=_group_sum,
            mean=np.mean,
            sum=np.sum,
            min=np.min,
            max=np.max,
            prod=np.prod,
            where=np.where,
            mask_and=np.logical_and,
            mask_or=np.logical_or,
            mask_not=np.logical_not,
            linear_solve=numpy_solve_linear,
            linear_basis=functools.partial(linear_basis, xp=np),
            linear_expand=functools.partial(expand_linear_coefficient, xp=np),
            linear_zero=functools.partial(linear_zero, xp=np),
        )

    def solve_nonlinear(  # noqa: PLR0913
        self,
        sides: Callable[[np.ndarray], tuple[np.ndarray, np.ndarray]],
        initial: np.ndarray,
        *,
        jacobian: Callable[[np.ndarray], np.ndarray] | None,
        scales: np.ndarray | None,
        bounds: tuple[np.ndarray, np.ndarray],
        options: SolveOptions,
    ) -> np.ndarray:
        return solve_nonlinear(sides, initial, jacobian=jacobian, scales=scales, bounds=bounds, options=options)

    def solve_ode(
        self,
        rhs: BackendCallable,
        initial: BackendCallable,
        states: tuple[str, ...],
        coordinate: str,
        names: tuple[str, ...],
        *args: object,
    ) -> np.ndarray:
        return solve_ode(rhs, initial, states, coordinate, names, *args)

    def chain_case(self, case: BackendCase) -> BackendCallable:
        """Chain a BackendCase into a single callable function."""
        expected_signature = inspect.Signature(
            parameters=[inspect.Parameter(name, inspect.Parameter.POSITIONAL_OR_KEYWORD) for name in case.parameters]
        )

        def final_callable(*args, **kwargs) -> object:  # noqa: ANN002, ANN003
            bound = expected_signature.bind(*args, **kwargs)
            bound.apply_defaults()
            values = bound.arguments
            inputs = dict(values)

            for intermediate in case.intermediates:
                args_for_intermediate = [inputs[name] for name in intermediate.parameters]
                result = intermediate.callable(*args_for_intermediate)
                inputs[intermediate.name] = result
            if case.expose_intermediates:
                return tuple(inputs[output.backend_name] for output in case.outputs)
            return inputs[case.return_name]

        final_callable.__signature__ = (  # pyrefly: ignore[missing-attribute]  # ty: ignore[missing-attribute]
            expected_signature
        )
        return BackendCallable(
            name=case.name,
            parameters=case.parameters,
            callable=final_callable,
            outputs=case.outputs if case.expose_intermediates else None,
        )


PYTHON_BACKEND = PythonBackend()
