import pytest

from bilt import Implementation, Interface, equation, field, system, transform
from bilt._backend._nonlinear_solve import BiltNonlinearSolveError
from bilt._backend._python._backend import PYTHON_BACKEND


@system
class Pair(metaclass=Interface):
    x: float = field()
    y: float = field()
    p: float = field()
    q: float = field()
    answer: float = field()


@equation
def cubic(x: float, y: float, p: float) -> bool:
    return x * x * x + y == p


@equation
def difference(x: float, y: float, q: float) -> bool:
    return y - x == q


@transform
def answer(x: float, y: float) -> float:
    return x * y


@pytest.mark.parametrize(
    ("p", "q", "x", "y"), ((10.0, 0.0, 2.0, 2.0), (-30.0, 0.0, -3.0, -3.0), (12.0, 2.0, 2.0, 4.0))
)
def test_automatic_nonlinear_solve(p: float, q: float, x: float, y: float) -> None:
    with PYTHON_BACKEND, Implementation(Pair, [cubic, difference, answer]):
        model = Pair(p=p, q=q)
        assert model.x == pytest.approx(x)
        assert model.y == pytest.approx(y)
        assert model.answer == pytest.approx(x * y)


def test_no_real_root_is_runtime_failure_and_does_not_poison_later_evaluations() -> None:
    @equation
    def product(x: float, y: float, p: float) -> bool:
        return x * y == p

    with PYTHON_BACKEND, Implementation(Pair, [product, difference, answer]):
        with pytest.raises(BiltNonlinearSolveError, match="verified real root"):
            _ = Pair(p=-1.0, q=0.0).x
        model = Pair(p=4.0, q=0.0)
        assert model.x == pytest.approx(2.0)
        assert model.y == pytest.approx(2.0)


def test_downstream_output_requires_only_one_joint_solution() -> None:
    with PYTHON_BACKEND, Implementation(Pair, [cubic, difference, answer]):
        assert Pair(p=12.0, q=2.0).answer == pytest.approx(8.0)


def test_constant_block_without_supplied_inputs() -> None:
    @system
    class ConstantPair(metaclass=Interface):
        x: float = field()
        y: float = field()

    supplied_total = 10.0

    @equation
    def first(x: float, y: float) -> bool:
        return x * x * x + y == supplied_total

    @equation
    def second(x: float, y: float) -> bool:
        return y == x

    with PYTHON_BACKEND, Implementation(ConstantPair, [first, second]):
        assert ConstantPair().x == pytest.approx(2.0)
