"""One gradient check for every differentiable operation.

The test suite and `tensora gradcheck` both run this list.
"""

from collections.abc import Callable
from dataclasses import dataclass

from tensora._core import Generator, Tensor, concat, eye, tensor, where
from tensora.autograd import gradcheck


@dataclass(frozen=True)
class Case:
    name: str
    function: Callable[..., Tensor]
    shapes: tuple[tuple[int, ...], ...]
    low: float = -2.0
    high: float = 2.0

    def inputs(self) -> list[Tensor]:
        generator = Generator(0)
        return [
            generator.uniform(shape, self.low, self.high, dtype="float64") for shape in self.shapes
        ]

    def check(self) -> None:
        """Raises GradcheckError if a gradient is wrong."""
        gradcheck(self.function, self.inputs())


def _shared(x: Tensor) -> Tensor:
    square = x * x
    return square * square.exp() + square


def _solve(a: Tensor, b: Tensor) -> Tensor:
    # Added to the diagonal so that the system is well conditioned.
    return (a + 5 * eye(3, dtype="float64")).solve(b)


CASES = [
    Case("add", lambda a, b: a + b, ((2, 3), (2, 3))),
    Case("add, broadcast", lambda a, b: a + b, ((2, 1, 3), (4, 1))),
    Case("sub", lambda a, b: a - b, ((2, 3), (3,))),
    Case("mul", lambda a, b: a * b, ((2, 3), (2, 1))),
    Case("mul, scalar tensor", lambda a, b: a * b, ((2, 3), ())),
    Case("div", lambda a, b: a / b, ((2, 3), (3,)), 0.5, 2.0),
    Case("pow", lambda a, b: a**b, ((2, 3), (3,)), 0.5, 2.0),
    Case("pow, fixed exponent", lambda a: a**3, ((2, 3),)),
    Case("neg", lambda a: -a, ((4,),)),
    Case("abs", lambda a: a.abs(), ((2, 3),)),
    Case("exp", lambda a: a.exp(), ((2, 3),)),
    Case("log", lambda a: a.log(), ((2, 3),), 0.5, 2.0),
    Case("sqrt", lambda a: a.sqrt(), ((2, 3),), 0.5, 2.0),
    Case("sin", lambda a: a.sin(), ((2, 3),)),
    Case("cos", lambda a: a.cos(), ((2, 3),)),
    Case("tanh", lambda a: a.tanh(), ((2, 3),)),
    Case("erf", lambda a: a.erf(), ((2, 3),)),
    Case("relu", lambda a: a.relu(), ((2, 3),)),
    Case("sigmoid", lambda a: a.sigmoid(), ((2, 3),)),
    Case("softplus", lambda a: a.softplus(), ((2, 3),)),
    Case("log_softmax", lambda a: a.log_softmax(1), ((2, 3, 2),)),
    Case("softmax", lambda a: a.softmax(-1), ((2, 3),)),
    Case("where", lambda a, b: where(a.detach() > 0, a, b), ((2, 3), (3,))),
    Case("sum, all", lambda a: a.sum(), ((2, 3),)),
    Case("sum, one axis", lambda a: a.sum(axis=1), ((2, 3, 2),)),
    Case("mean, two axes", lambda a: a.mean(axis=(0, -1)), ((2, 3, 2),)),
    Case("mean, keepdim", lambda a: a.mean(axis=0, keepdim=True), ((3, 2),)),
    Case("min", lambda a: a.min(axis=1), ((3, 4),)),
    Case("max", lambda a: a.max(), ((3, 4),)),
    Case("matmul", lambda a, b: a @ b, ((2, 3), (3, 4))),
    Case("matmul, broadcast batches", lambda a, b: a @ b, ((2, 1, 2, 3), (3, 3, 2))),
    Case("dot", lambda a, b: a.dot(b), ((4,), (4,))),
    Case("norm", lambda a: a.norm(), ((2, 3),)),
    Case("trace", lambda a: a.trace(), ((3, 4),)),
    Case("solve, vector", _solve, ((3, 3), (3,))),
    Case("solve, matrix", _solve, ((3, 3), (3, 2))),
    Case("reshape", lambda a: a.reshape(3, -1) * a.reshape(3, 2), ((2, 3),)),
    Case("permute", lambda a: a.permute(2, 0, 1) * a.sum(), ((2, 3, 4),)),
    Case("transpose", lambda a: a.T @ a, ((2, 3),)),
    Case("broadcast_to", lambda a: a.broadcast_to(2, 3, 2) * a, ((3, 1),)),
    Case("unsqueeze and squeeze", lambda a: a.unsqueeze(1).squeeze(1) * a, ((2, 3),)),
    Case("slice", lambda a: a[1:, ::-2], ((3, 4),)),
    Case("select", lambda a: a[-1] * a[0], ((3, 4),)),
    Case("index_select", lambda a: a.index_select(1, tensor([2, 0, 2])), ((2, 3),)),
    Case("unfold", lambda a: a.unfold((2, 3), (2, 1), (1, 1)), ((2, 2, 3, 4),)),
    Case("concat", lambda a, b: concat([a, b, a], axis=1), ((2, 3), (2, 1))),
    Case("to", lambda a: a.to("float32").to("float64") * 0 + a, ((2, 3),)),
    Case("shared subgraph", _shared, ((2, 3),)),
]
