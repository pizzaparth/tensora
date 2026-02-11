"""Tools around automatic differentiation: no_grad, gradcheck and graphs."""

import json
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass

import numpy as np

from tensora._core import Generator, Tensor, is_grad_enabled, set_grad_enabled, tensor

__all__ = ["GradcheckError", "Graph", "Node", "gradcheck", "graph", "is_grad_enabled", "no_grad"]


@contextmanager
def no_grad() -> Iterator[None]:
    """Stop recording operations, for evaluation and parameter updates.

    Also works as a decorator: `@no_grad()`.
    """
    before = set_grad_enabled(False)
    try:
        yield
    finally:
        set_grad_enabled(before)


class GradcheckError(AssertionError):
    """An analytic gradient does not match the numerical one."""


def gradcheck(
    function: Callable[..., Tensor],
    inputs: Sequence[Tensor],
    *,
    eps: float = 1e-6,
    atol: float = 1e-6,
    rtol: float = 1e-5,
) -> None:
    """Compare gradients from `backward` with central finite differences.

    Every input must be float64, because float32 is too coarse for this. The
    result may have any shape: it is reduced to one number with fixed random
    weights, so an error in any element shows up.

    Raises GradcheckError and names the first gradient that is wrong.
    """
    for number, value in enumerate(inputs):
        if value.dtype != "float64":
            raise TypeError(f"gradcheck: input {number} must be float64, got {value.dtype}")

    leaves = [tensor(value, requires_grad=True) for value in inputs]
    result = function(*leaves)
    weights = Generator(0).uniform(result.shape, 0.5, 1.5, dtype="float64")
    result.backward(weights)

    def objective(arrays: Sequence[np.ndarray]) -> float:
        with no_grad():
            return (function(*map(tensor, arrays)) * weights).sum().item()

    arrays = [value.numpy() for value in inputs]
    for number, (leaf, array) in enumerate(zip(leaves, arrays, strict=True)):
        analytic = np.zeros_like(array) if leaf.grad is None else leaf.grad.numpy()
        for index in np.ndindex(array.shape):
            original = array[index]
            array[index] = original + eps
            above = objective(arrays)
            array[index] = original - eps
            below = objective(arrays)
            array[index] = original
            numeric = (above - below) / (2 * eps)
            if not abs(analytic[index] - numeric) <= atol + rtol * abs(numeric):
                position = ", ".join(map(str, index))
                raise GradcheckError(
                    f"input {number} at [{position}]: "
                    f"backward gives {analytic[index]:.8g}, finite differences {numeric:.8g}"
                )


@dataclass(frozen=True)
class Node:
    """One tensor in a computation graph."""

    id: int
    op: str
    name: str | None
    shape: tuple[int, ...]
    dtype: str
    requires_grad: bool
    parents: tuple[int, ...]


@dataclass(frozen=True)
class Graph:
    """How a tensor was computed. Parents come before their results."""

    nodes: tuple[Node, ...]

    def to_json(self) -> str:
        return json.dumps([vars(node) for node in self.nodes])

    def to_dot(self) -> str:
        """Graphviz source. Leaves are boxes, and trainable ones are filled."""
        lines = ["digraph tensora {", "  rankdir=LR;", '  node [fontname="Helvetica"];']
        for node in self.nodes:
            title = node.op if node.name is None else node.name
            label = json.dumps(f"{title}\n{' x '.join(map(str, node.shape)) or 'scalar'}")
            leaf = node.op == "leaf"
            style = ' style=filled fillcolor="#FFD23F"' if leaf and node.requires_grad else ""
            lines.append(
                f"  n{node.id} [label={label} shape={'box' if leaf else 'ellipse'}{style}];"
            )
            lines += [f"  n{parent} -> n{node.id};" for parent in node.parents]
        return "\n".join([*lines, "}"])


def graph(result: Tensor, names: Mapping[str, Tensor] | None = None) -> Graph:
    """Describe how `result` was computed. Call it before `backward`.

    `names` gives readable labels to tensors, such as `{"weights": w}`.
    """
    labels = {value._id: name for name, value in (names or {}).items()}
    return Graph(
        tuple(
            Node(id, op, labels.get(id), tuple(shape), dtype, requires_grad, tuple(parents))
            for id, op, shape, dtype, requires_grad, parents in result._graph()
        )
    )
