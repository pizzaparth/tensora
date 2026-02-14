"""Gradients, checked against finite differences and against known values."""

import json
import re
from collections.abc import Callable
from pathlib import Path

import pytest
from hypothesis import given, settings
from hypothesis.extra import numpy as hnp

import tensora as ts
from tensora._gradcases import CASES, Case
from tensora.autograd import GradcheckError, gradcheck, graph, is_grad_enabled

ENGINE = Path(__file__).parents[1] / "crates/tensora-core/src/autograd.rs"


@pytest.mark.parametrize("case", CASES, ids=lambda case: case.name)
def test_gradcheck(case: Case) -> None:
    case.check()


def test_every_differentiable_operation_has_a_check() -> None:
    recorded = set(
        re.findall(r'(?:record1?|extreme|window)\(\s*"(\w+)"', ENGINE.read_text(encoding="utf-8"))
    )
    checked = set()
    for case in CASES:
        inputs = [ts.tensor(value, requires_grad=True) for value in case.inputs()]
        checked |= {node.op for node in graph(case.function(*inputs)).nodes}
    assert len(recorded) > 25
    assert recorded - checked == set()


@settings(max_examples=30)
@given(hnp.mutually_broadcastable_shapes(num_shapes=2, max_dims=3, max_side=3))
def test_broadcasting_gradients(shapes: hnp.BroadcastableShapes) -> None:
    generator = ts.Generator(1)
    a, b = (generator.uniform(shape, 0.5, 2, dtype="float64") for shape in shapes.input_shapes)
    gradcheck(lambda a, b: a * b + a / b, [a, b])


def test_gradcheck_finds_a_wrong_gradient() -> None:
    def wrong(x: ts.Tensor) -> ts.Tensor:
        # Half of the dependence on x is hidden from the graph.
        return x * x.detach()

    with pytest.raises(GradcheckError, match=r"input 0 at \[0\]: backward gives"):
        gradcheck(wrong, [ts.tensor([3.0], dtype="float64")])
    with pytest.raises(TypeError, match="must be float64"):
        gradcheck(wrong, [ts.tensor([3.0])])


def test_gradients_accumulate_until_cleared() -> None:
    x = ts.tensor([1.0, 2.0], requires_grad=True)
    (x * x).sum().backward()
    (x * x).sum().backward()
    assert x.grad is not None
    assert x.grad.tolist() == [4, 8]
    x.grad = None
    assert x.grad is None


def test_equal_extremes_share_the_gradient() -> None:
    x = ts.tensor([3.0, 1.0, 3.0], requires_grad=True)
    x.max().backward()
    assert x.grad is not None
    assert x.grad.tolist() == [0.5, 0, 0.5]


@pytest.mark.parametrize(
    "function",
    [
        lambda x: x.abs(),
        lambda x: x.norm(),
        lambda x: x**2,
        lambda x: x**0,
        lambda x: ts.tensor([0.0]) ** (x + 1),
    ],
    ids=["abs", "norm", "square", "power zero", "zero base"],
)
def test_gradients_stay_finite_at_zero(function: Callable[[ts.Tensor], ts.Tensor]) -> None:
    x = ts.tensor([0.0], requires_grad=True)
    function(x).sum().backward()
    assert x.grad is not None
    assert x.grad.tolist() == [0]


def test_no_grad_restores_the_setting_after_an_error() -> None:
    x = ts.tensor([1.0], requires_grad=True)
    with pytest.raises(RuntimeError), ts.no_grad():
        assert not (x * 2).requires_grad
        raise RuntimeError
    assert is_grad_enabled()
    assert (x * 2).requires_grad


def test_updates_need_no_grad() -> None:
    x = ts.tensor([1.0], requires_grad=True)
    with pytest.raises(ValueError, match="inside no_grad"):
        x.assign(x * 2)
    with ts.no_grad():
        x.assign(x * 2)
        with pytest.raises(ValueError, match=r"assign: expected shape \[1\], got \[2\]"):
            x.assign(ts.zeros((2,)))
    assert x.tolist() == [2]
    assert x.is_leaf
    assert x.requires_grad


def test_errors_say_what_to_do() -> None:
    x = ts.tensor([1.0, 2.0], requires_grad=True)
    with pytest.raises(ValueError, match="Pass a gradient or reduce it"):
        (x * 2).backward()
    with pytest.raises(ValueError, match="Set requires_grad on an input"):
        ts.zeros((1,)).backward()
    y = x.sum()
    y.backward()
    with pytest.raises(ValueError, match="Use retain_graph on the first call"):
        y.backward()
    with pytest.raises(TypeError, match="only float tensors have gradients"):
        ts.tensor([1], requires_grad=True)


def test_graph_export() -> None:
    w = ts.tensor([[1.0, 2.0]], requires_grad=True)
    x = ts.tensor([[3.0], [4.0]])
    result = graph((w @ x).tanh(), names={"w": w, "x": x})
    assert [(node.op, node.name) for node in result.nodes] == [
        ("leaf", "w"),
        ("leaf", "x"),
        ("matmul", None),
        ("tanh", None),
    ]
    assert [node["shape"] for node in json.loads(result.to_json())] == [
        [1, 2],
        [2, 1],
        [1, 1],
        [1, 1],
    ]
    dot = result.to_dot()
    assert dot.startswith("digraph tensora {")
    assert dot.count("->") == 3
