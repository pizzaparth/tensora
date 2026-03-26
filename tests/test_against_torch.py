"""Selected results compared with PyTorch, which only these tests use.

Install it with `pip install torch`. The tests are skipped without it.
"""

from collections.abc import Callable
from typing import Any

import numpy as np
import pytest

import tensora as ts
from tensora import nn, optim

torch = pytest.importorskip("torch")

RNG = np.random.default_rng(0)
SCORES = RNG.normal(size=(5, 4))
TARGET = RNG.uniform(size=(5, 4))
LABELS = np.array([0, 3, 1, 1, 2])


def assert_same_with_gradient(
    ours: Callable[[ts.Tensor], ts.Tensor], theirs: Callable[[Any], Any]
) -> None:
    x = ts.tensor(SCORES, requires_grad=True)
    y = torch.tensor(SCORES, requires_grad=True)
    a, b = ours(x), theirs(y)
    np.testing.assert_allclose(a.numpy(), b.detach().numpy(), rtol=1e-12, atol=1e-14)
    a.sum().backward()
    b.sum().backward()
    assert x.grad is not None
    np.testing.assert_allclose(x.grad.numpy(), y.grad.numpy(), rtol=1e-10, atol=1e-14)


def test_activations() -> None:
    f = torch.nn.functional
    assert_same_with_gradient(nn.ReLU(), f.relu)
    assert_same_with_gradient(nn.GELU(), f.gelu)
    assert_same_with_gradient(nn.Sigmoid(), torch.sigmoid)
    assert_same_with_gradient(nn.Tanh(), torch.tanh)
    assert_same_with_gradient(nn.Softmax(), lambda x: f.softmax(x, -1))
    assert_same_with_gradient(lambda x: x.log_softmax(0), lambda x: f.log_softmax(x, 0))


@pytest.mark.parametrize("reduction", ["mean", "sum", "none"])
def test_losses(reduction: Any) -> None:
    f = torch.nn.functional
    goal, labels = torch.tensor(TARGET), torch.tensor(LABELS)
    ours, ours_labels = ts.tensor(TARGET), ts.tensor(LABELS)
    pairs: list[tuple[Any, Any]] = [
        (
            lambda x: nn.mse_loss(x, ours, reduction),
            lambda x: f.mse_loss(x, goal, reduction=reduction),
        ),
        (
            lambda x: nn.mae_loss(x, ours, reduction),
            lambda x: f.l1_loss(x, goal, reduction=reduction),
        ),
        (
            lambda x: nn.binary_cross_entropy(x.sigmoid(), ours, reduction),
            lambda x: f.binary_cross_entropy(x.sigmoid(), goal, reduction=reduction),
        ),
        (
            lambda x: nn.binary_cross_entropy_with_logits(x, ours, reduction),
            lambda x: f.binary_cross_entropy_with_logits(x, goal, reduction=reduction),
        ),
        (
            lambda x: nn.cross_entropy(x, ours_labels, reduction),
            lambda x: f.cross_entropy(x, labels, reduction=reduction),
        ),
        (
            lambda x: nn.cross_entropy(x, ours, reduction),
            lambda x: f.cross_entropy(x, goal, reduction=reduction),
        ),
    ]
    for a, b in pairs:
        assert_same_with_gradient(a, b)


@pytest.mark.parametrize(
    ("ours", "theirs"),
    [
        (lambda p: optim.SGD(p, 0.05), lambda p: torch.optim.SGD(p, 0.05)),
        (
            lambda p: optim.SGD(p, 0.05, momentum=0.9, weight_decay=0.1),
            lambda p: torch.optim.SGD(p, 0.05, momentum=0.9, weight_decay=0.1),
        ),
        (
            lambda p: optim.Adam(p, 0.05, weight_decay=0.1),
            lambda p: torch.optim.Adam(p, 0.05, weight_decay=0.1),
        ),
        (
            lambda p: optim.AdamW(p, 0.05, weight_decay=0.1),
            lambda p: torch.optim.AdamW(p, 0.05, weight_decay=0.1),
        ),
    ],
    ids=["SGD", "SGD with momentum", "Adam", "AdamW"],
)
def test_optimizers(ours: Any, theirs: Any) -> None:
    x = ts.tensor(SCORES, requires_grad=True)
    y = torch.tensor(SCORES, requires_grad=True)
    a, b = ours([x]), theirs([y])
    for _ in range(20):
        a.zero_grad()
        b.zero_grad()
        (x.sin() * x).sum().backward()
        (y.sin() * y).sum().backward()
        a.step()
        b.step()
    np.testing.assert_allclose(x.numpy(), y.detach().numpy(), rtol=1e-10)


def test_layer_norm() -> None:
    layer = nn.LayerNorm(4)
    layer.weight, layer.bias = (nn.Parameter(p.to("float64")) for p in (layer.weight, layer.bias))
    assert_same_with_gradient(layer, lambda x: torch.nn.functional.layer_norm(x, (4,)))


@pytest.mark.parametrize(
    ("kernel", "stride", "padding"), [(3, 1, 0), (3, 2, 1), ((1, 4), (2, 3), (0, 2))]
)
def test_convolution(kernel: Any, stride: Any, padding: Any) -> None:
    images = RNG.normal(size=(2, 3, 8, 9)).astype(np.float32)
    layer = nn.Conv2d(3, 5, kernel, stride, padding)
    x = ts.tensor(images, requires_grad=True)
    y = torch.tensor(images, requires_grad=True)
    weight = torch.tensor(layer.weight.numpy(), requires_grad=True)
    a = layer(x)
    b = torch.nn.functional.conv2d(y, weight, stride=stride, padding=padding)
    np.testing.assert_allclose(a.numpy(), b.detach().numpy(), rtol=1e-4, atol=1e-5)
    (a * a).sum().backward()
    (b * b).sum().backward()
    for ours, theirs in ((x, y), (layer.weight, weight)):
        assert ours.grad is not None
        np.testing.assert_allclose(ours.grad.numpy(), theirs.grad.numpy(), rtol=1e-3, atol=1e-3)


def test_pooling_and_batch_norm() -> None:
    images = RNG.normal(size=(4, 3, 7, 8)).astype(np.float32)
    f = torch.nn.functional
    x, y = ts.tensor(images), torch.tensor(images)
    norm, reference = nn.BatchNorm(3), torch.nn.BatchNorm2d(3)
    for a, b in [
        (nn.MaxPool2d(2)(x), f.max_pool2d(y, 2)),
        (nn.MaxPool2d(3, stride=2)(x), f.max_pool2d(y, 3, 2)),
        (nn.AvgPool2d((2, 3))(x), f.avg_pool2d(y, (2, 3))),
        (norm(x), reference(y)),
        (norm.eval()(x), reference.eval()(y)),
        (norm.running_variance, reference.running_var),
    ]:
        np.testing.assert_allclose(a.numpy(), b.detach().numpy(), rtol=1e-4, atol=1e-5)
