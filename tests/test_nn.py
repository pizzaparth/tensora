"""Layers, modules and losses."""

import math

import pytest

import tensora as ts
from tensora import nn
from tensora.autograd import gradcheck


class Shared(nn.Module):
    """Uses one layer twice and keeps others in a list and a dict."""

    def __init__(self) -> None:
        self.first = nn.Linear(2, 2)
        self.again = self.first
        self.rest = [nn.Linear(2, 3), nn.Tanh()]
        self.named = {"out": nn.Linear(3, 1, bias=False)}

    def forward(self, x: ts.Tensor) -> ts.Tensor:
        x = self.again(self.first(x))
        for layer in self.rest:
            x = layer(x)
        return self.named["out"](x)


def test_parameters_are_found_once_wherever_they_are() -> None:
    model = Shared()
    names = [name for name, _ in model.named_parameters()]
    assert names == [
        "first.weight",
        "first.bias",
        "rest.0.weight",
        "rest.0.bias",
        "named.out.weight",
    ]
    assert model.num_parameters() == 6 + 9 + 3
    model(ts.ones((4, 2))).sum().backward()
    assert all(p.grad is not None for p in model.parameters())
    model.zero_grad()
    assert all(p.grad is None for p in model.parameters())


def test_state_dict_round_trip() -> None:
    source, target = Shared(), Shared()
    x = ts.randn((4, 2))
    assert source(x).tolist() != target(x).tolist()
    target.load_state_dict(source.state_dict())
    assert source(x).tolist() == target(x).tolist()
    assert all(p.requires_grad for p in target.parameters())


def test_a_bad_state_changes_nothing() -> None:
    model = nn.Sequential(nn.Linear(2, 3), nn.Linear(3, 1))
    before = {name: value.tolist() for name, value in model.state_dict().items()}
    state = {name: value + 1 for name, value in model.state_dict().items()}
    renamed = {name: value for name, value in state.items() if name != "1.bias"}
    with pytest.raises(ValueError, match=r"missing \['1.bias'\], unexpected \['other'\]"):
        model.load_state_dict({**renamed, "other": state["1.bias"]})
    with pytest.raises(ValueError, match=r"1.bias needs float32 \(1,\), got float32 \(2,\)"):
        model.load_state_dict({**state, "1.bias": ts.zeros((2,))})
    assert {name: value.tolist() for name, value in model.state_dict().items()} == before


def test_dropout_only_acts_in_training() -> None:
    layer = nn.Dropout(0.25, generator=ts.Generator(0))
    x = ts.ones((100, 100))
    out = layer(x)
    values = {round(v, 4) for row in out.tolist() for v in row}
    assert values == {0, round(4 / 3, 4)}
    assert out.mean().item() == pytest.approx(1, abs=0.02)
    model = nn.Sequential(layer).eval()
    assert model(x).tolist() == x.tolist()
    assert model.train()(x).tolist() != x.tolist()
    with pytest.raises(ValueError, match=r"p must be in \[0, 1\)"):
        nn.Dropout(1.0)


def test_layer_norm_statistics() -> None:
    out = nn.LayerNorm(64)(ts.randn((8, 64)) * 5 + 3)
    assert out.mean(axis=1).abs().max().item() < 1e-5
    assert ((out * out).mean(axis=1) - 1).abs().max().item() < 1e-3


def test_embedding_adds_gradients_of_repeated_indices() -> None:
    layer = nn.Embedding(4, 2)
    out = layer(ts.tensor([[1, 1], [3, 0]]))
    assert out.shape == (2, 2, 2)
    out.sum().backward()
    grad = layer.weight.grad
    assert grad is not None
    assert grad.tolist() == [[1, 1], [2, 2], [0, 0], [1, 1]]


def test_initial_weights_have_the_intended_spread() -> None:
    shape = (300, 200)
    generator = ts.Generator(0)
    for scheme, std in [
        (nn.init.he_normal, math.sqrt(2 / 200)),
        (nn.init.he_uniform, math.sqrt(2 / 200)),
        (nn.init.xavier_normal, math.sqrt(2 / 500)),
        (nn.init.xavier_uniform, math.sqrt(2 / 500)),
    ]:
        weights = scheme(shape, generator)
        assert (weights * weights).mean().sqrt().item() == pytest.approx(std, rel=0.02)
    assert nn.init.fans((8, 3, 5, 5)) == (75, 200)


def test_losses_stay_finite_for_extreme_scores() -> None:
    logits = ts.tensor([[1000.0, -1000.0]], requires_grad=True)
    loss = nn.cross_entropy(logits, ts.tensor([1]))
    assert loss.item() == 2000
    loss.backward()
    assert logits.grad is not None
    assert logits.grad.tolist() == [[1, -1]]
    scores = ts.tensor([1000.0, -1000.0])
    assert nn.binary_cross_entropy_with_logits(scores, ts.tensor([0.0, 1.0])).item() == 1000
    certain = nn.binary_cross_entropy(ts.tensor([0.0, 1.0]), ts.tensor([1.0, 1.0]))
    assert certain.item() == pytest.approx(50, rel=1e-3)


def test_loss_gradients() -> None:
    generator = ts.Generator(0)
    scores = generator.normal((4, 3), dtype="float64")
    target = generator.uniform((4, 3), dtype="float64")
    labels = ts.tensor([0, 2, 1, 1])
    gradcheck(lambda x: nn.mse_loss(x, target), [scores])
    gradcheck(lambda x: nn.mae_loss(x, target), [scores])
    gradcheck(lambda x: nn.binary_cross_entropy(x.sigmoid(), target), [scores])
    gradcheck(lambda x: nn.binary_cross_entropy_with_logits(x, target), [scores])
    gradcheck(lambda x: nn.cross_entropy(x, labels, reduction="none"), [scores])
    gradcheck(lambda x: nn.cross_entropy(x, target.softmax(1), reduction="sum"), [scores])


def test_losses_reject_input_that_would_be_misread() -> None:
    with pytest.raises(ValueError, match="must match"):
        nn.mse_loss(ts.zeros((3, 1)), ts.zeros((3,)))
    for labels in ([0, 3], [-1, 0]):
        with pytest.raises(IndexError, match=r"must be in \[0, 3\)"):
            nn.cross_entropy(ts.zeros((2, 3)), ts.tensor(labels))


def test_printed_model() -> None:
    model = nn.Sequential(nn.Linear(2, 4), nn.ReLU(), nn.Sequential(nn.Dropout(0.1)))
    assert repr(model) == (
        "Sequential(\n"
        "  (0): Linear(2, 4, bias=True)\n"
        "  (1): ReLU()\n"
        "  (2): Sequential(\n"
        "    (0): Dropout(p=0.1)\n"
        "  )\n"
        ")"
    )
    assert len(model) == 3
    assert isinstance(model[1], nn.ReLU)
