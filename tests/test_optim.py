"""Optimizers, schedules and clipping, and small problems they must solve."""

import math

import pytest

import tensora as ts
from tensora import nn, optim


def test_missing_gradients_are_skipped() -> None:
    used, unused = (ts.tensor([1.0], requires_grad=True) for _ in range(2))
    optimizer = optim.Adam([used, unused], lr=0.1)
    used.sum().backward()
    optimizer.step()
    assert used.item() == pytest.approx(0.9)
    assert unused.item() == 1
    optimizer.zero_grad()
    assert used.grad is None


def test_optimizers_resume_exactly() -> None:
    def advance(x: ts.Tensor, optimizer: optim.Optimizer, count: int) -> None:
        for _ in range(count):
            optimizer.zero_grad()
            (x * x * x).sum().backward()
            optimizer.step()

    for kind in (lambda p: optim.SGD(p, 0.01, momentum=0.9), optim.Adam, optim.AdamW):
        x = ts.tensor([1.0, 2.0], requires_grad=True)
        first = kind([x])
        advance(x, first, 3)
        y = ts.tensor(x, requires_grad=True)
        second = kind([y])
        second.load_state_dict(first.state_dict())
        advance(x, first, 3)
        advance(y, second, 3)
        assert x.tolist() == y.tolist()


def test_optimizers_reject_a_foreign_state() -> None:
    x = ts.tensor([1.0], requires_grad=True)
    state = optim.Adam([x]).state_dict()
    with pytest.raises(ValueError, match="saved by Adam, not SGD"):
        optim.SGD([x], lr=0.1).load_state_dict(state)
    with pytest.raises(ValueError, match="does not fit"):
        optim.Adam([ts.zeros((2,))]).load_state_dict(state)
    with pytest.raises(ValueError, match="no parameters"):
        optim.Adam([])


def test_schedules() -> None:
    optimizer = optim.SGD([ts.zeros((1,))], lr=2.0)

    def rates(schedule: optim.Scheduler, count: int) -> list[float]:
        out = []
        for _ in range(count):
            out.append(optimizer.lr)
            schedule.step()
        return out

    assert rates(optim.StepDecay(optimizer, every=2, gamma=0.5), 5) == [2, 2, 1, 1, 0.5]
    optimizer.lr = 2.0
    cosine = rates(optim.CosineDecay(optimizer, total=6, warmup=2, floor=0.5), 8)
    bend = math.sqrt(2) / 4
    assert cosine == pytest.approx([1, 2, 2, 1.5 + bend, 1.5, 1.5 - bend, 1, 1])


def test_clipping_keeps_the_direction() -> None:
    a, b = (ts.tensor([0.0], requires_grad=True) for _ in range(2))
    a.grad, b.grad = ts.tensor([3.0]), ts.tensor([4.0])
    assert optim.clip_grad_norm([a, b], 10) == 5
    assert (a.grad.item(), b.grad.item()) == (3, 4)
    assert optim.clip_grad_norm([a, b], 1) == 5
    assert (a.grad.item(), b.grad.item()) == pytest.approx((0.6, 0.8))
    a.grad = ts.tensor([math.inf])
    with pytest.raises(ValueError, match="norm is inf"):
        optim.clip_grad_norm([a, b], 1)


def fit(model: nn.Module, x: ts.Tensor, y: ts.Tensor, steps: int, lr: float) -> float:
    """Trains on everything at once and returns the share of correct answers."""
    optimizer = optim.AdamW(model.parameters(), lr)
    schedule = optim.CosineDecay(optimizer, steps)
    for _ in range(steps):
        optimizer.zero_grad()
        nn.cross_entropy(model(x), y).backward()
        optimizer.step()
        schedule.step()
    scores = model(x)
    chosen = scores.reshape(-1).index_select(0, ts.arange(len(y)) * scores.shape[1] + y)
    return (chosen == scores.max(axis=1)).to("float32").mean().item()


@pytest.mark.parametrize("seed", range(3))
def test_learns_xor(seed: int) -> None:
    ts.manual_seed(seed)
    model = nn.Sequential(nn.Linear(2, 8), nn.Tanh(), nn.Linear(8, 2))
    assert fit(model, *ts.data.xor(), steps=200, lr=0.05) == 1


def test_learns_spirals_the_same_way_every_time() -> None:
    def run() -> tuple[float, list[float]]:
        ts.manual_seed(0)
        x, y = ts.data.spirals(100)
        hidden = nn.Sequential(nn.Linear(2, 32), nn.ReLU(), nn.Linear(32, 32), nn.ReLU())
        model = nn.Sequential(hidden, nn.Linear(32, 3))
        accuracy = fit(model, x, y, steps=300, lr=0.02)
        return accuracy, model.parameters()[0].reshape(-1).tolist()

    first, second = run(), run()
    assert first[0] > 0.97
    assert first == second
