"""Data loading, metrics, and the training loop."""

import json
from pathlib import Path
from typing import Any

import pytest

import tensora as ts
from tensora import metrics, nn, optim
from tensora.data import DataLoader, Dataset, TensorDataset
from tensora.train import Trainer


def test_loader_covers_everything_once() -> None:
    data = TensorDataset(ts.arange(10), ts.arange(10) * 2)
    batches = list(DataLoader(data, 4))
    assert [x.tolist() for x, _ in batches] == [[0, 1, 2, 3], [4, 5, 6, 7], [8, 9]]
    assert len(DataLoader(data, 4)) == 3
    assert [len(x) for x, _ in DataLoader(data, 4, drop_last=True)] == [4, 4]

    loader = DataLoader(data, 3, shuffle=True, generator=ts.Generator(0))
    passes = [[int(v) for x, _ in loader for v in x.tolist()] for _ in range(2)]
    assert passes[0] != passes[1]
    assert sorted(passes[0]) == sorted(passes[1]) == list(range(10))
    again = DataLoader(data, 3, shuffle=True, generator=ts.Generator(0))
    assert [int(v) for x, _ in again for v in x.tolist()] == passes[0]
    assert all((x * 2).tolist() == y.tolist() for x, y in loader)


def test_custom_dataset() -> None:
    class Squares(Dataset):
        def __len__(self) -> int:
            return 5

        def __getitem__(self, index: int) -> tuple[ts.Tensor, ...]:
            return ts.tensor([float(index)]), ts.tensor([float(index**2)])

    x, y = next(iter(DataLoader(Squares(), 3)))
    assert x.tolist() == [[0], [1], [2]]
    assert y.tolist() == [[0], [1], [4]]
    with pytest.raises(ValueError, match="equal sizes"):
        TensorDataset(ts.zeros((2,)), ts.zeros((3,)))


def test_classification_metrics() -> None:
    # Predictions are 0, 0, 1, 1 and class 2 is never predicted.
    scores = ts.tensor([[2, 1, 0], [2, 1, 0], [0, 2, 1], [0, 2, 1]])
    labels = ts.tensor([0, 1, 1, 2])
    assert metrics.confusion_matrix(scores, labels) == [[1, 0, 0], [1, 1, 0], [0, 1, 0]]
    assert metrics.accuracy(scores, labels) == 0.5
    assert metrics.precision(scores, labels) == pytest.approx((0.5 + 0.5 + 0) / 3)
    assert metrics.recall(scores, labels) == pytest.approx((1 + 0.5 + 0) / 3)
    assert metrics.f1(scores, labels) == pytest.approx((2 / 3 + 0.5 + 0) / 3)


def test_regression_metrics() -> None:
    guess, truth = ts.tensor([1.0, 2.0, 5.0]), ts.tensor([1.0, 2.0, 3.0])
    assert metrics.mae(guess, truth) == pytest.approx(2 / 3)
    assert metrics.rmse(guess, truth) == pytest.approx((4 / 3) ** 0.5)
    assert metrics.r2(guess, truth) == pytest.approx(1 - 4 / 2)
    with pytest.raises(ValueError, match="constant"):
        metrics.r2(guess, ts.ones((3,)))


def build(folder: Path | None = None, **options: Any) -> tuple[Trainer, DataLoader, DataLoader]:
    """A small run that uses every kind of state: momentum, dropout, schedule."""
    ts.manual_seed(0)
    x, y = ts.data.spirals(40)
    vx, vy = ts.data.spirals(20)
    model = nn.Sequential(nn.Linear(2, 16), nn.ReLU(), nn.Dropout(0.1), nn.Linear(16, 3))
    optimizer = optim.AdamW(model.parameters(), lr=0.01)
    trainer = Trainer(
        model,
        optimizer,
        nn.cross_entropy,
        metrics={"accuracy": metrics.accuracy},
        scheduler=optim.CosineDecay(optimizer, 40, warmup=4),
        clip_norm=1.0,
        log=None if folder is None else folder / "log.jsonl",
        checkpoint=None if folder is None else folder / "last.tnsr",
        **options,
    )
    train = DataLoader(TensorDataset(x, y), 32, shuffle=True)
    return trainer, train, DataLoader(TensorDataset(vx, vy), 32)


def weights(trainer: Trainer) -> list[Any]:
    return [value.tolist() for value in trainer.model.state_dict().values()]


def test_a_resumed_run_matches_an_uninterrupted_one(tmp_path: Path) -> None:
    whole, train, validation = build()
    whole.fit(train, validation, epochs=6)

    first, train, validation = build(tmp_path)
    first.fit(train, validation, epochs=3)
    # Everything is built again, as in a new process, and in a different state.
    second, train, validation = build(tmp_path)
    ts.manual_seed(999)
    second.resume(tmp_path / "last.tnsr")
    second.fit(train, validation, epochs=6)

    assert second.history == whole.history
    assert weights(second) == weights(whole)
    assert second.best_epoch == whole.best_epoch
    assert ts.default_generator.get_state() != ts.Generator(999).get_state()


def test_log_has_one_line_per_epoch(tmp_path: Path) -> None:
    trainer, train, validation = build(tmp_path)
    trainer.fit(train, validation, epochs=2)
    lines = [json.loads(line) for line in (tmp_path / "log.jsonl").read_text().splitlines()]
    assert [line["epoch"] for line in lines] == [1, 2]
    assert lines[0].keys() == {
        "epoch",
        "step",
        "lr",
        "train_loss",
        "val_loss",
        "val_accuracy",
        "seconds",
    }


def test_step_limit_and_callbacks() -> None:
    seen: list[int] = []
    trainer, train, _ = build(on_step=lambda t, loss: seen.append(t.step))
    trainer.fit(train, epochs=10, max_steps=6)
    assert seen == [1, 2, 3, 4, 5, 6]
    assert trainer.epoch == 2


def test_early_stopping_restores_the_best_parameters() -> None:
    trainer, train, validation = build()
    trainer.optimizer.lr = 0.0

    # The loss never improves after the first epoch, because nothing changes.
    trainer.scheduler = None
    trainer.fit(train, validation, epochs=50, patience=3)
    assert (trainer.best_epoch, trainer.epoch) == (1, 4)

    trainer, train, validation = build()
    trainer.fit(train, validation, epochs=4, patience=4)
    best = min(record["val_loss"] for record in trainer.history)
    assert trainer.evaluate(validation)["loss"] == best


def test_evaluation_leaves_the_mode_alone() -> None:
    trainer, _, validation = build()
    assert trainer.evaluate(validation) == trainer.evaluate(validation)
    assert trainer.model.training
    assert all(p.grad is None for p in trainer.model.parameters())


def test_problems_are_reported_early(tmp_path: Path) -> None:
    trainer, train, _ = build()
    with pytest.raises(ValueError, match="patience needs a validation loader"):
        trainer.fit(train, epochs=1, patience=1)
    path = tmp_path / "weights.tnsr"
    ts.save(path, trainer.model.state_dict())
    with pytest.raises(ValueError, match="not a training checkpoint"):
        trainer.resume(path)
    broken = DataLoader(TensorDataset(ts.full((4, 2), float("inf")), ts.arange(4) * 0), 4)
    with pytest.raises(ValueError, match="the loss became nan at step 1"):
        trainer.fit(broken, epochs=1)
