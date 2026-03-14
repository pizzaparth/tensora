"""Training loop, evaluation, early stopping and checkpoints."""

import json
import math
import os
import time
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any, TypeAlias

from tensora._core import Generator, Tensor, concat
from tensora._creation import default_generator
from tensora.autograd import no_grad
from tensora.data.loading import DataLoader
from tensora.nn.module import Module
from tensora.optim import Optimizer, Scheduler, clip_grad_norm
from tensora.serialize import load, save

Loss: TypeAlias = Callable[[Tensor, Tensor], Tensor]
Metric: TypeAlias = Callable[[Tensor, Tensor], float]
Record: TypeAlias = dict[str, float]


class Trainer:
    """Trains a model on batches of (input, target).

    After each epoch it evaluates the model, writes one line of JSON to `log`
    and saves everything needed to continue to `checkpoint`. A run restored
    with `resume` gives the same result as one that was never interrupted, as
    long as shuffling and dropout use the default generator or the generator
    of the training loader.
    """

    def __init__(
        self,
        model: Module,
        optimizer: Optimizer,
        loss: Loss,
        *,
        metrics: Mapping[str, Metric] | None = None,
        scheduler: Scheduler | None = None,
        clip_norm: float | None = None,
        log: str | os.PathLike[str] | None = None,
        checkpoint: str | os.PathLike[str] | None = None,
        on_step: Callable[["Trainer", float], None] | None = None,
        on_epoch: Callable[["Trainer", Record], None] | None = None,
    ) -> None:
        self.model = model
        self.optimizer = optimizer
        self.loss = loss
        self.metrics = dict(metrics or {})
        self.scheduler = scheduler
        self.clip_norm = clip_norm
        self.log = None if log is None else Path(log)
        self.checkpoint = None if checkpoint is None else Path(checkpoint)
        self.on_step = on_step
        self.on_epoch = on_epoch

        self.epoch = 0
        self.step = 0
        self.history: list[Record] = []
        self.best_loss = math.inf
        self.best_epoch = 0
        self.best_state: dict[str, Tensor] = {}
        self._generator_state: list[int] | None = None

    def train_step(self, x: Tensor, y: Tensor) -> float:
        """Update the parameters from one batch and return its loss."""
        self.optimizer.zero_grad()
        loss = self.loss(self.model(x), y)
        value = loss.item()
        if not math.isfinite(value):
            raise ValueError(f"the loss became {value} at step {self.step + 1}: try a lower lr")
        loss.backward()
        if self.clip_norm is not None:
            clip_grad_norm(self.optimizer.parameters, self.clip_norm)
        self.optimizer.step()
        if self.scheduler is not None:
            self.scheduler.step()
        self.step += 1
        if self.on_step is not None:
            self.on_step(self, value)
        return value

    def evaluate(self, loader: DataLoader) -> Record:
        """Loss and metrics over a whole dataset, without training."""
        was_training = self.model.training
        self.model.eval()
        try:
            with no_grad():
                pairs = [(self.model(x), y) for x, y in loader]
                if not pairs:
                    raise ValueError("evaluate: the loader has no batches")
                outputs = concat([output for output, _ in pairs])
                targets = concat([target for _, target in pairs])
                record = {"loss": self.loss(outputs, targets).item()}
                return record | {name: f(outputs, targets) for name, f in self.metrics.items()}
        finally:
            self.model.train(was_training)

    def fit(
        self,
        train: DataLoader,
        validation: DataLoader | None = None,
        *,
        epochs: int,
        max_steps: int | None = None,
        patience: int | None = None,
    ) -> list[Record]:
        """Train until `epochs` epochs or `max_steps` steps are done in total.

        With `patience`, stop after that many epochs without a lower validation
        loss, and go back to the best parameters.
        """
        if patience is not None and validation is None:
            raise ValueError("fit: patience needs a validation loader")
        if len(train) == 0:
            raise ValueError("fit: the training loader has no batches")
        generators = [default_generator]
        if train.generator is not default_generator:
            generators.append(train.generator)
        self._restore_generators(generators)

        def finished() -> bool:
            waited = self.epoch - self.best_epoch
            return (
                self.epoch >= epochs
                or (max_steps is not None and self.step >= max_steps)
                or (patience is not None and waited >= patience)
            )

        while not finished():
            started = time.perf_counter()
            self.model.train()
            total, samples = 0.0, 0
            for x, y in train:
                total += self.train_step(x, y) * len(x)
                samples += len(x)
                if max_steps is not None and self.step >= max_steps:
                    break
            self.epoch += 1
            record: Record = {
                "epoch": self.epoch,
                "step": self.step,
                "lr": self.optimizer.lr,
                "train_loss": total / samples,
            }
            if validation is not None:
                scores = self.evaluate(validation)
                record |= {f"val_{name}": value for name, value in scores.items()}
                if scores["loss"] < self.best_loss:
                    self.best_loss, self.best_epoch = scores["loss"], self.epoch
                    self.best_state = self.model.state_dict()
            self.history.append(record)
            self._finish_epoch(record, time.perf_counter() - started, generators)

        if patience is not None and self.best_state:
            self.model.load_state_dict(self.best_state)
        return self.history

    def _finish_epoch(self, record: Record, seconds: float, generators: list[Generator]) -> None:
        if self.log is not None:
            with self.log.open("a", encoding="utf-8") as file:
                file.write(json.dumps(record | {"seconds": round(seconds, 3)}) + "\n")
        if self.checkpoint is not None:
            self._save(self.checkpoint, generators)
        if self.on_epoch is not None:
            self.on_epoch(self, record)

    def _save(self, path: Path, generators: list[Generator]) -> None:
        optimizer = self.optimizer.state_dict()
        tensors = {f"model/{name}": value for name, value in self.model.state_dict().items()}
        tensors |= {f"best/{name}": value for name, value in self.best_state.items()}
        for slot, values in optimizer.pop("state").items():
            tensors |= {f"optimizer/{slot}/{index}": v for index, v in enumerate(values)}
        training: dict[str, Any] = {
            "epoch": self.epoch,
            "step": self.step,
            "history": self.history,
            "best_loss": self.best_loss if math.isfinite(self.best_loss) else None,
            "best_epoch": self.best_epoch,
            "optimizer": optimizer,
            "scheduler": None if self.scheduler is None else self.scheduler.state_dict(),
            "generators": [n for generator in generators for n in generator.get_state()],
        }
        save(path, tensors, {"kind": "checkpoint", "training": training})

    def _restore_generators(self, generators: list[Generator]) -> None:
        if self._generator_state is None:
            return
        state, self._generator_state = self._generator_state, None
        if len(state) != 4 * len(generators):
            raise ValueError("resume: the saved run used a different number of generators")
        for index, generator in enumerate(generators):
            generator.set_state(state[4 * index : 4 * index + 4])

    def resume(self, path: str | os.PathLike[str]) -> None:
        """Restore a checkpoint. Call `fit` afterwards to continue the run."""
        contents = load(path)
        if contents.metadata.get("kind") != "checkpoint":
            raise ValueError(f"resume: {path} is not a training checkpoint")
        training = contents.metadata["training"]
        if (training["scheduler"] is None) != (self.scheduler is None):
            raise ValueError("resume: use a scheduler exactly if the saved run had one")

        def group(prefix: str) -> dict[str, Tensor]:
            named = contents.tensors.items()
            return {k.removeprefix(prefix): v for k, v in named if k.startswith(prefix)}

        slots = {
            slot: [group(f"optimizer/{slot}/")[str(i)] for i in range(len(values))]
            for slot, values in self.optimizer.state.items()
            if group(f"optimizer/{slot}/")
        }
        self.model.load_state_dict(group("model/"))
        self.optimizer.load_state_dict(training["optimizer"] | {"state": slots})
        if self.scheduler is not None:
            self.scheduler.load_state_dict(training["scheduler"])
        self.epoch, self.step = training["epoch"], training["step"]
        self.history = training["history"]
        self.best_loss = math.inf if training["best_loss"] is None else training["best_loss"]
        self.best_epoch, self.best_state = training["best_epoch"], group("best/")
        # Applied when training starts, once the loader and its generator are known.
        self._generator_state = training["generators"]
