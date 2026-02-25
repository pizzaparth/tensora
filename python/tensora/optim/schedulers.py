"""Learning-rate schedules. Call `step()` once after each optimizer step."""

import math
from collections.abc import Mapping
from typing import Any

from tensora.optim.optimizers import Optimizer


class Scheduler:
    """Base class. A subclass defines `factor`, which multiplies the first lr."""

    def __init__(self, optimizer: Optimizer) -> None:
        self.optimizer = optimizer
        self.base_lr = optimizer.lr
        self.steps = 0
        self._apply()

    def factor(self, step: int) -> float:
        raise NotImplementedError

    def _apply(self) -> None:
        self.optimizer.lr = self.base_lr * self.factor(self.steps)

    def step(self) -> None:
        self.steps += 1
        self._apply()

    def state_dict(self) -> dict[str, Any]:
        return {"steps": self.steps, "base_lr": self.base_lr}

    def load_state_dict(self, saved: Mapping[str, Any]) -> None:
        self.steps, self.base_lr = saved["steps"], saved["base_lr"]
        self._apply()


class StepDecay(Scheduler):
    """Multiplies the learning rate by `gamma` every `every` steps."""

    def __init__(self, optimizer: Optimizer, every: int, gamma: float = 0.1) -> None:
        if every < 1:
            raise ValueError(f"StepDecay: every must be at least 1, got {every}")
        self.every = every
        self.gamma = gamma
        super().__init__(optimizer)

    def factor(self, step: int) -> float:
        return float(self.gamma ** (step // self.every))


class CosineDecay(Scheduler):
    """Optional linear warm-up, then a smooth fall to `floor` times the first lr."""

    def __init__(
        self, optimizer: Optimizer, total: int, warmup: int = 0, floor: float = 0.0
    ) -> None:
        if not 0 <= warmup < total:
            raise ValueError(f"CosineDecay: need 0 <= warmup < total, got {warmup} and {total}")
        self.total = total
        self.warmup = warmup
        self.floor = floor
        super().__init__(optimizer)

    def factor(self, step: int) -> float:
        if step < self.warmup:
            return (step + 1) / self.warmup
        progress = min(1.0, (step - self.warmup) / (self.total - self.warmup))
        return self.floor + (1 - self.floor) * (1 + math.cos(math.pi * progress)) / 2
