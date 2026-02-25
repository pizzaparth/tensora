"""Optimizers: rules that turn gradients into parameter updates."""

from collections.abc import Iterable, Mapping
from typing import Any

from tensora._core import Tensor
from tensora._creation import zeros
from tensora.autograd import no_grad


class Optimizer:
    """Base class. A subclass names its state and defines `update`."""

    slots: tuple[str, ...] = ()
    """Names of the running averages kept for each parameter."""

    def __init__(self, parameters: Iterable[Tensor], lr: float) -> None:
        self.parameters = list(parameters)
        if not self.parameters:
            raise ValueError("optimizer: got no parameters")
        if lr < 0:
            raise ValueError(f"optimizer: lr must not be negative, got {lr}")
        self.lr = lr
        self.steps = 0
        self.state = {
            slot: [zeros(p.shape, p.dtype) for p in self.parameters] for slot in self.slots
        }

    def update(self, index: int, value: Tensor, grad: Tensor) -> Tensor:
        """New value of parameter number `index`."""
        raise NotImplementedError

    def step(self) -> None:
        """Update every parameter that has a gradient."""
        self.steps += 1
        with no_grad():
            for index, parameter in enumerate(self.parameters):
                if parameter.grad is not None:
                    value = parameter.detach()
                    parameter.assign(self.update(index, value, parameter.grad))

    def zero_grad(self) -> None:
        for parameter in self.parameters:
            parameter.grad = None

    def state_dict(self) -> dict[str, Any]:
        """Everything needed to continue: step count, lr and running averages."""
        state = {slot: list(values) for slot, values in self.state.items()}
        return {"type": type(self).__name__, "steps": self.steps, "lr": self.lr, "state": state}

    def load_state_dict(self, saved: Mapping[str, Any]) -> None:
        if saved["type"] != type(self).__name__:
            raise ValueError(f"optimizer: saved by {saved['type']}, not {type(self).__name__}")
        shapes = [p.shape for p in self.parameters]
        for slot in self.slots:
            if [value.shape for value in saved["state"][slot]] != shapes:
                raise ValueError(f"optimizer: saved {slot} does not fit these parameters")
        self.steps, self.lr = saved["steps"], saved["lr"]
        self.state = {slot: list(saved["state"][slot]) for slot in self.slots}


class SGD(Optimizer):
    """Stochastic gradient descent with optional momentum and L2 penalty."""

    slots = ("velocity",)

    def __init__(
        self,
        parameters: Iterable[Tensor],
        lr: float,
        momentum: float = 0.0,
        weight_decay: float = 0.0,
    ) -> None:
        super().__init__(parameters, lr)
        self.momentum = momentum
        self.weight_decay = weight_decay

    def update(self, index: int, value: Tensor, grad: Tensor) -> Tensor:
        if self.weight_decay:
            grad = grad + self.weight_decay * value
        if self.momentum:
            grad = self.momentum * self.state["velocity"][index] + grad
            self.state["velocity"][index] = grad
        return value - self.lr * grad


class Adam(Optimizer):
    """Scales each step by running averages of the gradient and its square.

    `weight_decay` is an L2 penalty that goes through the averages. AdamW
    applies it to the weights directly, which usually works better.
    """

    slots = ("mean", "square")
    decoupled = False

    def __init__(
        self,
        parameters: Iterable[Tensor],
        lr: float = 1e-3,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.0,
    ) -> None:
        super().__init__(parameters, lr)
        if not all(0 <= beta < 1 for beta in betas):
            raise ValueError(f"{type(self).__name__}: betas must be in [0, 1), got {betas}")
        self.betas = betas
        self.eps = eps
        self.weight_decay = weight_decay

    def update(self, index: int, value: Tensor, grad: Tensor) -> Tensor:
        if self.weight_decay and self.decoupled:
            value = value * (1 - self.lr * self.weight_decay)
        elif self.weight_decay:
            grad = grad + self.weight_decay * value
        first, second = self.betas
        mean = first * self.state["mean"][index] + (1 - first) * grad
        square = second * self.state["square"][index] + (1 - second) * grad * grad
        self.state["mean"][index], self.state["square"][index] = mean, square
        # Both averages start at zero. This undoes the resulting bias.
        size = (square / (1 - second**self.steps)).sqrt() + self.eps
        return value - (self.lr / (1 - first**self.steps)) * mean / size


class AdamW(Adam):
    """Adam with weight decay applied directly to the weights."""

    decoupled = True

    def __init__(
        self,
        parameters: Iterable[Tensor],
        lr: float = 1e-3,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.01,
    ) -> None:
        super().__init__(parameters, lr, betas, eps, weight_decay)
