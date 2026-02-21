"""Layers."""

import math

from tensora._core import Generator, Tensor
from tensora._creation import default_generator, ones, zeros
from tensora.nn import init
from tensora.nn.module import Module, Parameter


class Linear(Module):
    """`x @ weight.T + bias`, over the last axis."""

    def __init__(
        self, inputs: int, outputs: int, bias: bool = True, generator: Generator | None = None
    ) -> None:
        self.weight = Parameter(init.he_uniform((outputs, inputs), generator))
        self.bias = Parameter(zeros((outputs,))) if bias else None

    def forward(self, x: Tensor) -> Tensor:
        out = x @ self.weight.T
        return out if self.bias is None else out + self.bias

    def extra_repr(self) -> str:
        outputs, inputs = self.weight.shape
        return f"{inputs}, {outputs}, bias={self.bias is not None}"


class Embedding(Module):
    """A table with one trainable vector per index."""

    def __init__(self, count: int, size: int, generator: Generator | None = None) -> None:
        self.weight = Parameter((generator or default_generator).normal((count, size)))

    def forward(self, indices: Tensor) -> Tensor:
        rows = self.weight.index_select(0, indices.reshape(-1))
        return rows.reshape(*indices.shape, self.weight.shape[1])

    def extra_repr(self) -> str:
        return ", ".join(map(str, self.weight.shape))


class LayerNorm(Module):
    """Gives each sample mean 0 and variance 1 over the last axis, then rescales."""

    def __init__(self, size: int, eps: float = 1e-5) -> None:
        self.weight = Parameter(ones((size,)))
        self.bias = Parameter(zeros((size,)))
        self.eps = eps

    def forward(self, x: Tensor) -> Tensor:
        centered = x - x.mean(axis=-1, keepdim=True)
        variance = (centered * centered).mean(axis=-1, keepdim=True)
        return centered / (variance + self.eps).sqrt() * self.weight + self.bias

    def extra_repr(self) -> str:
        return f"{self.weight.shape[0]}, eps={self.eps}"


class Dropout(Module):
    """Zeroes elements with probability `p` during training.

    The rest are scaled up, so that the expected value stays the same and
    evaluation needs no correction.
    """

    def __init__(self, p: float = 0.5, generator: Generator | None = None) -> None:
        if not 0 <= p < 1:
            raise ValueError(f"Dropout: p must be in [0, 1), got {p}")
        self.p = p
        self.generator = generator or default_generator

    def forward(self, x: Tensor) -> Tensor:
        if not self.training or self.p == 0:
            return x
        keep = self.generator.uniform(x.shape) >= self.p
        return x * keep.to(x.dtype) / (1 - self.p)

    def extra_repr(self) -> str:
        return f"p={self.p}"


class Flatten(Module):
    """Keeps the first axis and joins all others."""

    def forward(self, x: Tensor) -> Tensor:
        return x.reshape(x.shape[0], math.prod(x.shape[1:]))


class ReLU(Module):
    def forward(self, x: Tensor) -> Tensor:
        return x.relu()


class GELU(Module):
    """`x * P(X <= x)` for a standard normal X."""

    def forward(self, x: Tensor) -> Tensor:
        return x * 0.5 * (1 + (x / math.sqrt(2)).erf())


class Sigmoid(Module):
    def forward(self, x: Tensor) -> Tensor:
        return x.sigmoid()


class Tanh(Module):
    def forward(self, x: Tensor) -> Tensor:
        return x.tanh()


class Softmax(Module):
    def __init__(self, axis: int = -1) -> None:
        self.axis = axis

    def forward(self, x: Tensor) -> Tensor:
        return x.softmax(self.axis)

    def extra_repr(self) -> str:
        return f"axis={self.axis}"
