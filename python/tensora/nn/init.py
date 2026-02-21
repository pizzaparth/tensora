"""Starting values for weights.

Both schemes keep the size of signals steady from layer to layer. Use Xavier
before tanh or sigmoid, and He before ReLU or GELU.
"""

import math
from collections.abc import Sequence

from tensora._core import Generator, Tensor
from tensora._creation import default_generator


def fans(shape: Sequence[int]) -> tuple[int, int]:
    """Inputs and outputs per unit, for weights shaped (out, in, *kernel)."""
    if len(shape) < 2:
        raise ValueError(f"init: weights need at least 2 dimensions, got shape {tuple(shape)}")
    field = math.prod(shape[2:])
    return shape[1] * field, shape[0] * field


def _uniform(shape: Sequence[int], std: float, generator: Generator | None) -> Tensor:
    # A uniform distribution on [-b, b] has standard deviation b / sqrt(3).
    bound = math.sqrt(3) * std
    return (generator or default_generator).uniform(shape, -bound, bound)


def _normal(shape: Sequence[int], std: float, generator: Generator | None) -> Tensor:
    return (generator or default_generator).normal(shape, 0, std)


def _xavier_std(shape: Sequence[int]) -> float:
    return math.sqrt(2 / sum(fans(shape)))


def _he_std(shape: Sequence[int]) -> float:
    return math.sqrt(2 / fans(shape)[0])


def xavier_uniform(shape: Sequence[int], generator: Generator | None = None) -> Tensor:
    return _uniform(shape, _xavier_std(shape), generator)


def xavier_normal(shape: Sequence[int], generator: Generator | None = None) -> Tensor:
    return _normal(shape, _xavier_std(shape), generator)


def he_uniform(shape: Sequence[int], generator: Generator | None = None) -> Tensor:
    return _uniform(shape, _he_std(shape), generator)


def he_normal(shape: Sequence[int], generator: Generator | None = None) -> Tensor:
    return _normal(shape, _he_std(shape), generator)
