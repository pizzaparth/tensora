"""Functions that create tensors."""

from collections.abc import Sequence

from tensora import _core
from tensora._core import Generator, Tensor
from tensora._types import DType

default_generator = Generator(0)
"""Used whenever no generator is given. `manual_seed` restarts it."""


def manual_seed(seed: int) -> None:
    """Restart the default random sequence."""
    default_generator.seed(seed)


def zeros(shape: Sequence[int], dtype: DType = "float32") -> Tensor:
    """Tensor filled with 0, or False for bool."""
    return _core.full(shape, False if dtype == "bool" else 0, dtype)


def ones(shape: Sequence[int], dtype: DType = "float32") -> Tensor:
    """Tensor filled with 1, or True for bool."""
    return _core.full(shape, True if dtype == "bool" else 1, dtype)


def arange(
    start: float, stop: float | None = None, step: float = 1, dtype: DType | None = None
) -> Tensor:
    """Evenly spaced values from `start` up to, but not including, `stop`.

    With one argument, counts from zero. The dtype is int64 if every argument
    is an int, and float32 otherwise.
    """
    if stop is None:
        start, stop = 0, start
    if dtype is None:
        whole = all(isinstance(value, int) for value in (start, stop, step))
        dtype = "int64" if whole else "float32"
    return _core.arange(start, stop, step, dtype)


def stack(tensors: Sequence[Tensor], axis: int = 0) -> Tensor:
    """Join tensors of equal shape along a new axis."""
    return _core.concat([value.unsqueeze(axis) for value in tensors], axis)


def rand(
    shape: Sequence[int], dtype: DType = "float32", generator: Generator | None = None
) -> Tensor:
    """Uniform values in [0, 1)."""
    return (generator or default_generator).uniform(shape, dtype=dtype)


def randn(
    shape: Sequence[int], dtype: DType = "float32", generator: Generator | None = None
) -> Tensor:
    """Normally distributed values with mean 0 and standard deviation 1."""
    return (generator or default_generator).normal(shape, dtype=dtype)
