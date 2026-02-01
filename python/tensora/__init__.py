"""Tensora: a small deep-learning framework written from scratch."""

from tensora._core import Generator, Tensor, __version__, eye, full, tensor, where
from tensora._creation import arange, default_generator, manual_seed, ones, rand, randn, zeros

__all__ = [
    "Generator",
    "Tensor",
    "__version__",
    "arange",
    "default_generator",
    "eye",
    "full",
    "manual_seed",
    "ones",
    "rand",
    "randn",
    "tensor",
    "where",
    "zeros",
]
