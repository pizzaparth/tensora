"""Tensora: a small deep-learning framework written from scratch."""

from tensora import autograd, data, nn, optim
from tensora._core import Generator, Tensor, __version__, eye, full, tensor, where
from tensora._creation import arange, default_generator, manual_seed, ones, rand, randn, zeros
from tensora.autograd import no_grad

__all__ = [
    "Generator",
    "Tensor",
    "__version__",
    "arange",
    "autograd",
    "data",
    "default_generator",
    "eye",
    "full",
    "manual_seed",
    "nn",
    "no_grad",
    "ones",
    "optim",
    "rand",
    "randn",
    "tensor",
    "where",
    "zeros",
]
