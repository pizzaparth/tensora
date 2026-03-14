"""Tensora: a small deep-learning framework written from scratch."""

from tensora import autograd, data, metrics, nn, optim, train
from tensora._core import Generator, Tensor, __version__, concat, eye, full, tensor, where
from tensora._creation import (
    arange,
    default_generator,
    manual_seed,
    ones,
    rand,
    randn,
    stack,
    zeros,
)
from tensora.autograd import no_grad
from tensora.serialize import load, save

__all__ = [
    "Generator",
    "Tensor",
    "__version__",
    "arange",
    "autograd",
    "concat",
    "data",
    "default_generator",
    "eye",
    "full",
    "load",
    "manual_seed",
    "metrics",
    "nn",
    "no_grad",
    "ones",
    "optim",
    "rand",
    "randn",
    "save",
    "stack",
    "tensor",
    "train",
    "where",
    "zeros",
]
