"""Loss functions. Each returns one number unless `reduction` says otherwise."""

import math
from typing import Literal, TypeAlias

from tensora._core import Tensor, full, where
from tensora._creation import arange

Reduction: TypeAlias = Literal["mean", "sum", "none"]


def _reduce(loss: Tensor, reduction: Reduction) -> Tensor:
    if reduction == "mean":
        return loss.mean()
    if reduction == "sum":
        return loss.sum()
    if reduction == "none":
        return loss
    raise ValueError(f"reduction must be mean, sum or none, got {reduction!r}")


def _same_shape(name: str, prediction: Tensor, target: Tensor) -> None:
    # Broadcasting (n, 1) against (n,) would silently compare all pairs.
    if prediction.shape != target.shape:
        raise ValueError(
            f"{name}: prediction {prediction.shape} and target {target.shape} must match"
        )


def mse_loss(prediction: Tensor, target: Tensor, reduction: Reduction = "mean") -> Tensor:
    """Squared error."""
    _same_shape("mse_loss", prediction, target)
    difference = prediction - target
    return _reduce(difference * difference, reduction)


def mae_loss(prediction: Tensor, target: Tensor, reduction: Reduction = "mean") -> Tensor:
    """Absolute error."""
    _same_shape("mae_loss", prediction, target)
    return _reduce((prediction - target).abs(), reduction)


def binary_cross_entropy(
    probability: Tensor, target: Tensor, reduction: Reduction = "mean"
) -> Tensor:
    """Cross-entropy for probabilities. Logarithms are cut off near -100.

    Prefer `binary_cross_entropy_with_logits`, which is exact.
    """
    _same_shape("binary_cross_entropy", probability, target)
    floor = full((), math.exp(-100), probability.dtype)

    def log(x: Tensor) -> Tensor:
        return where(x > floor, x, floor).log()

    return _reduce(-(target * log(probability) + (1 - target) * log(1 - probability)), reduction)


def binary_cross_entropy_with_logits(
    logits: Tensor, target: Tensor, reduction: Reduction = "mean"
) -> Tensor:
    """Cross-entropy for raw scores, before any sigmoid."""
    _same_shape("binary_cross_entropy_with_logits", logits, target)
    return _reduce(logits.softplus() - logits * target, reduction)


def nll_loss(log_probability: Tensor, target: Tensor, reduction: Reduction = "mean") -> Tensor:
    """Negative log-likelihood of int64 class indices, for (samples, classes)."""
    if log_probability.ndim != 2 or target.shape != log_probability.shape[:1]:
        raise ValueError(
            f"nll_loss: needs scores (samples, classes) and targets (samples,), "
            f"got {log_probability.shape} and {target.shape}"
        )
    if target.dtype != "int64":
        raise TypeError(f"nll_loss: class indices must be int64, got {target.dtype}")
    samples, classes = log_probability.shape
    if samples and not (target.min() >= 0 and target.max() < classes):
        raise IndexError(f"nll_loss: class indices must be in [0, {classes})")
    positions = arange(samples) * classes + target
    return _reduce(-log_probability.reshape(-1).index_select(0, positions), reduction)


def cross_entropy(logits: Tensor, target: Tensor, reduction: Reduction = "mean") -> Tensor:
    """Cross-entropy for raw scores shaped (samples, classes).

    The target holds int64 class indices, or a probability for every class.
    """
    log_probability = logits.log_softmax(-1)
    if target.dtype == "int64":
        return nll_loss(log_probability, target, reduction)
    _same_shape("cross_entropy", logits, target)
    return _reduce(-(log_probability * target).sum(axis=-1), reduction)
