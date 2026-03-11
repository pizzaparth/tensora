"""Measures of how good predictions are.

Classification metrics take scores shaped (samples, classes) and int64 labels.
Regression metrics take two tensors of the same shape. All return a float.
"""

import math

from tensora._core import Tensor


def _classes(scores: Tensor, labels: Tensor) -> Tensor:
    if scores.ndim != 2 or labels.shape != scores.shape[:1]:
        raise ValueError(
            f"metrics: needs scores (samples, classes) and labels (samples,), "
            f"got {scores.shape} and {labels.shape}"
        )
    return scores.argmax(1)


def accuracy(scores: Tensor, labels: Tensor) -> float:
    """Share of samples whose highest score is the correct class."""
    return (_classes(scores, labels) == labels).to("float64").mean().item()


def confusion_matrix(scores: Tensor, labels: Tensor) -> list[list[int]]:
    """Counts with one row per true class and one column per predicted class."""
    predicted, count = _classes(scores, labels), scores.shape[1]
    truth = [(labels == c).to("int64") for c in range(count)]
    guess = [(predicted == c).to("int64") for c in range(count)]
    return [[int((t * g).sum().item()) for g in guess] for t in truth]


def _macro(scores: Tensor, labels: Tensor, by_row: bool) -> list[float]:
    """Share of correct samples per row or per column. Empty ones count as 0."""
    matrix = confusion_matrix(scores, labels)
    totals = [sum(row) for row in (matrix if by_row else zip(*matrix, strict=True))]
    return [matrix[c][c] / total if total else 0.0 for c, total in enumerate(totals)]


def precision(scores: Tensor, labels: Tensor) -> float:
    """How often a predicted class is right, averaged over classes."""
    parts = _macro(scores, labels, by_row=False)
    return sum(parts) / len(parts)


def recall(scores: Tensor, labels: Tensor) -> float:
    """How much of each true class is found, averaged over classes."""
    parts = _macro(scores, labels, by_row=True)
    return sum(parts) / len(parts)


def f1(scores: Tensor, labels: Tensor) -> float:
    """Harmonic mean of precision and recall per class, averaged over classes."""
    pairs = zip(_macro(scores, labels, False), _macro(scores, labels, True), strict=True)
    parts = [2 * p * r / (p + r) if p + r else 0.0 for p, r in pairs]
    return sum(parts) / len(parts)


def _difference(prediction: Tensor, target: Tensor) -> Tensor:
    if prediction.shape != target.shape:
        raise ValueError(f"metrics: shapes {prediction.shape} and {target.shape} must match")
    return prediction - target


def mae(prediction: Tensor, target: Tensor) -> float:
    """Mean absolute error."""
    return _difference(prediction, target).abs().mean().item()


def rmse(prediction: Tensor, target: Tensor) -> float:
    """Root of the mean squared error."""
    difference = _difference(prediction, target)
    return math.sqrt((difference * difference).mean().item())


def r2(prediction: Tensor, target: Tensor) -> float:
    """Share of the variance that is explained. 1 is perfect, 0 is a constant guess."""
    difference, spread = _difference(prediction, target), target - target.mean()
    total = (spread * spread).sum().item()
    if total == 0:
        raise ValueError("r2: the target is constant, so there is no variance to explain")
    return 1 - (difference * difference).sum().item() / total
