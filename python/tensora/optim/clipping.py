"""Limits on gradients, to survive sudden steep spots."""

import math
from collections.abc import Iterable

from tensora._core import Tensor


def clip_grad_norm(parameters: Iterable[Tensor], limit: float) -> float:
    """Scale all gradients together so that their joint norm is at most `limit`.

    Returns the norm before clipping. A norm that is not finite is an error,
    because scaling by it would destroy every gradient.
    """
    parameters = [p for p in parameters if p.grad is not None]
    total = math.sqrt(sum(p.grad.norm().item() ** 2 for p in parameters if p.grad is not None))
    if not math.isfinite(total):
        raise ValueError(f"clip_grad_norm: the gradient norm is {total}")
    if total > limit:
        for p in parameters:
            if p.grad is not None:
                p.grad = p.grad * (limit / total)
    return total
