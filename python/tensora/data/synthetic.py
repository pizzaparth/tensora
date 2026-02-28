"""Small generated datasets for examples and tests."""

import math

from tensora._core import Generator, Tensor, tensor
from tensora._creation import arange, default_generator


def xor() -> tuple[Tensor, Tensor]:
    """The four points of exclusive or, which no straight line can separate."""
    points = tensor([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]])
    return points, tensor([0, 1, 1, 0])


def spirals(
    per_class: int, classes: int = 3, noise: float = 0.15, generator: Generator | None = None
) -> tuple[Tensor, Tensor]:
    """Interleaved spiral arms in the plane, one per class."""
    generator = generator or default_generator
    count = per_class * classes
    labels = (arange(count).to("float32") * (1 / per_class) + 1e-4).to("int64")
    # Position along the arm, from 0 at the centre to 1 at the tip.
    along = arange(per_class).to("float32") / max(per_class - 1, 1)
    along = along.broadcast_to(classes, per_class).reshape(count)
    turn = labels.to("float32") * (2 * math.pi / classes) + along * 4
    turn = turn + generator.normal((count,), 0, noise)
    points = (along * turn.sin()).unsqueeze(1) * tensor([1.0, 0.0])
    points = points + (along * turn.cos()).unsqueeze(1) * tensor([0.0, 1.0])
    return points, labels
