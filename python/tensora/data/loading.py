"""Datasets and batches."""

from collections.abc import Iterator

from tensora._core import Generator, Tensor
from tensora._creation import arange, default_generator, stack


class Dataset:
    """Base class. Define `__len__` and `__getitem__`.

    `batch` may be overridden to fetch many samples at once.
    """

    def __len__(self) -> int:
        raise NotImplementedError

    def __getitem__(self, index: int) -> tuple[Tensor, ...]:
        raise NotImplementedError

    def batch(self, indices: Tensor) -> tuple[Tensor, ...]:
        samples = [self[int(index)] for index in indices.tolist()]
        return tuple(stack(column) for column in zip(*samples, strict=True))


class TensorDataset(Dataset):
    """Tensors that share their first axis, such as inputs and labels."""

    def __init__(self, *tensors: Tensor) -> None:
        if not tensors or len({len(t) for t in tensors}) != 1:
            shapes = [t.shape for t in tensors]
            raise ValueError(f"TensorDataset: first axes must have equal sizes, got {shapes}")
        self.tensors = tensors

    def __len__(self) -> int:
        return len(self.tensors[0])

    def __getitem__(self, index: int) -> tuple[Tensor, ...]:
        return tuple(t[index] for t in self.tensors)

    def batch(self, indices: Tensor) -> tuple[Tensor, ...]:
        return tuple(t.index_select(0, indices) for t in self.tensors)


class DataLoader:
    """Iterates over a dataset in batches.

    With `shuffle`, every pass uses a new order drawn from the generator, so a
    fixed seed gives the same orders in every run.
    """

    def __init__(
        self,
        dataset: Dataset,
        batch_size: int,
        shuffle: bool = False,
        drop_last: bool = False,
        generator: Generator | None = None,
    ) -> None:
        if batch_size < 1:
            raise ValueError(f"DataLoader: batch_size must be at least 1, got {batch_size}")
        self.dataset = dataset
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.drop_last = drop_last
        self.generator = generator or default_generator

    def __len__(self) -> int:
        """Number of batches in one pass."""
        full, rest = divmod(len(self.dataset), self.batch_size)
        return full + bool(rest and not self.drop_last)

    def __iter__(self) -> Iterator[tuple[Tensor, ...]]:
        count = len(self.dataset)
        order = self.generator.permutation(count) if self.shuffle else arange(count)
        for index in range(len(self)):
            start = index * self.batch_size
            yield self.dataset.batch(order[start : start + self.batch_size])
