"""Layers for images shaped (samples, channels, height, width)."""

from typing import TypeAlias

from tensora._core import Generator, Tensor
from tensora._creation import ones, zeros
from tensora.autograd import no_grad
from tensora.nn import init
from tensora.nn.module import Buffer, Module, Parameter

Pair: TypeAlias = int | tuple[int, int]


def _pair(value: Pair) -> tuple[int, int]:
    return (value, value) if isinstance(value, int) else value


def _count(size: tuple[int, int], kernel: Pair, stride: Pair, padding: Pair) -> tuple[int, int]:
    """Number of window positions down and across an image."""
    rows, columns = (
        (n + 2 * p - k) // s + 1
        for n, k, s, p in zip(size, _pair(kernel), _pair(stride), _pair(padding), strict=True)
    )
    return rows, columns


class Conv2d(Module):
    """Slides small filters over an image.

    Every window becomes a row of a matrix, and one matrix product applies all
    filters to all windows. This uses more memory than a direct loop, and gains
    from every improvement to the matrix product.
    """

    def __init__(
        self,
        inputs: int,
        outputs: int,
        kernel: Pair,
        stride: Pair = 1,
        padding: Pair = 0,
        bias: bool = True,
        generator: Generator | None = None,
    ) -> None:
        self.kernel, self.stride, self.padding = _pair(kernel), _pair(stride), _pair(padding)
        self.weight = Parameter(init.he_uniform((outputs, inputs, *self.kernel), generator))
        self.bias = Parameter(zeros((outputs,))) if bias else None

    def forward(self, x: Tensor) -> Tensor:
        outputs, inputs = self.weight.shape[:2]
        if x.ndim != 4 or x.shape[1] != inputs:
            raise ValueError(
                f"Conv2d: needs images (samples, {inputs}, height, width), got {x.shape}"
            )
        windows = x.unfold(self.kernel, self.stride, self.padding)
        out = windows.reshape(-1, windows.shape[2]) @ self.weight.reshape(outputs, -1).T
        if self.bias is not None:
            out = out + self.bias
        size = _count((x.shape[2], x.shape[3]), self.kernel, self.stride, self.padding)
        return out.reshape(len(x), *size, outputs).permute(0, 3, 1, 2)

    def extra_repr(self) -> str:
        outputs, inputs = self.weight.shape[:2]
        return (
            f"{inputs}, {outputs}, kernel={self.kernel}, stride={self.stride}, "
            f"padding={self.padding}, bias={self.bias is not None}"
        )


class _Pool(Module):
    def __init__(self, kernel: Pair, stride: Pair | None = None) -> None:
        self.kernel = _pair(kernel)
        self.stride = self.kernel if stride is None else _pair(stride)

    def forward(self, x: Tensor) -> Tensor:
        if x.ndim != 4:
            raise ValueError(
                f"{type(self).__name__}: needs images (samples, channels, height, width), "
                f"got {x.shape}"
            )
        samples, channels, height, width = x.shape
        # Channels are pooled one by one, so each counts as its own image.
        windows = x.reshape(samples * channels, 1, height, width).unfold(
            self.kernel, self.stride, (0, 0)
        )
        size = _count((height, width), self.kernel, self.stride, 0)
        return self.reduce(windows).reshape(samples, channels, *size)

    def reduce(self, windows: Tensor) -> Tensor:
        raise NotImplementedError

    def extra_repr(self) -> str:
        return f"kernel={self.kernel}, stride={self.stride}"


class MaxPool2d(_Pool):
    """Keeps the largest value of each window."""

    def reduce(self, windows: Tensor) -> Tensor:
        return windows.max(axis=-1)


class AvgPool2d(_Pool):
    """Averages each window."""

    def reduce(self, windows: Tensor) -> Tensor:
        return windows.mean(axis=-1)


class BatchNorm(Module):
    """Gives each channel mean 0 and variance 1, then rescales.

    Training uses the statistics of the batch and updates running averages.
    Evaluation uses those averages, so a prediction does not depend on the
    other samples. Works on (samples, channels) and on images.
    """

    def __init__(self, channels: int, momentum: float = 0.1, eps: float = 1e-5) -> None:
        self.weight = Parameter(ones((channels,)))
        self.bias = Parameter(zeros((channels,)))
        self.running_mean = Buffer(zeros((channels,)))
        self.running_variance = Buffer(ones((channels,)))
        self.momentum = momentum
        self.eps = eps

    def forward(self, x: Tensor) -> Tensor:
        channels = self.weight.numel
        if x.ndim < 2 or x.shape[1] != channels:
            raise ValueError(f"BatchNorm: needs {channels} channels on axis 1, got {x.shape}")
        shape = (1, channels, *(1 for _ in x.shape[2:]))
        if self.training:
            count = x.numel // channels
            if count < 2:
                raise ValueError("BatchNorm: training needs more than one value per channel")
            axes = (0, *range(2, x.ndim))
            mean = x.mean(axes, keepdim=True)
            variance = ((x - mean) * (x - mean)).mean(axes, keepdim=True)
            with no_grad():
                # The running variance is an estimate for the population.
                self._track(self.running_mean, mean)
                self._track(self.running_variance, variance * (count / (count - 1)))
        else:
            mean = self.running_mean.reshape(shape)
            variance = self.running_variance.reshape(shape)
        scaled = (x - mean) / (variance + self.eps).sqrt()
        return scaled * self.weight.reshape(shape) + self.bias.reshape(shape)

    def _track(self, average: Buffer, new: Tensor) -> None:
        new = new.reshape(average.shape)
        average.assign((1 - self.momentum) * average + self.momentum * new)

    def extra_repr(self) -> str:
        return f"{self.weight.numel}, momentum={self.momentum}, eps={self.eps}"
