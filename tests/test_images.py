"""Convolution, pooling, batch normalization and the MNIST reader."""

import gzip
import hashlib
import struct
from pathlib import Path

import pytest

import tensora as ts
from tensora import nn
from tensora.autograd import gradcheck
from tensora.data import digits


def double(layer: nn.Module) -> nn.Module:
    """The same layer in float64, for gradient checks."""
    for name, value in list(vars(layer).items()):
        if isinstance(value, nn.Parameter | nn.Buffer):
            setattr(layer, name, type(value)(value.to("float64")))
    return layer


def test_convolution_by_hand() -> None:
    layer = nn.Conv2d(1, 1, 2)
    layer.weight = nn.Parameter(ts.tensor([[[[1.0, 2.0], [3.0, 4.0]]]]))
    image = ts.arange(9).to("float32").reshape(1, 1, 3, 3)
    # The top left window holds 0, 1, 3, 4: 0*1 + 1*2 + 3*3 + 4*4 = 27.
    assert layer(image).tolist() == [[[[27, 37], [57, 67]]]]


def test_layer_gradients() -> None:
    x = ts.Generator(0).normal((2, 2, 5, 4), dtype="float64")
    for layer in (
        nn.Conv2d(2, 3, (3, 2), stride=(2, 1), padding=1),
        nn.MaxPool2d(2),
        nn.AvgPool2d(3, stride=1),
        nn.BatchNorm(2),
    ):
        gradcheck(double(layer), [x])


def test_convolution_reports_wrong_input() -> None:
    layer = nn.Conv2d(3, 4, 3)
    with pytest.raises(ValueError, match=r"needs images \(samples, 3, height, width\)"):
        layer(ts.zeros((1, 1, 8, 8)))
    with pytest.raises(ValueError, match="does not fit an image"):
        layer(ts.zeros((1, 3, 2, 8)))
    with pytest.raises(ValueError, match="at least 1"):
        nn.Conv2d(3, 4, 3, stride=0)(ts.zeros((1, 3, 8, 8)))


def test_batch_norm_switches_between_batch_and_running_statistics() -> None:
    layer = nn.BatchNorm(2, momentum=0.5)
    x = ts.Generator(0).normal((64, 2), 3, 2)
    out = layer(x)
    assert out.mean(axis=0).abs().max().item() < 1e-5
    for _ in range(20):
        layer(x)
    layer.eval()
    # The averages have settled, so one sample gives nearly the batch result.
    assert (layer(x[:1]) - out[:1]).abs().max().item() < 0.05
    before = layer.running_mean.tolist()
    layer(x + 100)
    assert layer.running_mean.tolist() == before
    assert layer.state_dict().keys() == {"weight", "bias", "running_mean", "running_variance"}
    with pytest.raises(ValueError, match="more than one value"):
        layer.train()(x[:1])


def idx(values: bytes, *shape: int) -> bytes:
    header = struct.pack(f">HBB{len(shape)}I", 0, 8, len(shape), *shape)
    return gzip.compress(header + values)


def test_mnist_uses_the_cache_and_checks_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    images, labels = digits.FILES["test"]
    files = {images: idx(bytes(range(256)) * 6 + bytes(32), 2, 28, 28), labels: idx(b"\x07\x02", 2)}
    for name, content in files.items():
        (tmp_path / f"{name}.gz").write_bytes(content)
        monkeypatch.setitem(digits.CHECKSUMS, name, hashlib.sha256(content).hexdigest())
    monkeypatch.setattr(digits, "SOURCE", (tmp_path / "missing").as_uri() + "/")

    x, y = digits.mnist("test", tmp_path).tensors
    assert (x.shape, x.dtype, y.tolist()) == ((2, 1, 28, 28), "float32", [7, 2])
    assert x[0, 0, 0, 0].item() == pytest.approx(-digits.MEAN / digits.STD)

    # A damaged file is not used. It would be downloaded again.
    (tmp_path / f"{labels}.gz").write_bytes(b"damaged")
    with pytest.raises(OSError):
        digits.mnist("test", tmp_path)
