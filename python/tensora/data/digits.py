"""The MNIST handwritten digits, downloaded once and then kept."""

import gzip
import hashlib
import os
import struct
import urllib.request
from pathlib import Path
from typing import Any, Literal

import numpy as np
import numpy.typing as npt

from tensora._core import tensor
from tensora.data.loading import TensorDataset

SOURCE = "https://ossci-datasets.s3.amazonaws.com/mnist/"
FILES = {
    "train": ("train-images-idx3-ubyte", "train-labels-idx1-ubyte"),
    "test": ("t10k-images-idx3-ubyte", "t10k-labels-idx1-ubyte"),
}
CHECKSUMS = {
    "t10k-images-idx3-ubyte": "8d422c7b0a1c1c79245a5bcf07fe86e33eeafee792b84584aec276f5a2dbc4e6",
    "t10k-labels-idx1-ubyte": "f7ae60f92e00ec6debd23a6088c31dbd2371eca3ffa0defaefb259924204aec6",
    "train-images-idx3-ubyte": "440fcabf73cc546fa21475e81ea370265605f56be210a4024d2ca8f203523609",
    "train-labels-idx1-ubyte": "3552534a0a558bbed6aed32b30c495cca23d567ec52cac8be1a0730e8010255c",
}
MEAN, STD = 0.1307, 0.3081
"""Average and spread of the training pixels, on a scale from 0 to 1."""


def cache_directory() -> Path:
    """`TENSORA_HOME` if it is set, and `~/.cache/tensora` otherwise."""
    home = os.environ.get("TENSORA_HOME")
    return Path(home) if home else Path.home() / ".cache" / "tensora"


def _fetch(name: str, folder: Path) -> bytes:
    path = folder / f"{name}.gz"
    if path.exists():
        content = path.read_bytes()
        if hashlib.sha256(content).hexdigest() == CHECKSUMS[name]:
            return content
    with urllib.request.urlopen(f"{SOURCE}{name}.gz", timeout=60) as response:
        content = bytes(response.read())
    if hashlib.sha256(content).hexdigest() != CHECKSUMS[name]:
        raise ValueError(f"mnist: {name} was downloaded with the wrong checksum")
    folder.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(f".{os.getpid()}.part")
    partial.write_bytes(content)
    partial.replace(path)
    return content


def parse_idx(content: bytes) -> npt.NDArray[Any]:
    """Read an IDX file of bytes, the format MNIST uses."""
    zeros, kind, ndim = struct.unpack_from(">HBB", content)
    if zeros != 0 or kind != 8:
        raise ValueError("mnist: not an IDX file of bytes")
    shape = struct.unpack_from(f">{ndim}I", content, 4)
    return np.frombuffer(content, np.uint8, offset=4 + 4 * ndim).reshape(shape)


def mnist(
    split: Literal["train", "test"], folder: str | os.PathLike[str] | None = None
) -> TensorDataset:
    """Images shaped (samples, 1, 28, 28) with standardized pixels, and labels.

    The first call downloads about 10 MB and checks it against known hashes.
    """
    target = cache_directory() / "mnist" if folder is None else Path(folder)
    images, labels = (parse_idx(gzip.decompress(_fetch(name, target))) for name in FILES[split])
    pixels = (images.astype(np.float32) / 255 - MEAN) / STD
    return TensorDataset(
        tensor(pixels.astype(np.float32)[:, None]), tensor(labels.astype(np.int64))
    )
