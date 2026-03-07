"""The .tnsr file format: named tensors plus JSON metadata.

The layout is described in docs/file-format.md. Loading only parses JSON and
copies numbers, so a file from someone else cannot run code.
"""

import json
import math
import os
import struct
import tempfile
import zlib
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, get_args

import numpy as np

from tensora._core import Tensor, tensor
from tensora._types import DType

MAGIC = b"TNSR"
VERSION = 1
ALIGNMENT = 64
_PREFIX = struct.Struct("<4sIQ")
_CODES = {"float32": "<f4", "float64": "<f8", "int64": "<i8", "bool": "?"}


class FormatError(ValueError):
    """The file is damaged, or it is not a .tnsr file."""


@dataclass(frozen=True)
class Entry:
    """Where one tensor lies in the data part of a file."""

    name: str
    dtype: DType
    shape: tuple[int, ...]
    offset: int

    @property
    def size(self) -> int:
        return math.prod(self.shape) * np.dtype(_CODES[self.dtype]).itemsize


@dataclass(frozen=True)
class Header:
    version: int
    metadata: dict[str, Any]
    entries: tuple[Entry, ...]
    checksum: int
    start: int
    """Position of the data part in the file."""


@dataclass(frozen=True)
class Contents:
    tensors: dict[str, Tensor]
    metadata: dict[str, Any]


def _align(position: int) -> int:
    return -(-position // ALIGNMENT) * ALIGNMENT


def save(
    path: str | os.PathLike[str],
    tensors: Mapping[str, Tensor],
    metadata: Mapping[str, Any] | None = None,
) -> None:
    """Write tensors and JSON metadata to a .tnsr file.

    The file is written under another name first and then moved into place, so
    an interrupted save never damages an existing file.
    """
    path = Path(path)
    data = bytearray()
    entries = []
    for name, value in tensors.items():
        data.extend(bytes(_align(len(data)) - len(data)))
        entries.append(
            {"name": name, "dtype": value.dtype, "shape": value.shape, "offset": len(data)}
        )
        data.extend(value.numpy().astype(_CODES[value.dtype]).tobytes())
    header = {
        "metadata": dict(metadata or {}),
        "tensors": entries,
        "bytes": len(data),
        "checksum": zlib.crc32(data),
    }
    text = json.dumps(header, allow_nan=False).encode()
    # Spaces after the JSON move the data to an aligned position.
    text = text.ljust(_align(_PREFIX.size + len(text)) - _PREFIX.size)

    handle, temporary = tempfile.mkstemp(dir=path.parent, prefix=path.name, suffix=".tmp")
    try:
        with os.fdopen(handle, "wb") as file:
            file.write(_PREFIX.pack(MAGIC, VERSION, len(text)))
            file.write(text)
            file.write(data)
            file.flush()
            os.fsync(file.fileno())
        os.replace(temporary, path)
    except BaseException:
        os.unlink(temporary)
        raise


def _entry(raw: Any) -> Entry:
    name, dtype, shape, offset = raw["name"], raw["dtype"], raw["shape"], raw["offset"]
    whole = [offset, *shape]
    if not isinstance(name, str) or not all(type(n) is int and n >= 0 for n in whole):
        raise FormatError(f"bad entry for tensor {name!r}")
    if dtype not in get_args(DType):
        raise FormatError(f"tensor {name!r} has unknown dtype {dtype!r}")
    return Entry(name, dtype, tuple(shape), offset)


def _parse(content: bytes) -> Header:
    if len(content) < _PREFIX.size or content[: len(MAGIC)] != MAGIC:
        raise FormatError("not a .tnsr file")
    _, version, length = _PREFIX.unpack_from(content)
    if version != VERSION:
        raise FormatError(f"format version {version} is not supported, only {VERSION}")
    start = _PREFIX.size + length
    if start > len(content):
        raise FormatError("the file is cut off inside the header")
    try:
        raw = json.loads(content[_PREFIX.size : start])
        entries = tuple(_entry(item) for item in raw["tensors"])
        metadata, size, checksum = raw["metadata"], raw["bytes"], raw["checksum"]
    except (KeyError, TypeError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise FormatError(f"the header is damaged: {error}") from error
    if not isinstance(metadata, dict):
        raise FormatError("the header is damaged: metadata is not an object")
    if len(content) - start != size:
        raise FormatError(f"expected {size} bytes of data, found {len(content) - start}")
    if len({entry.name for entry in entries}) != len(entries):
        raise FormatError("two tensors have the same name")
    end = 0
    for entry in sorted(entries, key=lambda entry: (entry.offset, entry.size)):
        if entry.offset < end or entry.offset + entry.size > size:
            raise FormatError(f"tensor {entry.name!r} overlaps another or leaves the file")
        end = entry.offset + entry.size
    return Header(version, metadata, entries, checksum, start)


def read_header(path: str | os.PathLike[str]) -> Header:
    """Names, shapes and metadata, without creating any tensor."""
    return _parse(Path(path).read_bytes())


def load(path: str | os.PathLike[str]) -> Contents:
    """Read a .tnsr file. Every size, position and the checksum are verified."""
    content = Path(path).read_bytes()
    header = _parse(content)
    data = memoryview(content)[header.start :]
    if zlib.crc32(data) != header.checksum:
        raise FormatError("the data is damaged: wrong checksum")
    tensors = {}
    for entry in header.entries:
        part = data[entry.offset : entry.offset + entry.size]
        tensors[entry.name] = tensor(np.frombuffer(part, _CODES[entry.dtype]).reshape(entry.shape))
    return Contents(tensors, header.metadata)
