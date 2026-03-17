"""The .tnsr format: exact round trips, and refusal of damaged files."""

import json
import struct
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st
from hypothesis.extra import numpy as hnp

import tensora as ts
from tensora.cli import main
from tensora.serialize import FormatError, read_header

SHAPES = hnp.array_shapes(min_dims=0, max_dims=3, min_side=0, max_side=4)
ARRAYS = st.sampled_from(["f4", "f8", "i8", "?"]).flatmap(lambda d: hnp.arrays(d, SHAPES))


@given(st.dictionaries(st.text(max_size=8), ARRAYS, max_size=4))
def test_round_trip_keeps_every_bit(tmp_path_factory: Any, arrays: dict[str, Any]) -> None:
    path = tmp_path_factory.mktemp("files") / "a.tnsr"
    ts.save(path, {name: ts.tensor(a) for name, a in arrays.items()}, {"note": "é", "n": [1, None]})
    loaded = ts.load(path)
    assert loaded.metadata == {"note": "é", "n": [1, None]}
    assert list(loaded.tensors) == list(arrays)
    for name, a in arrays.items():
        b = loaded.tensors[name].numpy()
        assert (b.dtype, b.shape, b.tobytes()) == (a.dtype, a.shape, a.tobytes())


@pytest.fixture
def sample(tmp_path: Path) -> Path:
    path = tmp_path / "sample.tnsr"
    ts.save(path, {"a": ts.arange(6).reshape(2, 3), "b": ts.ones((2,))}, {"epoch": 3})
    return path


def rewrite(path: Path, **changes: Any) -> None:
    """Edits the header of a file but keeps its data."""
    content = path.read_bytes()
    length = struct.unpack_from("<Q", content, 8)[0]
    header = json.loads(content[16 : 16 + length]) | changes
    text = json.dumps(header).encode()
    path.write_bytes(content[:8] + struct.pack("<Q", len(text)) + text + content[16 + length :])


def test_data_is_aligned(sample: Path) -> None:
    header = read_header(sample)
    assert header.start % 64 == 0
    assert [entry.offset for entry in header.entries] == [0, 64]


def test_every_truncation_is_noticed(sample: Path) -> None:
    content = sample.read_bytes()
    for length in range(len(content)):
        sample.write_bytes(content[:length])
        with pytest.raises(FormatError):
            ts.load(sample)


def test_every_flipped_data_byte_is_noticed(sample: Path) -> None:
    start, content = read_header(sample).start, sample.read_bytes()
    for position in range(start, len(content)):
        damaged = bytearray(content)
        damaged[position] ^= 1
        sample.write_bytes(damaged)
        with pytest.raises(FormatError, match="wrong checksum"):
            ts.load(sample)


@pytest.mark.parametrize(
    ("entry", "message"),
    [
        ({"offset": 4096}, "leaves the file"),
        ({"offset": 60}, "overlaps"),
        ({"offset": -8}, "bad entry"),
        ({"shape": [2, -3]}, "bad entry"),
        ({"shape": [2**62, 2**62]}, "leaves the file"),
        ({"shape": [2.0]}, "bad entry"),
        ({"dtype": "object"}, "unknown dtype"),
        ({"dtype": ["float32"]}, "unknown dtype"),
        ({"name": "b"}, "same name"),
        ({"name": 1}, "bad entry"),
        ({"shape": None}, "damaged"),
    ],
)
def test_bad_entries_are_refused(sample: Path, entry: dict[str, Any], message: str) -> None:
    good = [
        {"name": "a", "dtype": "int64", "shape": [2, 3], "offset": 0},
        {"name": "b", "dtype": "float32", "shape": [2], "offset": 64},
    ]
    rewrite(sample, tensors=good)
    ts.load(sample)
    rewrite(sample, tensors=[good[0] | entry, good[1]])
    with pytest.raises(FormatError, match=message):
        ts.load(sample)


def test_other_versions_and_files_are_refused(sample: Path) -> None:
    content = bytearray(sample.read_bytes())
    content[4] = 2
    sample.write_bytes(content)
    with pytest.raises(FormatError, match="version 2 is not supported"):
        ts.load(sample)
    sample.write_bytes(b"PK\x03\x04" + bytes(100))
    with pytest.raises(FormatError, match=r"not a \.tnsr file"):
        ts.load(sample)


def test_a_failed_save_keeps_the_old_file(sample: Path) -> None:
    before = sample.read_bytes()
    with pytest.raises(TypeError):
        ts.save(sample, {}, {"bad": object()})
    with pytest.raises(ValueError, match="not JSON compliant"):
        ts.save(sample, {}, {"bad": float("nan")})
    assert sample.read_bytes() == before
    assert [p.name for p in sample.parent.iterdir()] == ["sample.tnsr"]


def test_inspect(sample: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["inspect", str(sample)]) == 0
    out = capsys.readouterr().out
    assert out.splitlines()[:2] == ["a  int64    2 x 3  48 B", "b  float32  2      8 B"]
    assert '"epoch": 3' in out
    sample.write_bytes(b"nope")
    assert main(["inspect", str(sample)]) == 1
    assert "not a .tnsr file" in capsys.readouterr().err


def test_gradcheck_command(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["gradcheck"]) == 0
    assert "gradients match finite differences" in capsys.readouterr().out


def test_float16_is_not_silently_accepted(tmp_path: Path) -> None:
    with pytest.raises(TypeError, match="unsupported dtype"):
        ts.save(tmp_path / "x.tnsr", {"x": ts.tensor(np.zeros(1, "f2"))})
