"""The terminal demos, run briefly and without a real terminal."""

from io import StringIO
from pathlib import Path

import pytest
from rich.console import Console

import tensora as ts
from tensora import demos
from tensora.cli import main
from tensora.data import TensorDataset


def test_spiral_draws_and_saves(tmp_path: Path) -> None:
    out = StringIO()
    console = Console(file=out, force_terminal=True, width=60, height=40, color_system="truecolor")
    demos.spiral(str(tmp_path / "spiral.tnsr"), epochs=3, fps=1000, console=console)
    assert "▀" in out.getvalue()
    assert "held-out accuracy" in out.getvalue()
    assert len(ts.load(tmp_path / "spiral.tnsr").tensors) == 6


def test_plain_output_has_no_picture(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["demo", "spiral", "--epochs", "1"]) == 0
    text = capsys.readouterr().out
    assert "held-out accuracy" in text
    assert "▀" not in text


def test_mnist_demo_with_random_digits(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def fake(split: str) -> TensorDataset:
        labels = (ts.Generator(0).permutation(256) < 128).to("int64")
        return TensorDataset(ts.rand((256, 1, 28, 28)), labels)

    monkeypatch.setattr(demos, "mnist", fake)
    monkeypatch.setenv("COLUMNS", "100")
    assert main(["demo", "mnist", "--epochs", "30"]) == 0
    text = capsys.readouterr().out
    assert "epoch 30: test accuracy" in text
    assert text.count("really") == 3


def test_sparkline() -> None:
    assert demos.sparkline([], 10) == ""
    assert demos.sparkline([1.0, 1.0], 10) == "▁▁"
    line = demos.sparkline([10.0**-i for i in range(100)], 10)
    assert len(line) == 10
    assert (line[0], line[-1]) == ("█", "▁")
