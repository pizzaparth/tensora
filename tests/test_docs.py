"""The code in the documentation has to run."""

import re
import runpy
import subprocess
import sys
from pathlib import Path

import pytest

import tensora as ts

ROOT = Path(__file__).parent.parent
BLOCKS = [
    pytest.param(code, id=f"{file}-{i}")
    for file in ("README.md", "docs/tutorial.md")
    for i, code in enumerate(
        re.findall(r"```python\n(.*?)```", (ROOT / file).read_text(encoding="utf-8"), re.DOTALL)
    )
]


@pytest.mark.parametrize("code", BLOCKS)
def test_example_runs(code: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    ts.manual_seed(0)
    exec(compile(code, "example", "exec"), {"__name__": "example"})


def test_quickstart_matches_the_landing_page(capsys: pytest.CaptureFixture[str]) -> None:
    runpy.run_path(str(ROOT / "examples" / "quickstart.py"))
    printed = capsys.readouterr().out.strip()
    page = (ROOT / "web" / "src" / "App.tsx").read_text(encoding="utf-8")
    assert f">{printed}<" in page


def test_api_reference_is_up_to_date() -> None:
    script = ROOT / "scripts" / "api_reference.py"
    subprocess.run([sys.executable, str(script), "--check"], check=True)
