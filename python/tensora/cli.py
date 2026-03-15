"""The `tensora` command."""

import argparse
import json
import sys
from collections.abc import Sequence

import tensora
from tensora._gradcases import CASES
from tensora.autograd import GradcheckError
from tensora.serialize import read_header


def _bytes(count: float) -> str:
    for unit in ("B", "KB", "MB"):
        if count < 1000:
            return f"{count:.0f} {unit}" if unit == "B" else f"{count:.1f} {unit}"
        count /= 1000
    return f"{count:.1f} GB"


def inspect(path: str) -> int:
    """Print what a .tnsr file holds."""
    header = read_header(path)
    rows = [(e.name, e.dtype, " x ".join(map(str, e.shape)) or "scalar", e) for e in header.entries]
    names = max([len(name) for name, *_ in rows], default=0)
    shapes = max([len(shape) for *_, shape, _ in rows], default=0)
    for name, dtype, shape, entry in rows:
        print(f"{name:<{names}}  {dtype:<7}  {shape:<{shapes}}  {_bytes(entry.size)}")
    total = sum(entry.size for entry in header.entries)
    print(f"\n{len(rows)} tensors, {_bytes(total)}, format version {header.version}")
    if header.metadata:
        print("metadata:", json.dumps(header.metadata, indent=2))
    return 0


def gradcheck() -> int:
    """Check the gradient of every differentiable operation."""
    failures = 0
    for case in CASES:
        try:
            case.check()
        except GradcheckError as error:
            failures += 1
            print(f"FAIL  {case.name}: {error}")
        else:
            print(f"ok    {case.name}")
    print(f"\n{len(CASES) - failures} of {len(CASES)} gradients match finite differences")
    return 1 if failures else 0


def main(arguments: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="tensora", description=tensora.__doc__)
    parser.add_argument("--version", action="version", version=f"tensora {tensora.__version__}")
    commands = parser.add_subparsers(dest="command", required=True)
    show = commands.add_parser("inspect", help="show what a .tnsr file holds")
    show.add_argument("path")
    commands.add_parser("gradcheck", help="check every gradient against finite differences")
    options = parser.parse_args(arguments)
    try:
        return inspect(options.path) if options.command == "inspect" else gradcheck()
    except (OSError, ValueError) as error:
        print(f"tensora: {error}", file=sys.stderr)
        return 1
