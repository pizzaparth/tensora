"""Write docs/api.md from the signatures and docstrings of the package.

python scripts/api_reference.py          # write the file
python scripts/api_reference.py --check  # fail if the file is out of date
"""

import difflib
import inspect
import re
import sys
from pathlib import Path
from types import ModuleType

import tensora
from tensora import autograd, data, metrics, nn, optim, train

OUTPUT = Path(__file__).parent.parent / "docs" / "api.md"
INTRODUCTION = """# API reference

This file is generated from the docstrings by `scripts/api_reference.py`.
The [tutorial](tutorial.md) is a better place to start.
"""
MODULES: list[tuple[ModuleType, str]] = [
    (tensora, "Tensors, creation functions, `save` and `load`."),
    (nn, "Layers and losses."),
    (optim, "Optimizers, learning-rate schedules and gradient clipping."),
    (data, "Datasets and batches."),
    (train, "The training loop."),
    (metrics, "Numbers that describe how good a model is."),
    (autograd, "Tools around automatic differentiation."),
]


def signature(value: object) -> str:
    """Names and defaults. The types are in the stubs, and names read better alone."""
    try:
        found = inspect.signature(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return ""
    plain = [
        p.replace(annotation=p.empty)
        for name, p in found.parameters.items()
        if name not in ("self", "cls")
    ]
    text = str(found.replace(parameters=plain, return_annotation=found.empty))
    return text.replace("(/, ", "(").replace("(/)", "()")


def paragraphs(value: object) -> str:
    text = inspect.getdoc(value) or ""
    # Indented blocks are examples.
    return re.sub(r"(?m)^    .*(?:\n(?:    .*)?)*", lambda m: _code(m[0]), text).strip()


def _code(block: str) -> str:
    return "```python\n" + inspect.cleandoc(block) + "\n```\n"


def members(cls: type) -> list[str]:
    lines = []
    for name, member in sorted(vars(cls).items()):
        documented = inspect.getdoc(member)
        # A plain value, such as a flag, would show the documentation of its type.
        described = inspect.isroutine(member) or inspect.isdatadescriptor(member)
        if name.startswith("_") or not documented or not described:
            continue
        call = "" if inspect.isdatadescriptor(member) else signature(member)
        summary = " ".join(documented.split("\n\n")[0].split())
        lines.append(f"- `{name}{call}`: {summary}")
    return lines


def public(module: ModuleType) -> list[str]:
    names: list[str] = getattr(module, "__all__", None) or [
        name for name, value in vars(module).items() if inspect.getmodule(value) is module
    ]
    return [n for n in names if not n.startswith("_") and callable(getattr(module, n))]


def render() -> str:
    parts = [INTRODUCTION]
    for module, summary in MODULES:
        parts.append(f"## {module.__name__}\n\n{summary}\n")
        for name in sorted(public(module), key=str.lower):
            value = getattr(module, name)
            if isinstance(value, type):
                parts.append(f"### {name}\n\n`{name}{signature(value)}`\n\n{paragraphs(value)}\n")
                if lines := members(value):
                    parts.append("\n".join(lines) + "\n")
            elif inspect.isroutine(value):
                parts.append(f"### {name}\n\n`{name}{signature(value)}`\n\n{paragraphs(value)}\n")
    return re.sub(r"\n{3,}", "\n\n", "\n".join(parts))


if __name__ == "__main__":
    text = render()
    if "--check" in sys.argv:
        saved = OUTPUT.read_text(encoding="utf-8")
        if saved != text:
            changes = difflib.unified_diff(saved.splitlines(), text.splitlines(), lineterm="", n=0)
            print("\n".join(changes))
            sys.exit("docs/api.md is out of date: run scripts/api_reference.py")
    else:
        OUTPUT.write_text(text, encoding="utf-8")
