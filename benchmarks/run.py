"""Time Tensora next to NumPy and PyTorch on the CPU.

    python benchmarks/run.py                 # print a table
    python benchmarks/run.py --json out.json # also write the numbers

Every library uses its default number of threads. Each task runs repeatedly for
about half a second after a warm-up, and the median time is reported. Build
Tensora with `maturin develop --release` first.
"""

import argparse
import json
import os
import platform
import statistics
import subprocess
import time
from collections.abc import Callable
from typing import Any

import numpy as np
import torch

import tensora as ts
from tensora import nn, optim

Task = Callable[[], object]
RNG = np.random.default_rng(0)


def array(*shape: int) -> Any:
    return RNG.normal(size=shape).astype(np.float32)


def elementwise() -> dict[str, Task]:
    a, b = array(1000, 1000), array(1000, 1000)
    x, y = ts.tensor(a), ts.tensor(b)
    p, q = torch.tensor(a), torch.tensor(b)
    return {"tensora": lambda: x * y + x, "numpy": lambda: a * b + a, "torch": lambda: p * q + p}


def reduction() -> dict[str, Task]:
    a = array(1000, 1000)
    x, p = ts.tensor(a), torch.tensor(a)
    return {
        "tensora": lambda: x.sum(axis=0),
        "numpy": lambda: a.sum(axis=0),
        "torch": lambda: p.sum(dim=0),
    }


def matmul(n: int) -> dict[str, Task]:
    a, b = array(n, n), array(n, n)
    x, y = ts.tensor(a), ts.tensor(b)
    p, q = torch.tensor(a), torch.tensor(b)
    return {"tensora": lambda: x @ y, "numpy": lambda: a @ b, "torch": lambda: p @ q}


def training(kind: str) -> dict[str, Task]:
    """One full step: forward, backward and an Adam update."""
    labels = RNG.integers(0, 10, 64)
    if kind == "mlp":
        images = array(64, 784)
        model: nn.Module = nn.Sequential(nn.Linear(784, 256), nn.ReLU(), nn.Linear(256, 10))
        other = torch.nn.Sequential(
            torch.nn.Linear(784, 256), torch.nn.ReLU(), torch.nn.Linear(256, 10)
        )
    else:
        images = array(64, 1, 28, 28)
        model = nn.Sequential(
            nn.Conv2d(1, 8, 3), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(8, 16, 3), nn.ReLU(), nn.MaxPool2d(2),
            nn.Flatten(), nn.Linear(400, 10),
        )  # fmt: skip
        other = torch.nn.Sequential(
            torch.nn.Conv2d(1, 8, 3), torch.nn.ReLU(), torch.nn.MaxPool2d(2),
            torch.nn.Conv2d(8, 16, 3), torch.nn.ReLU(), torch.nn.MaxPool2d(2),
            torch.nn.Flatten(), torch.nn.Linear(400, 10),
        )  # fmt: skip
    ours = optim.Adam(model.parameters())
    theirs = torch.optim.Adam(other.parameters())
    x, y = ts.tensor(images), ts.tensor(labels)
    p, q = torch.tensor(images), torch.tensor(labels)

    def tensora_step() -> None:
        ours.zero_grad()
        nn.cross_entropy(model(x), y).backward()
        ours.step()

    def torch_step() -> None:
        theirs.zero_grad()
        torch.nn.functional.cross_entropy(other(p), q).backward()
        theirs.step()

    return {"tensora": tensora_step, "torch": torch_step}


TASKS: dict[str, Callable[[], dict[str, Task]]] = {
    "a * b + a, 1000 x 1000": elementwise,
    "sum over rows, 1000 x 1000": reduction,
    "matmul, 64 x 64": lambda: matmul(64),
    "matmul, 512 x 512": lambda: matmul(512),
    "training step, MLP": lambda: training("mlp"),
    "training step, CNN": lambda: training("cnn"),
}


def measure(task: Task, seconds: float) -> float:
    """Median time of one run, in milliseconds."""
    until = time.perf_counter() + seconds / 4
    while time.perf_counter() < until:
        task()
    times: list[float] = []
    until = time.perf_counter() + seconds
    while time.perf_counter() < until or len(times) < 5:
        started = time.perf_counter()
        task()
        times.append(time.perf_counter() - started)
    return statistics.median(times) * 1000


def machine() -> str:
    if platform.system() == "Darwin":
        command = ["sysctl", "-n", "machdep.cpu.brand_string"]
        name = subprocess.run(command, capture_output=True, text=True, check=True).stdout.strip()
    else:
        name = platform.processor() or platform.machine()
    return f"{name}, {os.cpu_count()} cores, {platform.system()}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", help="write the numbers to this file")
    parser.add_argument("--seconds", type=float, default=0.5, help="time per measurement")
    options = parser.parse_args()

    results: dict[str, dict[str, float]] = {}
    print(f"{machine()}\n\n{'time in ms':<28}{'tensora':>10}{'numpy':>10}{'torch':>10}")
    for name, build in TASKS.items():
        times = {library: measure(task, options.seconds) for library, task in build().items()}
        results[name] = {library: round(value, 4) for library, value in times.items()}
        cells = [f"{times[k]:.3f}" if k in times else "-" for k in ("tensora", "numpy", "torch")]
        print(f"{name:<28}" + "".join(f"{cell:>10}" for cell in cells), flush=True)

    if options.json:
        versions = {"tensora": ts.__version__, "numpy": np.__version__, "torch": torch.__version__}
        with open(options.json, "w", encoding="utf-8") as file:
            json.dump({"machine": machine(), "versions": versions, "ms": results}, file, indent=2)
            file.write("\n")


if __name__ == "__main__":
    main()
