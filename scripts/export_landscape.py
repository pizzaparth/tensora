"""Measure the loss landscape around a real training run, for the landing page.

The spiral classifier has thousands of parameters, so its loss surface cannot
be drawn directly. This script records the parameters at every step, finds the
two directions that explain most of the path (principal components), and
evaluates the loss on a grid in the plane they span. The plane goes through the
final parameters.

    python scripts/export_landscape.py
"""

import argparse
import base64
import json
import math
from pathlib import Path

import numpy as np
import numpy.typing as npt

import tensora as ts
from tensora import metrics, nn, optim
from tensora._gradcases import CASES
from tensora.data import spirals

Array = npt.NDArray[np.float64]

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--web", default="web", help="folder of the landing page")
parser.add_argument("--grid", type=int, default=351, help="points along each side")
parser.add_argument("--steps", type=int, default=400)
parser.add_argument("--margin", type=float, default=1.2, help="space around the path")
parser.add_argument("--reach", type=float, default=2.8, help="how far the surroundings go")
options = parser.parse_args()

ts.manual_seed(0)
x, y = spirals(200)
model = nn.Sequential(nn.Linear(2, 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 3))
parameters = model.parameters()
optimizer = optim.AdamW(parameters, lr=0.01, weight_decay=0.3)
schedule = optim.CosineDecay(optimizer, options.steps, floor=0.05)


def flatten() -> Array:
    return np.concatenate([p.numpy().reshape(-1) for p in parameters]).astype(np.float64)


def loss_at(vector: Array) -> float:
    position = 0
    with ts.no_grad():
        for p in parameters:
            part = vector[position : position + p.numel].reshape(p.shape).astype(np.float32)
            p.assign(ts.tensor(part))
            position += p.numel
        return nn.cross_entropy(model(x), y).item()


weights, losses = [flatten()], []
for _ in range(options.steps):
    optimizer.zero_grad()
    loss = nn.cross_entropy(model(x), y)
    losses.append(loss.item())
    loss.backward()
    optimizer.step()
    schedule.step()
    weights.append(flatten())
with ts.no_grad():
    losses.append(nn.cross_entropy(model(x), y).item())
accuracy = metrics.accuracy(model(x), y)

final = weights[-1]
offsets: Array = np.stack(weights) - final
_left, singular, directions = np.linalg.svd(offsets, full_matrices=False)
path = offsets @ directions[:2].T
explained = float((singular[:2] ** 2).sum() / (singular**2).sum())

lowest, highest = path.min(axis=0), path.max(axis=0)
centre, half = (lowest + highest) / 2, float((highest - lowest).max()) / 2 * (1 + options.margin)
axis = np.linspace(-half, half, options.grid) * options.reach


def at(u: float, v: float) -> float:
    return loss_at(final + (centre[0] + u) * directions[0] + (centre[1] + v) * directions[1])


surface = np.array([[at(u, v) for u in axis] for v in axis])

# Heights are stored as 16-bit steps on a logarithmic scale.
logs = np.log(surface)
bottom, top = float(logs.min()), float(logs.max())
# The colors follow the part around the path. The surroundings may rise above it.
near = logs[np.ix_(np.abs(axis) <= half, np.abs(axis) <= half)]
scale = (top - bottom) / (float(near.max()) - bottom)
steps = np.round((logs - bottom) / (top - bottom) * 65535).astype("<u2")


def neuron() -> dict[str, dict[str, float]]:
    """Values and gradients of `loss = (tanh(w * x + b) - y) ** 2`, for the graph.

    Only leaves keep a gradient. For a value in the middle, the rest of the
    expression is run again with that value as a leaf.
    """
    inputs = {"w": 0.8, "x": 1.5, "b": -0.4, "y": 1.0}
    names = ["product", "sum", "tanh", "error", "loss"]

    def run(start: str, value: ts.Tensor) -> dict[str, ts.Tensor]:
        v = {name: ts.tensor(number) for name, number in inputs.items()}
        v[start] = value
        rules = {
            "product": lambda: v["w"] * v["x"],
            "sum": lambda: v["product"] + v["b"],
            "tanh": lambda: v["sum"].tanh(),
            "error": lambda: v["tanh"] - v["y"],
            "loss": lambda: v["error"] ** 2,
        }
        for name in names:
            if name != start:
                v[name] = rules[name]()
        return v

    values = {k: t.item() for k, t in run("w", ts.tensor(inputs["w"])).items()}
    out = {}
    for name, number in values.items():
        leaf = ts.tensor(number, requires_grad=True)
        run(name, leaf)["loss"].backward()
        assert leaf.grad is not None
        out[name] = {"value": round(number, 4), "grad": round(leaf.grad.item(), 4)}
    return out


# Small numbers that appear in the text of the page.
facts = {
    "neuron": neuron(),
    "gradchecks": len(CASES),
    "parameters": model.num_parameters(),
    "steps": options.steps,
    "accuracy": round(accuracy, 4),
    "explained": round(explained, 4),
    "firstLoss": round(losses[0], 4),
    "lastLoss": round(losses[-1], 4),
}
landscape = {
    "size": options.grid,
    "reach": options.reach,
    "scale": round(scale, 5),
    "heights": base64.b64encode(steps.tobytes()).decode(),
    # Positions run from -1 to 1 across the part around the path.
    "path": [[round(float(c), 4) for c in point] for point in (path - centre) / half],
    "losses": [round(value, 5) for value in losses],
}
web = Path(options.web)
(web / "src" / "facts.json").write_text(json.dumps(facts, indent=2) + "\n", encoding="utf-8")
(web / "public" / "landscape.json").write_text(
    json.dumps(landscape, separators=(",", ":")), encoding="utf-8"
)
print(
    f"loss {losses[0]:.3f} to {losses[-1]:.4f}, accuracy {accuracy:.1%}, "
    f"plane explains {explained:.0%}, surface from {math.exp(bottom):.4f} to {math.exp(top):.1f}"
)
