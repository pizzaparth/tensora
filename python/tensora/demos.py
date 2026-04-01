"""Demonstrations for the terminal: `tensora demo spiral` and `tensora demo mnist`."""

import math
import time
from collections.abc import Sequence
from typing import Any

from rich.color import Color
from rich.console import Console, Group
from rich.live import Live
from rich.progress import BarColumn, Progress, TextColumn, TimeRemainingColumn
from rich.style import Style
from rich.text import Text

import tensora as ts
from tensora import metrics, nn, optim
from tensora.data import DataLoader, TensorDataset, mnist, spirals
from tensora.train import Record, Trainer

CLASS_COLORS = ((224, 54, 140), (255, 210, 63), (72, 82, 220))
PAPER = (16, 14, 42)
FRAMES = 150
SPARKS = "▁▂▃▄▅▆▇█"


def _blend(a: Sequence[int], b: Sequence[int], share: float) -> tuple[int, int, int]:
    red, green, blue = (round(x + (y - x) * share) for x, y in zip(a, b, strict=True))
    return red, green, blue


def _pixels(rows: Sequence[Sequence[tuple[int, int, int]]]) -> Text:
    """Draws two rows of pixels per line, with the upper half block."""
    text = Text()
    for upper, lower in zip(rows[::2], rows[1::2], strict=True):
        for a, b in zip(upper, lower, strict=True):
            text.append("▀", Style(color=Color.from_rgb(*a), bgcolor=Color.from_rgb(*b)))
        text.append("\n")
    text.right_crop(1)
    return text


def sparkline(values: Sequence[float], width: int) -> str:
    """A small chart of the last values, on a logarithmic scale."""
    if not values:
        return ""
    step = max(1, math.ceil(len(values) / width))
    logs = [math.log(max(v, 1e-6)) for v in values[::step]]
    low, span = min(logs), (max(logs) - min(logs)) or 1
    return "".join(SPARKS[round((v - low) / span * (len(SPARKS) - 1))] for v in logs)


class _Map:
    """Decision regions of a classifier over the plane, with its data on top."""

    def __init__(self, points: ts.Tensor, labels: ts.Tensor, width: int, height: int) -> None:
        self.width, self.height = width, height
        across = (ts.arange(width).to("float32") + 0.5) / width * 2.3 - 1.15
        down = 1.15 - (ts.arange(height).to("float32") + 0.5) / height * 2.3
        x = across.broadcast_to(height, width).reshape(-1)
        y = down.unsqueeze(1).broadcast_to(height, width).reshape(-1)
        self.grid = ts.stack([x, y], axis=1)
        self.dots: dict[tuple[int, int], int] = {}
        for (px, py), label in zip(points.tolist(), labels.tolist(), strict=True):
            column = min(width - 1, max(0, int((px + 1.15) / 2.3 * width)))
            row = min(height - 1, max(0, int((1.15 - py) / 2.3 * height)))
            self.dots[row, column] = label

    def draw(self, model: nn.Module) -> Text:
        with ts.no_grad():
            chance = model(self.grid).softmax(axis=1).tolist()
        rows = []
        for r in range(self.height):
            row = []
            for c in range(self.width):
                dot = self.dots.get((r, c))
                if dot is None:
                    share = chance[r * self.width + c]
                    best = max(range(len(share)), key=share.__getitem__)
                    # Uncertain regions fade into the background.
                    row.append(_blend(PAPER, CLASS_COLORS[best], 0.55 * (share[best] * 1.5 - 0.5)))
                else:
                    row.append(CLASS_COLORS[dot])
            rows.append(row)
        return _pixels(rows)


def spiral(
    save: str | None = None,
    epochs: int = 60,
    fps: float = 25,
    console: Console | None = None,
) -> None:
    """Train a small network on three spiral arms and watch it draw the regions."""
    console = console or Console()
    ts.manual_seed(0)
    points, labels = spirals(200)
    train = DataLoader(TensorDataset(points, labels), batch_size=64, shuffle=True)
    held_out = DataLoader(TensorDataset(*spirals(100)), batch_size=300)
    model = nn.Sequential(
        nn.Linear(2, 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 3)
    )
    optimizer = optim.AdamW(model.parameters(), lr=0.01)
    width = max(24, min(64, console.width - 2, (console.height - 8) * 2))
    chart = _Map(points, labels, width, width - width % 2)

    losses: list[float] = []
    score = math.nan
    # Training takes about a second, which is too fast to follow. In a terminal
    # it waits after each picture, and that time is not counted as training.
    every = max(1, epochs * len(train) // FRAMES)
    waited = 0.0

    def frame(trainer: Trainer) -> Group:
        status = Text.assemble(
            (f"epoch {min(trainer.epoch + 1, epochs):>2}/{epochs}", "bold"),
            f"   loss {losses[-1]:.4f}   held-out accuracy "
            + ("..." if math.isnan(score) else f"{score:.1%}"),
        )
        curve = Text(sparkline(losses, width), "magenta")
        # Without colors, the picture would be a solid block.
        picture = [chart.draw(trainer.model)] if console.is_terminal else []
        return Group(status, *picture, curve)

    def on_step(trainer: Trainer, loss: float) -> None:
        nonlocal waited
        losses.append(loss)
        if console.is_terminal and trainer.step % every == 0:
            started = time.perf_counter()
            live.update(frame(trainer), refresh=True)
            time.sleep(max(0.0, 1 / fps - (time.perf_counter() - started)))
            waited += time.perf_counter() - started

    def on_epoch(trainer: Trainer, record: Record) -> None:
        nonlocal score
        score = record["val_accuracy"]

    trainer = Trainer(
        model,
        optimizer,
        nn.cross_entropy,
        metrics={"accuracy": metrics.accuracy},
        scheduler=optim.CosineDecay(optimizer, epochs * len(train)),
        on_step=on_step,
        on_epoch=on_epoch,
    )
    console.print(f"{model.num_parameters():,} parameters, {len(points)} points, CPU only\n")
    started = time.perf_counter()
    with Live(console=console, auto_refresh=False) as live:
        trainer.fit(train, held_out, epochs=epochs)
        seconds = time.perf_counter() - started - waited
        live.update(frame(trainer), refresh=True)
    console.print(f"\nTraining took {seconds:.1f} s for {trainer.step} steps.")
    _save(console, model, save, "spirals")


def mnist_model() -> nn.Sequential:
    """A small convolutional network for 28 by 28 images."""
    return nn.Sequential(
        nn.Conv2d(1, 8, 3, bias=False),
        nn.BatchNorm(8),
        nn.ReLU(),
        nn.MaxPool2d(2),
        nn.Conv2d(8, 16, 3, bias=False),
        nn.BatchNorm(16),
        nn.ReLU(),
        nn.MaxPool2d(2),
        nn.Flatten(),
        nn.Linear(16 * 5 * 5, 10),
    )


def digits(save: str | None = None, epochs: int = 3) -> None:
    """Train a convolutional network on MNIST and show what it reads."""
    console = Console()
    console.print("Loading MNIST. The first time this downloads about 10 MB.")
    ts.manual_seed(0)
    train = DataLoader(mnist("train"), batch_size=64, shuffle=True, drop_last=True)
    test = DataLoader(mnist("test"), batch_size=500)
    model = mnist_model()
    total = epochs * len(train)
    optimizer = optim.AdamW(model.parameters(), lr=3e-3)
    console.print(f"{model.num_parameters():,} parameters, 60,000 images, CPU only\n")

    with Progress(
        TextColumn("epoch {task.fields[epoch]}"),
        BarColumn(),
        TextColumn("loss {task.fields[loss]:.4f}"),
        TimeRemainingColumn(),
        console=console,
    ) as progress:
        task = progress.add_task("", total=total, epoch=1, loss=math.nan)

        def on_step(trainer: Trainer, loss: float) -> None:
            progress.update(task, advance=1, loss=loss, epoch=min(trainer.epoch + 1, epochs))

        def on_epoch(trainer: Trainer, record: Record) -> None:
            console.print(f"epoch {trainer.epoch}: test accuracy {record['val_accuracy']:.2%}")

        Trainer(
            model,
            optimizer,
            nn.cross_entropy,
            metrics={"accuracy": metrics.accuracy},
            scheduler=optim.CosineDecay(optimizer, total, warmup=100, floor=0.01),
            on_step=on_step,
            on_epoch=on_epoch,
        ).fit(train, test, epochs=epochs)

    images, labels = next(iter(test))
    model.eval()
    count = max(1, min(6, console.width // 29))
    with ts.no_grad():
        guesses: list[Any] = model(images[:count]).argmax(1).tolist()
    low, high = images.min().item(), images.max().item()
    rows = []
    for y in range(28):
        row = []
        for i in range(count):
            shades = images[i, 0, y].tolist()
            row += [_blend(PAPER, CLASS_COLORS[1], (v - low) / (high - low)) for v in shades]
            row.append(PAPER)
        rows.append(row)
    console.print()
    if console.is_terminal:
        console.print(_pixels(rows))
    console.print("".join(f"{f'read as {guess}':^29}" for guess in guesses))
    console.print("".join(f"{f'really {label}':^29}" for label in labels[:count].tolist()))
    _save(console, model, save, "mnist")


def _save(console: Console, model: nn.Module, path: str | None, task: str) -> None:
    if path is not None:
        ts.save(path, model.state_dict(), {"task": task, "model": repr(model)})
        console.print(f"Saved to {path}. Look inside with: tensora inspect {path}")
