"""Record `tensora demo spiral` as an animation for the README and landing page.

The demo draws into a console that exists only in memory, and every frame is
painted from the characters and colors it printed. Needs Pillow.

    python scripts/record_demo.py
"""

import argparse
import io
import time
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont
from rich.console import Console
from rich.live import Live
from rich.segment import Segment

from tensora import demos

COLUMNS, CELL_W, CELL_H, MARGIN = 62, 9, 18, 18
BACKGROUND, TEXT = (16, 14, 58), (233, 238, 247)

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--font", default="/System/Library/Fonts/Menlo.ttc")
parser.add_argument("--output", type=Path, default=Path("docs"), help="folder for the results")
options = parser.parse_args()

font = ImageFont.truetype(options.font, 14)
console = Console(
    file=io.StringIO(), force_terminal=True, width=COLUMNS, height=60, color_system="truecolor"
)
frames: list[list[list[Segment]]] = []
update = Live.update


def record(self: Live, renderable: object, *, refresh: bool = False) -> None:
    frames.append(console.render_lines(renderable))  # type: ignore[arg-type]
    update(self, renderable, refresh=refresh)  # type: ignore[arg-type]


def paint(lines: list[list[Segment]], rows: int) -> Image.Image:
    size = (COLUMNS * CELL_W + 2 * MARGIN, rows * CELL_H + 2 * MARGIN)
    image = Image.new("RGB", size, BACKGROUND)
    draw = ImageDraw.Draw(image)
    for row, line in enumerate(lines):
        column = 0
        for text, style, _ in line:
            front = style.color.get_truecolor() if style and style.color else TEXT
            back = style.bgcolor.get_truecolor() if style and style.bgcolor else None
            for character in text:
                x, y = MARGIN + column * CELL_W, MARGIN + row * CELL_H
                column += 1
                if character == "▀":
                    middle = y + CELL_H // 2
                    draw.rectangle((x, y, x + CELL_W - 1, middle - 1), tuple(front))
                    if back:
                        draw.rectangle((x, middle, x + CELL_W - 1, y + CELL_H - 1), tuple(back))
                elif character in demos.SPARKS:
                    height = round((demos.SPARKS.index(character) + 1) / 8 * (CELL_H - 2))
                    draw.rectangle(
                        (x, y + CELL_H - height, x + CELL_W - 2, y + CELL_H - 1), tuple(front)
                    )
                else:
                    draw.text((x, y), character, tuple(front), font=font)
    return image


Live.update = record  # type: ignore[method-assign]
started = time.perf_counter()
demos.spiral(console=console, fps=1000)
rows = max(len(lines) for lines in frames)
images = [paint(lines, rows) for lines in frames]
options.output.mkdir(exist_ok=True)
# The last frame stays for three seconds before the animation starts again.
durations = [50] * (len(images) - 1) + [3000]
images[0].save(
    options.output / "demo.webp",
    save_all=True,
    append_images=images[1:],
    duration=durations,
    loop=0,
    quality=70,
    method=4,
)
images[-1].save(options.output / "demo-still.webp", quality=85)
print(f"{len(images)} frames, {images[0].size}, {time.perf_counter() - started:.1f} s")
