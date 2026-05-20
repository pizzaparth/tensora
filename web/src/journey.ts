// Where the visitor is on the way down. Scrolling writes these values, and the
// 3D scene and the page read them.

export const journey = {
  /** Share of the optimizer's path, from 0 to 1. */
  share: 0,
  /** Where the pointer is, from -1 to 1 across the window. */
  pointer: { x: 0, y: 0 },
  /** Set by the scene. Drops a ball at a place on the terrain. */
  drop: (_x: number, _z: number) => {},
};

/** Each section names the share of the path that belongs to its middle. */
export function readShare(sections: HTMLElement[]): number {
  const middle = window.innerHeight / 2;
  const stops = sections.flatMap((section) => {
    const { top, bottom } = section.getBoundingClientRect();
    const share = Number(section.dataset.share);
    // A section taller than the screen keeps the camera still while it passes.
    const half = Math.min(middle, (bottom - top) / 2);
    return [
      { at: top + half, share },
      { at: bottom - half, share },
    ];
  });
  if (middle <= stops[0]!.at) return stops[0]!.share;
  for (let i = 1; i < stops.length; i++) {
    const [a, b] = [stops[i - 1]!, stops[i]!];
    if (middle <= b.at) {
      const f = (middle - a.at) / (b.at - a.at || 1);
      return a.share + (b.share - a.share) * f;
    }
  }
  return stops.at(-1)!.share;
}

type Rgb = [number, number, number];
const SKY: [number, Rgb][] = [
  [0, [233, 238, 247]],
  [0.26, [207, 196, 248]],
  [0.4, [150, 60, 160]],
  [0.5, [66, 22, 112]],
  [1, [27, 31, 168]],
];

/** Colour of the page and the haze, from high loss to low loss. */
export function skyAt(share: number): Rgb {
  const next = SKY.findIndex(([stop]) => share <= stop);
  if (next <= 0) return SKY[next === 0 ? 0 : SKY.length - 1]![1];
  const [[from, a], [to, b]] = [SKY[next - 1]!, SKY[next]!];
  const f = (share - from) / (to - from);
  return a.map((v, i) => v + (b[i]! - v) * f) as Rgb;
}

/** Above this share the page is dark and text turns light. */
export const DUSK = 0.38;
