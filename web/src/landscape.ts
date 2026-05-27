// The measured loss landscape, and the helpers to read positions from it.

interface File {
  size: number;
  /** Size of the whole surface, where the part around the path is 1. */
  reach: number;
  /** Highest value, where the highest one around the path is 1. */
  scale: number;
  heights: string;
  path: [number, number][];
  losses: number[];
}

/** World units from the centre to the edge of the part around the path. */
const NEAR = 10;
/** World units between the lowest and the highest loss. */
export const RELIEF = 5.2;

export interface PathPoint {
  x: number;
  z: number;
  step: number;
  loss: number;
}

export interface Landscape {
  size: number;
  /** World units from the centre of the surface to its edge. */
  extent: number;
  /** Heights row by row. Around the path they run from 0 to 1. */
  heights: Float32Array;
  /** Points at equal distances along the path of the optimizer. */
  path: PathPoint[];
  /** Single steps of the optimizer, far enough apart to tell them apart. */
  beads: { x: number; z: number; share: number }[];
  height(x: number, z: number): number;
}

function decode(file: File): Float32Array {
  const bytes = Uint8Array.from(atob(file.heights), (c) => c.charCodeAt(0));
  const view = new DataView(bytes.buffer);
  return Float32Array.from({ length: file.size ** 2 }, (_, i) => {
    return (view.getUint16(i * 2, true) / 65535) * file.scale;
  });
}

/** The optimizer takes large steps first and tiny ones later. This spaces the
 * points evenly, so that scrolling moves the camera at a steady speed. */
function measurePath(file: File, count: number, gap: number) {
  const points = file.path.map(([u, v]) => [u * NEAR, v * NEAR] as const);
  const along = [0];
  for (let i = 1; i < points.length; i++) {
    const [a, b] = [points[i - 1]!, points[i]!];
    along.push(along[i - 1]! + Math.hypot(b[0] - a[0], b[1] - a[1]));
  }
  const total = along.at(-1)!;
  let last = 0;
  const beads = points.flatMap(([x, z], k) => {
    if (k === 0 || along[k]! - last < gap) return [];
    last = along[k]!;
    return [{ x, z, share: last / total }];
  });
  let i = 0;
  const path: PathPoint[] = Array.from({ length: count }, (_, k) => {
    const target = (k / (count - 1)) * total;
    while (i < points.length - 2 && along[i + 1]! < target) i++;
    const f = Math.min(1, (target - along[i]!) / (along[i + 1]! - along[i]! || 1));
    const mix = (a: number, b: number) => a + (b - a) * f;
    return {
      x: mix(points[i]![0], points[i + 1]![0]),
      z: mix(points[i]![1], points[i + 1]![1]),
      step: i + f,
      loss: mix(file.losses[i]!, file.losses[i + 1]!),
    };
  });
  return { path, beads };
}

export function createLandscape(file: File): Landscape {
  const { size } = file;
  const heights = decode(file);
  const extent = NEAR * file.reach;
  const height = (x: number, z: number) => {
    const u = Math.min(size - 1.001, Math.max(0, ((x / extent + 1) / 2) * (size - 1)));
    const v = Math.min(size - 1.001, Math.max(0, ((z / extent + 1) / 2) * (size - 1)));
    const [i, j] = [Math.floor(u), Math.floor(v)];
    const [f, g] = [u - i, v - j];
    const at = (a: number, b: number) => heights[b * size + a]!;
    const near = at(i, j) * (1 - f) + at(i + 1, j) * f;
    const far = at(i, j + 1) * (1 - f) + at(i + 1, j + 1) * f;
    return (near * (1 - g) + far * g) * RELIEF;
  };
  return { size, extent, heights, ...measurePath(file, 400, 0.17), height };
}

async function load(): Promise<Landscape> {
  const response = await fetch(`${import.meta.env.BASE_URL}landscape.json`);
  if (!response.ok) throw new Error(`landscape.json: ${response.status}`);
  return createLandscape(await response.json());
}

let loading: Promise<Landscape> | undefined;

/** The page and the scene share one download. */
export const loadLandscape = () => (loading ??= load());

/** Steepness of the path, from 0 on flat ground to 1 on its steepest part. */
export function steepness(land: Landscape): (share: number) => number {
  const drop = (share: number) => {
    const [a, b] = [pointAt(land.path, share - 0.03), pointAt(land.path, share + 0.03)];
    const run = Math.hypot(b.x - a.x, b.z - a.z) || 1;
    return Math.abs(land.height(b.x, b.z) - land.height(a.x, a.z)) / run;
  };
  const most = Math.max(...Array.from({ length: 101 }, (_, i) => drop(i / 100)));
  return (share) => drop(share) / most;
}

/** Point at a share of the path, from 0 at the start to 1 at the end. */
export function pointAt(path: PathPoint[], share: number): PathPoint {
  const position = Math.min(1, Math.max(0, share)) * (path.length - 1);
  const i = Math.min(path.length - 2, Math.floor(position));
  const [a, b, f] = [path[i]!, path[i + 1]!, position - i];
  const mix = (p: number, q: number) => p + (q - p) * f;
  return {
    x: mix(a.x, b.x),
    z: mix(a.z, b.z),
    step: mix(a.step, b.step),
    loss: mix(a.loss, b.loss),
  };
}
