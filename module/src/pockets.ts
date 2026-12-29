import type { Manifold, ManifoldToplevel } from 'manifold-3d';
import type { OcctKernel } from 'occt-wasm';
import type { GridSpec, Pocket } from '../../interface/protocol';
import { cross, dot, minus, type Point } from './result-mesh';

type Shape = ReturnType<OcctKernel['importStep']>;

/** Of the circle, whose polygon has the same area. */
const SIDES = 128;
/** So much longer beyond the open end than the pocket, as a share of its radius: no skin may stay there. */
const LONGER = 0.01;

/** Along the pocket from its floor, and two directions across it, all of length 1. */
function frameOf({ from, to }: Pocket): { readonly u: Point; readonly v: Point; readonly along: Point; readonly length: number } {
  const way = minus(to, from);
  const length = Math.hypot(...way);
  const along: Point = [way[0] / length, way[1] / length, way[2] / length];
  const least = along.map(Math.abs).reduce((best, x, d, all) => (x < (all[best] ?? 0) ? d : best), 0);
  const side = cross(along, [least === 0 ? 1 : 0, least === 1 ? 1 : 0, least === 2 ? 1 : 0]);
  const size = Math.hypot(...side);
  const u: Point = [side[0] / size, side[1] / size, side[2] / size];
  return { u, v: cross(along, u), along, length };
}

export function pocketIn({ Manifold: Solid }: ManifoldToplevel, pocket: Pocket): Manifold {
  const { u, v, along, length } = frameOf(pocket);
  const radius = pocket.radius * Math.sqrt((2 * Math.PI) / (SIDES * Math.sin((2 * Math.PI) / SIDES)));
  const upright = Solid.cylinder(length + LONGER * pocket.radius, radius, radius, SIDES);
  try {
    return upright.transform([...u, 0, ...v, 0, ...along, 0, ...pocket.from, 1]);
  } finally {
    upright.delete();
  }
}

export function pocketInStep(kernel: OcctKernel, pocket: Pocket): Shape {
  const { u, v, along, length } = frameOf(pocket);
  const row = (d: 0 | 1 | 2) => [u[d], v[d], along[d], pocket.from[d]];
  return kernel.transform(kernel.makeCylinder(pocket.radius, length + LONGER * pocket.radius), [...row(0), ...row(1), ...row(2)]);
}

/**
 * The density with the material around the pockets going on into them, for a cut there: in the result it ends with whole cells,
 * up to half of one beside floor and side.
 */
export function upToPockets({ cells, size, origin }: GridSpec, density: Float32Array, pockets: readonly Pocket[]): Float32Array {
  const filled = density.slice();
  const [nx, ny, nz] = [cells[0] + 1, cells[1] + 1, cells[2] + 1];
  const nodeAt = (i: number, j: number, k: number) => (i >= 0 && i < nx && j >= 0 && j < ny && k >= 0 && k < nz ? i + nx * (j + ny * k) : -1);
  const place = (i: number, j: number, k: number): Point => [origin[0] + i * size[0], origin[1] + j * size[1], origin[2] + k * size[2]];
  const steps = Array.from({ length: 27 }, (_, n) => [n % 3 - 1, Math.floor(n / 3) % 3 - 1, Math.floor(n / 9) - 1] as const).filter((step) => step.some((x) => x !== 0));
  /** Beside a cell that a pocket empties, and not filled yet. */
  const open = new Set<number>();
  const frames = pockets.map((pocket) => ({ ...pocket, ...frameOf(pocket) }));
  const inPocket = ({ from, along, length, radius }: (typeof frames)[number], p: Point) => {
    const off = minus(p, from);
    const above = dot(off, along);
    const out = minus(off, [above * along[0], above * along[1], above * along[2]]);
    return { above, out, across: Math.hypot(...out), isIn: above >= 0 && above <= length && Math.hypot(...out) <= radius };
  };
  for (let k = 0; k < cells[2]; k++) {
    for (let j = 0; j < cells[1]; j++) {
      for (let i = 0; i < cells[0]; i++) {
        const center = place(i + 0.5, j + 0.5, k + 0.5);
        if (frames.some((frame) => inPocket(frame, center).isIn)) for (let c = 0; c < 8; c++) open.add(nodeAt(i + (c & 1), j + (c >> 1 & 1), k + (c >> 2)));
      }
    }
  }
  // The second time for the first nodes inside, which the surface needs beyond the cut
  for (let time = 0; time < 2; time++) {
    const now: [number, number][] = [];
    for (const n of open) {
      const at = [n % nx, Math.floor(n / nx) % ny, Math.floor(n / (nx * ny))] as const;
      const p = place(...at);
      const { along, radius, above, out, across } = frames.map((frame) => ({ ...frame, ...inPocket(frame, p) }))
        .reduce((a, b) => (Math.max(-a.above, a.across - a.radius) <= Math.max(-b.above, b.across - b.radius) ? a : b));
      // Out of the pocket the shortest way
      const way: Point = above < radius - across || across === 0 ? [-along[0], -along[1], -along[2]] : [out[0] / across, out[1] / across, out[2] / across];
      let [best, value] = [0, -1];
      for (const step of steps) {
        const next = nodeAt(at[0] + step[0], at[1] + step[1], at[2] + step[2]);
        const move: Point = [step[0] * size[0], step[1] * size[1], step[2] * size[2]];
        const straight = dot(move, way) / Math.hypot(...move);
        if (next >= 0 && !open.has(next) && straight > best) [best, value] = [straight, filled[next] ?? 0];
      }
      if (value >= 0) now.push([n, value]);
    }
    for (const [n, value] of now) {
      open.delete(n);
      filled[n] = Math.max(filled[n] ?? 0, value);
    }
  }
  return filled;
}
