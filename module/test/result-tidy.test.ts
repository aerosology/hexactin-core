import { describe, expect, it } from 'vitest';
import type { Surface } from '../../interface/protocol';
import { volumeOf } from '../src/result-mesh';
import { tidy } from '../src/result-tidy';

type Corner = readonly [number, number];

/** Of length 1, on counterclockwise triangles, each with its own points. */
function prisms(...bases: (readonly [Corner, Corner, Corner])[]): Surface {
  const points = bases.flatMap((base) => [0, 1].flatMap((z) => base.flatMap(([x, y]) => [x, y, z])));
  const sides = [[0, 2, 1], [3, 4, 5], [0, 1, 4], [0, 4, 3], [1, 2, 5], [1, 5, 4], [2, 0, 3], [2, 3, 5]];
  return { points: Float64Array.from(points), triangles: Uint32Array.from(bases.flatMap((_, b) => sides.flat().map((p) => 6 * b + p))) };
}
const volume = (surface: Surface) => volumeOf(surface, Array(surface.triangles.length / 3).keys()).volume;
const all = (surface: Surface) => tidy(surface, [...Array(surface.triangles.length / 3).keys()]);

/** Places are 1e-6 wide. */
function trianglesPerEdge({ points, triangles }: Surface): number[] {
  const place = (p = NaN) => [0, 1, 2].map((d) => Math.round((points[3 * p + d] ?? NaN) * 1e6)).join(' ');
  const edges = Map.groupBy(triangles, (p, i) => [place(p), place(triangles[i % 3 === 2 ? i - 2 : i + 1])].sort().join(' - '));
  return [...new Set([...edges.values()].map((sides) => sides.length))].sort();
}

/** Counts what hangs together through edges. */
function piecesOf({ triangles }: Surface): number {
  const pieces: Set<string>[] = [];
  for (let t = 0; t < triangles.length; t += 3) {
    const [a = 0, b = 0, c = 0] = triangles.slice(t, t + 3);
    const edges = new Set([[a, b], [b, c], [c, a]].map(([p = 0, q = 0]) => [Math.min(p, q), Math.max(p, q)].join(' ')));
    for (let i = pieces.length - 1; i >= 0; i--) {
      if ([...edges].some((edge) => pieces[i]?.has(edge))) pieces.splice(i, 1)[0]?.forEach((edge) => edges.add(edge));
    }
    pieces.push(edges);
  }
  return pieces.length;
}

describe('a tidy surface', () => {
  it.each([
    ['two opposite each other', prisms([[0, 0], [1, 0], [0, 1]], [[0, 0], [-1, 0], [0, -1]])],
    ['three around the edge', prisms([[0, 0], [1, 0], [1, 0.5]], [[0, 0], [0, 1], [-1, 1]], [[0, 0], [-1, -1], [0, -1]])],
    ['two needles side by side', prisms([[0, 0], [1, 0], [1, 1e-3]], [[0, 0], [1, 2e-3], [1, 3e-3]])],
  ])('is apart where bodies touch along an edge: %s', (_, touching) => {
    expect(trianglesPerEdge(touching)).toContain(2 * touching.points.length / 18);
    const apart = all(touching);
    expect(trianglesPerEdge(apart)).toEqual([2]);
    expect(piecesOf(apart)).toBe(touching.points.length / 18);
    // Every body loses a little there and reaches into no other.
    expect(volume(apart)).toBeLessThan(volume(touching));
    expect(volume(apart) / volume(touching)).toBeGreaterThan(0.999);
  });

  it('has no two triangles that lie on each other', () => {
    const solid = prisms([[0, 0], [1, 0], [0, 1]]);
    const fold = { ...solid, triangles: Uint32Array.from([...solid.triangles, 0, 1, 5, 5, 1, 0]) };
    expect(all(fold)).toEqual(all(solid));
  });

  it('has no triangle without a height', () => {
    // A point on an edge between two sides gives the side there a triangle on one line.
    const { points, triangles } = prisms([[0, 0], [1, 0], [0, 1]]);
    const needle = { points: Float64Array.from([...points, 0.5, 0, 0]), triangles: Uint32Array.from([...triangles.slice(3), 0, 2, 6, 6, 2, 1, 0, 6, 1]) };
    const clean = all(needle);
    expect(trianglesPerEdge(clean)).toEqual([2]);
    expect(volume(clean)).toBeCloseTo(0.5, 9);
    for (let t = 0; t < clean.triangles.length / 3; t++) {
      const [a, b, c] = [0, 1, 2].map((i) => [...clean.points.slice(3 * (clean.triangles[3 * t + i] ?? NaN)).slice(0, 3)]) as [number[], number[], number[]];
      const [u, v] = [b, c].map((p) => p.map((x, d) => x - (a[d] ?? NaN))) as [[number, number, number], [number, number, number]];
      expect(Math.hypot(u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0])).toBeGreaterThan(0.1);
    }
  });

  it('is empty when nothing is enclosed', () => {
    const flat = { points: Float64Array.from([0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 1e-9, 1e-9]), triangles: Uint32Array.from([0, 2, 1, 0, 1, 3, 1, 2, 3, 2, 0, 3]) };
    expect(all(flat).triangles).toHaveLength(0);
  });
});
