import { OcctKernel } from 'occt-wasm';
import { beforeAll, describe, expect, it, vi } from 'vitest';
import { brepOfSmooth, type Meeting, type Patch, type SmoothBodies, type Tube } from '../src/step-brep';
import type { Point } from '../src/result-mesh';

vi.setConfig({ testTimeout: 30_000 }); // OpenCascade takes over 5 s on a slow computer

let kernel: OcctKernel;
beforeAll(async () => {
  kernel = await OcctKernel.init();
});

const mix = (...parts: readonly (readonly [number, Point])[]): Point =>
  [0, 1, 2].map((d) => parts.reduce((sum, [share, p]) => sum + share * (p[d] ?? 0), 0)) as unknown as Point;

/** A Bézier patch between four edges, which run as its parameters do */
function between([low, right, high, left]: readonly [Point[], Point[], Point[], Point[]], sides: Patch['sides']): Patch {
  const last = low.length - 1;
  const at = (edge: Point[], k: number) => edge[k] ?? [NaN, NaN, NaN];
  const poles = low.flatMap((_, i) => low.flatMap((_, j) => {
    const [s, t] = [i / last, j / last];
    return mix(
      [1 - t, at(low, i)], [t, at(high, i)], [1 - s, at(left, j)], [s, at(right, j)],
      [-(1 - s) * (1 - t), at(low, 0)], [-s * (1 - t), at(low, last)], [-(1 - s) * t, at(high, 0)], [-s * t, at(high, last)],
    );
  }));
  return { count: [last + 1, last + 1], poles: Float64Array.from(poles), sides };
}

/** A box of six patches of degree 3, `firstEdge`: the number of its first edge */
function box(size: number, from: Point, firstEdge: number): { edges: Point[][]; patches: Patch[] } {
  const corner = (n: number): Point => [from[0] + size * (n & 1), from[1] + size * (n >> 1 & 1), from[2] + size * (n >> 2)];
  const edges: Point[][] = [];
  const numbers = new Map<string, number>();
  for (let a = 0; a < 8; a++) {
    for (const b of [a | 1, a | 2, a | 4].filter((b) => b !== a)) {
      numbers.set(`${String(a)} ${String(b)}`, firstEdge + edges.length);
      edges.push([0, 1, 2, 3].map((k) => mix([1 - k / 3, corner(a)], [k / 3, corner(b)])));
    }
  }
  // Corners at (0, 0), (1, 0), (1, 1) and (0, 1) of the two parameters
  const faces = [[0, 2, 3, 1], [4, 5, 7, 6], [0, 1, 5, 4], [2, 6, 7, 3], [0, 4, 6, 2], [1, 3, 7, 5]] as const;
  const patches = faces.map(([a, b, c, d]) => {
    const side = (p: number, q: number): number => numbers.get(`${String(p)} ${String(q)}`) ?? -(numbers.get(`${String(q)} ${String(p)}`) ?? NaN);
    const sides = [side(a, b), side(b, c), side(d, c), side(a, d)] as const;
    const poles = (side: number) => (side > 0 ? edges[side - firstEdge] ?? [] : (edges[-side - firstEdge] ?? []).toReversed());
    return between([poles(sides[0]), poles(sides[1]), poles(sides[2]), poles(sides[3])], sides);
  });
  return { edges, patches };
}

/** Curves of degree 5 between these angles on a circle around x cross y */
function circle(corners: readonly number[], center: Point, x: Point, y: Point, radius: number): Point[][] {
  const open = corners.map((from, k): Point[] => {
    const size = ((corners[(k + 1) % corners.length] ?? 0) - from + 4 * Math.PI) % (2 * Math.PI);
    const place = (angle: number, [a, b, c]: Point): Point => mix([1, center], [radius * (a * Math.cos(angle) - b * Math.sin(angle) - c * Math.cos(angle)), x], [radius * (a * Math.sin(angle) + b * Math.cos(angle) - c * Math.sin(angle)), y]);
    // Place, slope and curvature of the arc at both ends
    return [[from, 0], [from, 1], [from, 2], [from + size, -2], [from + size, -1], [from + size, 0]].map(([angle = 0, k = 0]) =>
      place(angle, [1, (k * size) / 5, Math.abs(k) === 2 ? (size * size) / 20 : 0]));
  });
  // They meet to the last digit.
  return open.map((poles, k) => [...poles.slice(0, -1), open[(k + 1) % corners.length]?.[0] ?? center]);
}

const flat = (edges: readonly Point[][]) => edges.map((poles) => Float64Array.from(poles.flat()));

describe('bodies of smooth faces', () => {
  it('become one body each, with their volume and as few faces as they have', () => {
    const [small, large] = [box(1, [0, 0, 0], 1), box(2, [5, 0, 0], 13)];
    const bodies: SmoothBodies = { degree: 3, edges: flat([...small.edges, ...large.edges]), patches: [...small.patches, ...large.patches], tubes: [] };
    const shape = kernel.fromBREP(brepOfSmooth(bodies));
    expect(kernel.isValid(shape)).toBe(true);
    expect(kernel.getSubShapes(shape, 'solid').map((solid) => Math.round(kernel.getVolume(solid) * 1e6) / 1e6)).toEqual([1, 8]);
    expect([kernel.subShapeCount(shape, 'face'), kernel.subShapeCount(shape, 'edge'), kernel.subShapeCount(shape, 'vertex')]).toEqual([12, 24, 16]);
  });

  it('have true cylinders between patches', () => {
    // Along (1, 2, 2) / 3, closed by a bent patch between four unequal arcs at one end and by a flat face at the other
    const [way, x, y]: Point[] = [[1 / 3, 2 / 3, 2 / 3], [2 / 3, 1 / 3, -2 / 3], [-2 / 3, 2 / 3, -1 / 3]];
    if (!way || !x || !y) throw new Error('no frame');
    const [radius, length, center]: [number, number, Point] = [1.5, 7, [3, -2, 5]];
    for (const [turned, end] of [[0, 0], [2.5, 0], [2.5, 1]] as const) {
      const corners = [0.2, 1.5, 3.4, 4.9].map((angle) => angle + turned);
      const edges = circle(corners, center, x, y, radius);
      const [a = [], b = [], c = [], d = []] = edges;
      // The normal of the patch looks away from the cylinder.
      const lid = end === 0
        ? between([d.toReversed(), c.toReversed(), b, a], [-4, -3, 2, 1])
        : between([a, b, c.toReversed(), d.toReversed()], [1, 2, -3, -4]);
      const other = mix([1, center], [end === 0 ? length : -length, way]);
      const tube: Tube = end === 0
        ? { ends: [center, other], radius, rings: [[1, 2, 3, 4], []] }
        : { ends: [other, center], radius, rings: [[], [-4, -3, -2, -1]] };
      const bodies: SmoothBodies = { degree: 5, edges: flat(edges), patches: [lid], tubes: [tube] };
      const shape = kernel.fromBREP(brepOfSmooth(bodies));
      expect(kernel.isValid(shape)).toBe(true);
      expect(kernel.getVolume(shape)).toBeCloseTo(Math.PI * radius ** 2 * length, 2);
      expect(kernel.subShapeCount(shape, 'face')).toBe(3);
      expect(kernel.exportStep(shape).match(/CYLINDRICAL_SURFACE/g)).toHaveLength(1);
    }
  });

  it('meet in a closed curve that is divided at other places on both sides', () => {
    const [x, y, way, center]: [Point, Point, Point, Point] = [[2 / 3, 1 / 3, -2 / 3], [-2 / 3, 2 / 3, -1 / 3], [1 / 3, 2 / 3, 2 / 3], [3, -2, 5]];
    const radius = 1.5;
    /** Closes the circle at the far end, and bulges. */
    function dome([a = [], b = [], c = [], d = []]: readonly Point[][], first: number): Patch {
      const patch = between([a, b, c.toReversed(), d.toReversed()], [first, first + 1, -first - 2, -first - 3]);
      const isInner = (k: number) => k % 6 > 0 && k % 6 < 5 && k > 5 && k < 30;
      return { ...patch, poles: patch.poles.map((value, n) => value + (isInner(Math.floor(n / 3)) ? way[n % 3] ?? 0 : 0)) };
    }
    const one = circle([0.2, 1.5, 3.4, 4.9], center, x, y, radius);
    // One corner is almost the same.
    const other = circle([0.200035, 1.1, 2, 2.9, 4.2, 5.5], center, x, y, radius);
    const length = 4;
    const tube: Tube = { ends: [mix([1, center], [-length, way]), center], radius, rings: [[], [-4, -3, -2, -1]] };
    const long = kernel.fromBREP(brepOfSmooth({ degree: 5, edges: flat(one), patches: [dome(one, 1)], tubes: [tube] }));
    const bulge = kernel.getVolume(long) - Math.PI * radius ** 2 * length;
    expect(bulge).toBeGreaterThan(1);

    // Two faces with an edge between them from the almost common corner
    const [a = [], b = [], c = [], d = [], e = [], f = []] = other;
    const chord = a.map((_, k) => mix([1 - k / 5, a[0] ?? center], [k / 5, d[0] ?? center]));
    const halves = [
      between([chord, c.toReversed(), b, a], [11, -7, 6, 5]),
      between([chord.toReversed(), f.toReversed(), e, d], [-11, -10, 9, 8]),
    ];
    const meetings: Meeting[] = [
      { center, way, rings: [[5, 6, 7, 8, 9, 10], [-4, -3, -2, -1]] },
      { center, way: mix([-1, way]), rings: [[-4, -3, -2, -1], [5, 6, 7, 8, 9, 10]] },
    ];
    for (const meeting of meetings) {
      const bodies: SmoothBodies = { degree: 5, edges: flat([...one, ...other, chord]), patches: [dome(one, 1), ...halves], tubes: [], meetings: [meeting] };
      const shape = kernel.fromBREP(brepOfSmooth(bodies));
      expect(kernel.isValid(shape)).toBe(true);
      expect(kernel.getVolume(shape)).toBeCloseTo(bulge, 2);
      expect([kernel.subShapeCount(shape, 'solid'), kernel.subShapeCount(shape, 'face'), kernel.subShapeCount(shape, 'edge'), kernel.subShapeCount(shape, 'vertex')]).toEqual([1, 3, 10, 9]);
    }
  });
});
