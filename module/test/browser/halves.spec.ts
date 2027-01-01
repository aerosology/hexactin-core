/** Natural frequencies and buckling from halves of a part, against the same from the whole. */
import { expect, test } from '@playwright/test';
import type { FaceCondition } from '../../../interface/protocol';
import type { Tools } from './page';

declare const topo: Tools;

test.beforeEach(async ({ page }) => {
  await page.goto('/test/browser/index.html');
  await expect(page).toHaveTitle('ready');
});

interface Case {
  /** Along x, y and z at the far end of a bar along x that is held at x = 0. */
  readonly force: readonly [number, number, number];
  readonly cell: number;
  /** The round bar lies this far beside the middle of the box, in mm along y. */
  readonly beside?: number;
  /** Held by springs with this stiffness along each axis, in N/mm, and not firmly. */
  readonly spring?: number;
}

/** Both from halves and from the whole: a round bar with a head, of a box of 40 x 16 x 12 mm. `half`: the first that the core got. */
const both = (page: import('@playwright/test').Page, cases: readonly Case[], find: 'frequencies' | 'buckling') => page.evaluate(async ({ cases, find }) => {
  const [halved, whole] = [topo.client(), topo.whole(topo.client())];
  const halves = topo.halvesIn(halved);
  const seen = [];
  for (const { force, cell, beside = 0, spring } of cases) {
    const box = [40, 16, 12] as const;
    halves.length = 0;
    const results = [];
    for (const engine of [halved, whole]) {
      const { surface } = (await engine.run({ kind: 'open-file', name: 'box.stl', bytes: topo.box(box), angle: 30 })).result;
      const { grid } = (await engine.run({ kind: 'plan-grid', cellSize: cell, symmetry: ['y', 'z'] })).result;
      const face = (x: number) => Uint32Array.from([...Array(surface.triangles.length / 3).keys()].filter((t) => [0, 1, 2].every((c) => surface.points[3 * (surface.triangles[3 * t + c] ?? NaN)] === x)));
      const conditions: FaceCondition[] = [spring ? { type: 'spring', triangles: face(0), stiffness: [spring, spring, spring], per: 'total' } : { type: 'fixed', triangles: face(0), components: [true, true, true] }, { type: 'force', triangles: face(box[0]), force, per: 'total' }];
      const [nx, ny, nz] = grid.cells.map((n) => n + 1) as [number, number, number];
      const density = Float32Array.from({ length: nx * ny * nz }, (_, n) => {
        const at = [n % nx, Math.floor(n / nx) % ny, Math.floor(n / (nx * ny))].map((i, d) => (grid.origin[d] ?? NaN) + i * (grid.size[d] ?? NaN)) as [number, number, number];
        // Flatter than wide, so that no two bend alike
        const from = Math.hypot((at[1] - box[1] / 2 - beside) / 1.3, at[2] - box[2] / 2);
        return at[0] > box[0] - 6 ? 1 : Math.min(1, Math.max(0, 0.5 + (2.7 - from) / cell));
      });
      const spec = { surface, grid, material: { young: 210_000, poisson: 0.3 }, conditions, density, level: 0.5, load: 0 };
      results.push(find === 'frequencies'
        ? (await topo.frequencies(engine, { ...spec, kind: 'find-frequencies', massDensity: 7.85e-9, masses: [] })).map(({ frequency, moving, shape }) => ({ value: frequency, moving: [...moving], shape, strain: null, thickness: null }))
        : (await topo.buckling(engine, { ...spec, kind: 'find-buckling' })).bucklings.map(({ factor, shape, strain, thickness }) => ({ value: factor, moving: [], shape, strain, thickness })));
    }
    const [some = [], all = []] = results;
    /** The largest difference, in shares of the largest value; the sign of a shape that is as large on both sides is open. */
    const apart = (a: Float32Array, b: Float32Array) => {
      const [most, less, more] = a.reduce(([m, l, p], x, i) => [Math.max(m, Math.abs(x)), Math.max(l, Math.abs(x - (b[i] ?? NaN))), Math.max(p, Math.abs(x + (b[i] ?? NaN)))] as [number, number, number], [0, 0, 0] as [number, number, number]);
      return Math.min(less, more) / most;
    };
    seen.push({
      half: halves[0], counts: [some.length, all.length],
      values: some.map(({ value }, i) => value / (all[i]?.value ?? NaN) - 1),
      moving: Math.max(0, ...some.flatMap(({ moving }, i) => moving.map((x, c) => Math.abs(x - (all[i]?.moving[c] ?? NaN))))),
      shapes: some.map(({ shape }, i) => apart(shape, all[i]?.shape ?? new Float32Array(0))),
      strains: some.map(({ strain }, i) => (strain ? apart(strain, all[i]?.strain ?? new Float32Array(0)) : 0)),
      thickness: some.map(({ thickness }, i) => [thickness, all[i]?.thickness ?? null] as const),
    });
  }
  return seen;
}, { cases, find });

test('halves and quarters have the frequencies of the whole, whichever way the load goes', async ({ page }) => {
  test.setTimeout(120_000);
  const [along, across, beside] = await both(page, [{ force: [-100, 0, 0], cell: 1 }, { force: [0, 0, 100], cell: 2 }, { force: [-100, 0, 0], cell: 2, beside: 1 }], 'frequencies');
  expect(along?.half).toEqual([null, 'kept', 'kept']);
  expect(across?.half).toEqual([null, 'kept', 'kept']);
  expect(beside?.half).toEqual([null, null, 'kept']);
  for (const each of [along, across, beside]) {
    expect(each?.counts).toEqual([6, 6]);
    expect(Math.max(...(each?.values ?? [NaN]).map(Math.abs))).toBeLessThan(1e-3);
    expect(each?.moving).toBeLessThan(5e-3);
    expect(Math.max(...(each?.shapes ?? [NaN]))).toBeLessThan(0.05);
  }
});

test('on soft springs, on which the part moves far more than it bends, the search comes to an end', async ({ page }) => {
  for (const each of await both(page, [{ force: [-100, 0, 0], cell: 1, spring: 30_000 }, { force: [-100, 0, 0], cell: 0.8, spring: 30_000 }], 'frequencies')) {
    expect(each.half).toEqual([null, 'kept', 'kept']);
    expect(each.counts).toEqual([6, 6]);
    expect(Math.max(...each.values.map(Math.abs))).toBeLessThan(3e-3);
  }
});

test('halves and quarters buckle as the whole does, where the load is the same on both sides', async ({ page }) => {
  test.setTimeout(120_000);
  const [along, across, beside] = await both(page, [{ force: [-1000, 0, 0], cell: 1 }, { force: [-1000, 0, 100], cell: 2 }, { force: [-1000, 0, 0], cell: 2, beside: 1 }], 'buckling');
  expect(along?.half).toEqual([null, 'kept', 'kept']);
  expect(across?.half).toEqual([null, 'kept', null]);
  expect(beside?.half).toEqual([null, null, 'kept']);
  for (const each of [along, across, beside]) {
    expect(each?.counts).toEqual([3, 3]);
    expect(Math.max(...(each?.values ?? [NaN]).map(Math.abs))).toBeLessThan(5e-3);
    expect(Math.max(...(each?.shapes ?? [NaN]))).toBeLessThan(0.05);
    expect(Math.max(...(each?.strains ?? [NaN]))).toBeLessThan(0.05);
    for (const [some, all] of each?.thickness ?? []) expect((some ?? NaN) / (all ?? NaN)).toBeCloseTo(1, 1);
  }
});
