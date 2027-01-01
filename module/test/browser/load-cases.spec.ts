/** Load cases. */
import { expect, test } from '@playwright/test';
import type { Tools } from './page';

declare const topo: Tools;

test.beforeEach(async ({ page }) => {
  test.skip(test.info().project.name !== 'chromium', 'takes minutes, and its numbers are the same everywhere');
  await page.goto('/test/browser/index.html');
  await expect(page).toHaveTitle('ready');
});

test('the mean of load cases: one is no case, equal ones are one, and each has its deformation', async ({ page }) => {
  test.setTimeout(120_000);
  const seen = await page.evaluate(async () => {
    const engine = topo.client();
    const { surface, faces: { ofTriangle } } = (await engine.run(await topo.bracket())).result;
    const { grid } = (await engine.run({ kind: 'plan-grid', cellSize: 3, symmetry: [], continuation: true })).result;
    const on = (face: number) => Uint32Array.from([...ofTriangle.keys()].filter((t) => ofTriangle[t] === face));
    const pull = [100, 0, 20] as const;
    const side = [0, 60, 0] as const;
    const run = async (forces: readonly (typeof pull | typeof side)[], weights?: readonly number[], coarseIterations?: number) => {
      const { result: { density, iterations, deformation, deformations } } = await engine.run({
        kind: 'optimize-part', surface, grid, material: { young: 2000, poisson: 0.3 },
        conditions: [
          { type: 'fixed', triangles: Uint32Array.of(...on(8), ...on(9)), components: [true, true, true] },
          ...forces.map((force) => ({ type: 'force', triangles: on(0), force, per: 'total' }) as const),
        ],
        ...(weights && { cases: weights.map((weight, n) => ({ weight, forces: [n + 1] })) }), ...(coarseIterations && { continuation: { coarseIterations } }),
        parameters: { volumeFraction: 0.3, penalty: 3, epsilon: 1e-6, filterRadius: 6, moveLimit: 0.05, betaInterval: 10, betaMax: 8, maxIterations: 30, tolerance: 1e-5 },
      });
      const peak = (d: typeof deformation) => (typeof d === 'object' ? Math.max(...d.stress) : d);
      return { density, compliance: iterations.at(-1)?.compliance ?? NaN, peak: peak(deformation), peaks: deformations?.map(peak) };
    };
    const farthest = (a: Float32Array, b: Float32Array) => a.reduce((far, x, i) => Math.max(far, Math.abs(x - (b[i] ?? NaN))), 0);
    const [core, one, twice, both, coarse] = [await run([pull]), await run([pull], [5]), await run([pull, pull], [1, 3]), await run([pull, side], [1, 2]), await run([pull, side], [1, 2], 15)];
    return {
      none: core.peaks, one: farthest(one.density, core.density), twice: farthest(twice.density, core.density), differs: farthest(both.density, core.density),
      coarse: coarse.compliance / both.compliance, peaks: [one.peaks, [one.peak]], each: both.peaks, first: both.peak,
    };
  });
  expect(seen.none).toBeUndefined();
  expect(seen.one).toBe(0);
  expect(seen.twice).toBeLessThan(1e-4);
  expect(seen.differs).toBeGreaterThan(0.5);
  expect(seen.coarse).toBeCloseTo(1, 1);
  expect(seen.peaks[0]).toEqual(seen.peaks[1]);
  expect(seen.each).toEqual([seen.first, expect.any(Number)]);
  expect(seen.each?.[1]).not.toBe(seen.first);
});

test('the worst load case: it is better than with the mean, those that count end equal, units and mesh do not matter', async ({ page }) => {
  test.setTimeout(300_000);
  const seen = await page.evaluate(async () => {
    const engine = topo.client();
    type Vector = [number, number, number];
    const pull: Vector = [0, 0, 130];
    const side: Vector = [0, 65, 0];
    /** The bracket as above. The third case has a tenth of the first force, so it never counts. */
    const run = async (worst: boolean, { cellSize = 3, unit = 1, young = 2000, weight = 0 } = {}) => {
      const { surface, faces: { ofTriangle } } = (await engine.run(await topo.bracket())).result;
      const { grid } = (await engine.run({ kind: 'plan-grid', cellSize, symmetry: [] })).result;
      const on = (face: number) => Uint32Array.from([...ofTriangle.keys()].filter((t) => ofTriangle[t] === face));
      const scaled = ([x, y, z]: readonly number[]): Vector => [(x ?? NaN) / unit, (y ?? NaN) / unit, (z ?? NaN) / unit];
      const part = {
        surface: { ...surface, points: surface.points.map((x) => x / unit) },
        grid: { ...grid, size: scaled(grid.size), origin: scaled(grid.origin) }, material: { young, poisson: 0.3 },
        conditions: [
          { type: 'fixed', triangles: Uint32Array.of(...on(8), ...on(9)), components: [true, true, true] },
          ...[pull, side, pull.map((x) => x / 10) as Vector].map((force) => ({ type: 'force', triangles: on(0), force, per: 'total' }) as const),
          ...(weight ? [{ type: 'body-force', force: [0, 0, -weight * unit ** 3] } as const] : []),
        ],
      } as const;
      const parameters = { volumeFraction: 0.15, penalty: 3, epsilon: 1e-6, filterRadius: 6 / unit, moveLimit: 0.05, betaInterval: 10, betaMax: 8, maxIterations: 40, tolerance: 1e-5 };
      const { result: { state, density, iterations } } = await engine.run({
        ...part, kind: 'optimize-part', parameters, cases: [1, 2, 3].map((n) => ({ weight: 1, forces: [n] })), worst,
      });
      await engine.run({ ...part, kind: 'analyze-part', parameters, loads: [[1], [2], [3]] });
      const { result: { loads } } = await engine.run({ kind: 'evaluate', design: state.design.slice(), beta: state.beta });
      return { density, volume: iterations.at(-1)?.volume ?? NaN, each: loads.map(({ compliance }) => compliance * unit) };
    };
    const farthest = (a: Float32Array, b: Float32Array) => a.reduce((far, x, i) => Math.max(far, Math.abs(x - (b[i] ?? NaN))), 0);
    const [mean, worst, units, fine, heavy] = [await run(false), await run(true), await run(true, { unit: 10, young: 200_000 }), await run(true, { cellSize: 2 }), await run(true, { weight: 2e-3 })];
    return { mean: mean.each, worst: worst.each, units: units.each, fine: fine.each, heavy: heavy.each, volumes: [worst.volume, heavy.volume], moved: farthest(units.density, worst.density) };
  });
  /** Of the two forces that count. */
  const both = ([one = NaN, two = NaN]: readonly number[]) => ({ highest: Math.max(one, two), apart: Math.abs(one / two - 1) });
  expect(both(seen.mean).apart).toBeGreaterThan(0.05);
  expect(both(seen.worst).highest).toBeLessThan(0.97 * both(seen.mean).highest);
  expect(both(seen.worst).apart).toBeLessThan(1e-3);
  expect(both(seen.fine).apart).toBeLessThan(1e-3);
  expect(both(seen.units).highest / both(seen.worst).highest).toBeCloseTo(1, 5);
  expect(seen.moved).toBeLessThan(5e-3);
  expect(Math.abs(both(seen.fine).highest / both(seen.worst).highest - 1)).toBeLessThan(0.1);
  expect(both(seen.heavy).highest).toBeLessThan(both(seen.mean).highest);
  for (const volume of seen.volumes) expect(volume).toBeCloseTo(0.15, 3);
});
