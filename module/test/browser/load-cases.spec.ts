/** Load cases. */
import { expect, test } from '@playwright/test';
import type { JobSpec } from '../../../interface/protocol';
import type { Tools } from './page';

declare const topo: Tools;

test.beforeEach(async ({ page }) => {
  test.skip(test.info().project.name !== 'chromium', 'takes minutes, and its numbers are the same everywhere');
  await page.goto('/test/browser/index.html');
  await expect(page).toHaveTitle('ready');
});

test('load cases: one is as good as its own optimizer, equal ones are one, units and mesh do not matter', async ({ page }) => {
  test.setTimeout(300_000);
  const seen = await page.evaluate(async () => {
    const engine = topo.client();
    type Vector = [number, number, number];
    /** The bracket held at both bolts, with `forces` at the hole on top; `unit` in mm, so that the numbers are those of another unit. */
    const setUp = async (cellSize: number, forces: Vector[], unit = 1, young = 2000) => {
      const { surface, faces: { ofTriangle } } = (await engine.run(await topo.bracket())).result;
      const { grid } = (await engine.run({ kind: 'plan-grid', cellSize, symmetry: [] })).result;
      const on = (face: number) => Uint32Array.from([...ofTriangle.keys()].filter((t) => ofTriangle[t] === face));
      const scaled = ([x, y, z]: readonly number[]): Vector => [(x ?? NaN) / unit, (y ?? NaN) / unit, (z ?? NaN) / unit];
      return {
        kind: 'optimize-part', surface: { ...surface, points: surface.points.map((x) => x / unit) },
        grid: { ...grid, size: scaled(grid.size), origin: scaled(grid.origin) }, material: { young, poisson: 0.3 },
        conditions: [
          { type: 'fixed', triangles: Uint32Array.of(...on(8), ...on(9)), components: [true, true, true] },
          ...forces.map((force) => ({ type: 'force', triangles: on(0), force, per: 'total' }) as const),
        ],
        parameters: { volumeFraction: 0.3, penalty: 3, epsilon: 1e-6, filterRadius: 6 / unit, moveLimit: 0.05, betaInterval: 10, betaMax: 8, maxIterations: 30, tolerance: 1e-5 },
      } as const;
    };
    const run = async (spec: JobSpec<'optimize-part'>) => {
      const { result } = await engine.run(spec);
      const { density, iterations, deformations } = result;
      return { density, compliance: iterations.at(-1)?.compliance ?? NaN, volume: iterations.at(-1)?.volume ?? NaN, peaks: (deformations ?? []).map((d) => (typeof d === 'object' ? Math.max(...d.stress) : d)) };
    };
    const farthest = (a: Float32Array, b: Float32Array) => a.reduce((far, x, i) => Math.max(far, Math.abs(x - (b[i] ?? NaN))), 0);
    const pull: Vector = [100, 0, 20];
    const side: Vector = [0, 60, 0];

    const alone = await setUp(3, [pull]);
    const core = (await engine.run(alone)).result;
    const one = await run({ ...alone, cases: [{ weight: 5, forces: [1] }], worst: false });
    const twice = await run({ ...(await setUp(3, [pull, pull])), cases: [{ weight: 1, forces: [1] }, { weight: 3, forces: [2] }], worst: false });
    const cases = [{ weight: 1, forces: [1] }, { weight: 2, forces: [2] }];
    const both = await run({ ...(await setUp(3, [pull, side])), cases, worst: false });
    // In cm and N/cm²: lengths a tenth, the modulus a hundredfold, a compliance of N cm.
    const units = await run({ ...(await setUp(3, [pull, side], 10, 200_000)), cases, worst: false });
    const fine = await run({ ...(await setUp(2, [pull, side])), cases, worst: false });
    /** Compliance of the part for one pull in one case, seen as a case with hardly any weight. */
    const { result: forPull } = await engine.run({ ...(await setUp(3, [pull, side])), cases: [{ weight: 1, forces: [1] }, { weight: 1e-9, forces: [2] }], worst: false });
    return {
      core: core.iterations.at(-1)?.compliance ?? NaN, one: one.compliance, volume: one.volume,
      twice: [twice.compliance / one.compliance, farthest(twice.density, one.density)],
      units: [units.compliance / both.compliance, farthest(units.density, both.density)],
      fine: fine.compliance / both.compliance,
      differs: farthest(both.density, forPull.density), peaks: both.peaks,
    };
  });
  expect(seen.one / seen.core).toBeCloseTo(1, 2);
  expect(seen.volume).toBeCloseTo(0.3, 1);
  expect(seen.twice[0]).toBeCloseTo(1, 6);
  expect(seen.twice[1]).toBeLessThan(1e-4);
  expect(seen.units[0]).toBeCloseTo(0.1, 5);
  expect(seen.units[1]).toBeLessThan(1e-3);
  expect(Math.abs(seen.fine - 1)).toBeLessThan(0.1);
  expect(seen.differs).toBeGreaterThan(0.5);
  expect(seen.peaks).toHaveLength(2);
});

test('load cases with weight: one is as good as its own optimizer, material is left over, units and mesh do not matter', async ({ page }) => {
  test.setTimeout(300_000);
  const seen = await page.evaluate(async () => {
    const engine = topo.client();
    type Vector = [number, number, number];
    /** The bracket as above, with `weight` in N/mm³ downwards. */
    const setUp = async (weight: number, forces: Vector[], { cellSize = 3, unit = 1, young = 2000, volumeFraction = 0.3 } = {}) => {
      const { surface, faces: { ofTriangle } } = (await engine.run(await topo.bracket())).result;
      const { grid } = (await engine.run({ kind: 'plan-grid', cellSize, symmetry: [] })).result;
      const on = (face: number) => Uint32Array.from([...ofTriangle.keys()].filter((t) => ofTriangle[t] === face));
      const scaled = ([x, y, z]: readonly number[]): Vector => [(x ?? NaN) / unit, (y ?? NaN) / unit, (z ?? NaN) / unit];
      return {
        kind: 'optimize-part', surface: { ...surface, points: surface.points.map((x) => x / unit) },
        grid: { ...grid, size: scaled(grid.size), origin: scaled(grid.origin) }, material: { young, poisson: 0.3 },
        conditions: [
          { type: 'fixed', triangles: Uint32Array.of(...on(8), ...on(9)), components: [true, true, true] },
          ...forces.map((force) => ({ type: 'force', triangles: on(0), force, per: 'total' }) as const),
          { type: 'body-force', force: [0, 0, -weight * unit ** 3] },
        ],
        parameters: { volumeFraction, penalty: 3, epsilon: 1e-6, filterRadius: 6 / unit, moveLimit: 0.05, betaInterval: 10, betaMax: 8, maxIterations: 40, tolerance: 1e-5 },
      } as const;
    };
    const run = async (spec: JobSpec<'optimize-part'>) => {
      const { result: { density, iterations } } = await engine.run(spec);
      return { density, compliance: iterations.at(-1)?.compliance ?? NaN, volume: iterations.at(-1)?.volume ?? NaN };
    };
    const farthest = (a: Float32Array, b: Float32Array) => a.reduce((far, x, i) => Math.max(far, Math.abs(x - (b[i] ?? NaN))), 0);
    const pull: Vector = [100, 0, 20];
    const side: Vector = [0, 60, 0];
    const pairs = [];
    for (const [weight, volumeFraction] of [[1e-4, 0.3], [2e-3, 0.3], [2e-2, 0.9]] as const) {
      const spec = await setUp(weight, [pull], { volumeFraction });
      const { result } = await engine.run(spec);
      const core = result.iterations.at(-1);
      const one = await run({ ...spec, cases: [{ weight: 5, forces: [1] }], worst: false });
      pairs.push({ ratio: one.compliance / (core?.compliance ?? NaN), volume: one.volume });
    }
    const cases = [{ weight: 1, forces: [1] }, { weight: 2, forces: [2] }];
    const both = await run({ ...(await setUp(2e-3, [pull, side])), cases, worst: false });
    // In cm and N/cm²
    const units = await run({ ...(await setUp(2e-3, [pull, side], { unit: 10, young: 200_000 })), cases, worst: false });
    const fine = await run({ ...(await setUp(2e-3, [pull, side], { cellSize: 2 })), cases, worst: false });
    const light = await run({ ...(await setUp(0, [pull, side])), cases, worst: false });
    return {
      pairs, units: [units.compliance / both.compliance, farthest(units.density, both.density)], fine: fine.compliance / both.compliance,
      differs: farthest(light.density, both.density),
    };
  });
  const [light, heavy, roomy] = seen.pairs;
  expect(light?.ratio).toBeCloseTo(1, 2);
  expect(heavy?.ratio).toBeCloseTo(1, 1);
  expect(heavy?.volume).toBeCloseTo(0.3, 2);
  // With room for more the material still ends where more would harm; the core's own optimizer is on its way there.
  expect(roomy?.volume).toBeLessThan(0.6);
  expect(roomy?.ratio).toBeLessThan(1.05);
  expect(seen.units[0]).toBeCloseTo(0.1, 5);
  expect(seen.units[1]).toBeLessThan(1e-3);
  expect(Math.abs(seen.fine - 1)).toBeLessThan(0.1);
  expect(seen.differs).toBeGreaterThan(0.5);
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
      const { result: { state, density, iterations } } = await engine.run({
        kind: 'optimize-part', surface: { ...surface, points: surface.points.map((x) => x / unit) },
        grid: { ...grid, size: scaled(grid.size), origin: scaled(grid.origin) }, material: { young, poisson: 0.3 },
        conditions: [
          { type: 'fixed', triangles: Uint32Array.of(...on(8), ...on(9)), components: [true, true, true] },
          ...[pull, side, pull.map((x) => x / 10) as Vector].map((force) => ({ type: 'force', triangles: on(0), force, per: 'total' }) as const),
          ...(weight ? [{ type: 'body-force', force: [0, 0, -weight * unit ** 3] } as const] : []),
        ],
        cases: [1, 2, 3].map((n) => ({ weight: 1, forces: [n] })), worst,
        parameters: { volumeFraction: 0.15, penalty: 3, epsilon: 1e-6, filterRadius: 6 / unit, moveLimit: 0.05, betaInterval: 10, betaMax: 8, maxIterations: 40, tolerance: 1e-5 },
      });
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
