/** What can go wrong with devices that a part carries. */
import { expect, test } from '@playwright/test';
import type { Tools } from './page';

declare const topo: Tools;

test.beforeEach(async ({ page }) => {
  await page.goto('/test/browser/index.html');
  await expect(page).toHaveTitle('ready');
});

test('gravity does not change where a device is held', async ({ page }) => {
  const seen = await page.evaluate(async () => {
    const engine = topo.client();
    const { surface, faces: { ofTriangle } } = (await engine.run({ kind: 'open-file', name: 'rod.stl', bytes: topo.box([80, 10, 10]), angle: 30 })).result;
    const { grid } = (await engine.run({ kind: 'plan-grid', cellSize: 2.5, symmetry: [] })).result;
    const end = (x: number) => Uint32Array.from([...ofTriangle.keys()].filter((t) => [0, 1, 2].every((c) => Math.abs((surface.points[3 * (surface.triangles[3 * t + c] ?? NaN)] ?? NaN) - x) < 1e-3)));
    const count = (more: number) => grid.cells.reduce((all, n) => all * (n + more), 1);
    const frequencies = async (pull: readonly [number, number, number] | null) => {
      const part = {
        surface, grid, material: { young: 210e3, poisson: 0 }, loads: pull ? [[]] : [],
        conditions: [{ type: 'fixed' as const, triangles: end(0), components: [true, true, true] as const }, ...(pull ? [{ type: 'body-force' as const, force: pull }] : [])],
      };
      const components = [{ mass: 5e-3, at: [110, 5, 5] as const, triangles: end(80) }];
      const analyzed = { ...part, parameters: { penalty: 3, epsilon: 1e-6, filterRadius: 3 } };
      const search = await topo.designFrequencies(engine, { ...analyzed, components, density: 7.85e-9 });
      await engine.run({ ...analyzed, conditions: [...part.conditions, { type: 'force', triangles: end(80), force: [1, 0, 0], per: 'total' }], loads: [[part.conditions.length]], kind: 'analyze-part' });
      const { density } = (await engine.run({ kind: 'evaluate', design: new Float64Array(count(0)).fill(1), beta: 1 })).result;
      const { frequency } = await search.of(density, new AbortController().signal);
      search.dispose();
      const [finished] = (await engine.run({ kind: 'find-frequencies', ...part, masses: components, massDensity: 7.85e-9, load: 0, level: 0.5, density: new Float32Array(count(1)).fill(1) })).result.vibrations;
      return [frequency, finished?.frequency ?? NaN];
    };
    // Ten times the weight of steel.
    return [await frequencies(null), await frequencies([7.7e-4, 0, 0]), await frequencies([-7.7e-4, 0, 0])];
  });
  const [free, ...pulled] = seen;
  for (const one of pulled) one.forEach((frequency, i) => { expect(Math.abs(frequency / (free?.[i] ?? NaN) - 1)).toBeLessThan(0.002); });
});

test('a run ends well, and goes on, where the part does not hold one of two devices any more', async ({ page }) => {
  test.setTimeout(60_000);
  const seen = await page.evaluate(async () => {
    const engine = topo.client();
    const { surface, faces: { ofTriangle } } = (await engine.run({ kind: 'open-file', name: 'block.stl', bytes: topo.box([80, 40, 40]), angle: 30 })).result;
    const { grid } = (await engine.run({ kind: 'plan-grid', cellSize: 4, symmetry: [] })).result;
    const at = (axis: number, x: number) => Uint32Array.from([...ofTriangle.keys()].filter((t) => [0, 1, 2].every((c) => Math.abs((surface.points[3 * (surface.triangles[3 * t + c] ?? NaN) + axis] ?? NaN) - x) < 1e-3)));
    const ends: (number | null | undefined)[] = [];
    const { result } = await engine.run({
      kind: 'optimize-part', surface, grid, symmetry: [], material: { young: 70e3, poisson: 0.3 }, conditions: [{ type: 'fixed', triangles: at(0, 0), components: [true, true, true] }], cases: [], worst: false,
      vibration: {
        massDensity: 2.7e-9,
        masses: [
          { mass: 2e-3, at: [90, 20, 20], triangles: at(0, 80), within: { center: [80, 20, 20], radius: 10 } },
          { mass: 5e-6, at: [60, 20, 45], triangles: at(2, 40), within: { center: [60, 20, 40], radius: 6 } },
        ],
      },
      parameters: { volumeFraction: 0.15, penalty: 3, epsilon: 1e-6, filterRadius: 6, moveLimit: 0.05, betaInterval: 8, betaMax: 64, maxIterations: 20, tolerance: 1e-9 },
    });
    ends.push(result.frequency);
    ends.push((await engine.run({ kind: 'resume', maxIterations: 80 })).result.frequency);
    return ends;
  });
  expect(seen[0]).toBeNull();
  expect(seen[1]).toBeGreaterThan(0);
});

test('a symmetric design does not hide the slowest vibration', async ({ page }) => {
  test.setTimeout(60_000);
  const seen = await page.evaluate(async () => {
    const engine = topo.client();
    const { surface, faces: { ofTriangle } } = (await engine.run({ kind: 'open-file', name: 'plate.stl', bytes: topo.box([80, 80, 15]), angle: 30 })).result;
    const { grid } = (await engine.run({ kind: 'plan-grid', cellSize: 5, symmetry: ['x', 'y'] })).result;
    const on = (z: number) => Uint32Array.from([...ofTriangle.keys()].filter((t) => [0, 1, 2].every((c) => Math.abs((surface.points[3 * (surface.triangles[3 * t + c] ?? NaN) + 2] ?? NaN) - z) < 1e-3)));
    const conditions = [{ type: 'fixed' as const, triangles: on(0), within: { center: [40, 40, 0] as const, radius: 14 }, components: [true, true, true] as const }];
    const masses = [[10, 10], [70, 10], [10, 70], [70, 70]].map(([x = 0, y = 0]) => ({ mass: 2e-4, at: [x, y, 25] as const, triangles: on(15), within: { center: [x, y, 15] as const, radius: 9 } }));
    const part = { surface, grid, material: { young: 70e3, poisson: 0.3 }, conditions };
    const { result } = await engine.run({
      ...part, kind: 'optimize-part', symmetry: ['x', 'y'], cases: [], worst: false, vibration: { massDensity: 2.7e-9, masses },
      parameters: { volumeFraction: 0.3, penalty: 3, epsilon: 1e-6, filterRadius: 7.5, moveLimit: 0.05, betaInterval: 7, betaMax: 64, maxIterations: 30, tolerance: 1e-9 },
    });
    const [finished] = (await engine.run({ kind: 'find-frequencies', ...part, masses, massDensity: 2.7e-9, load: 0, density: result.density, level: topo.shownFrom(result.density) })).result.vibrations;
    return { told: result.frequency ?? NaN, found: finished?.frequency ?? NaN };
  });
  expect(Math.abs(seen.told / seen.found - 1)).toBeLessThan(0.005);
});
