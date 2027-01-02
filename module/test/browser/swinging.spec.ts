/** Parts of the highest natural frequency. */
import { expect, test } from '@playwright/test';
import type { Tools } from './page';

declare const topo: Tools;

test.beforeEach(async ({ page }) => {
  test.skip(test.info().project.name !== 'chromium', 'takes minutes, and its numbers are the same everywhere');
  await page.goto('/test/browser/index.html');
  await expect(page).toHaveTitle('ready');
});

/**
 * The beam of 8 x 1 m of J. Du, N. Olhoff (2007), section 5.1, held at both ends, with half of its material: ω₁ = 146.1 rad/s for a density of 0.5 everywhere
 * and 456.4 rad/s in their optimum, without a filter. Their plate has plane stress; with these values the same stiffness comes from plane strain. The finished part
 * can be faster than its design, whose edges are partly dense; by how much depends on which of several shapes the run ends at.
 */
for (const symmetry of [['x'], ['x', 'y']] as const) test(`a beam swings nearly as fast as the published one, symmetric across ${symmetry.join(' and ')}`, async ({ page }) => {
  test.setTimeout(180_000);
  const seen = await page.evaluate(async (symmetry) => {
    const engine = topo.client();
    const { surface, faces: { ofTriangle } } = (await engine.run({ kind: 'open-file', name: 'beam.stl', bytes: topo.box([8, 1, 0.1]), angle: 30 })).result;
    const { grid } = (await engine.run({ kind: 'plan-grid', cellSize: 0.05, symmetry: ['x', 'y'], layer: true })).result;
    const at = (axis: number, x: number) => Uint32Array.from([...ofTriangle.keys()].filter((t) => [0, 1, 2].every((c) => Math.abs((surface.points[3 * (surface.triangles[3 * t + c] ?? NaN) + axis] ?? NaN) - x) < 1e-6)));
    const poisson = 0.3;
    const all: number[] = [];
    const add = ({ iterations }: { iterations: readonly object[] }) => void all.push(...iterations.map((i) => ('frequency' in i ? Number(i.frequency) : NaN)));
    const part = {
      surface, grid, material: { young: (1e7 * (1 + 2 * poisson)) / (1 + poisson) ** 2, poisson: poisson / (1 + poisson) },
      conditions: [
        { type: 'fixed', triangles: Uint32Array.of(...at(0, 0), ...at(0, 8)), components: [true, true, true] },
        { type: 'fixed', triangles: Uint32Array.of(...at(2, 0), ...at(2, Math.fround(0.1))), components: [false, false, true] },
        { type: 'force', triangles: at(1, 1), force: [0, -1, 0], per: 'total' },
      ],
    } as const;
    const { result } = await engine.run({
      ...part, kind: 'optimize-part', symmetry,
      cases: [{ weight: 1, forces: [2] }], worst: false, vibration: { masses: [], massDensity: 1 },
      parameters: { volumeFraction: 0.5, penalty: 3, epsilon: 1e-6, filterRadius: 0.1, moveLimit: 0.05, betaInterval: 30, betaMax: 64, maxIterations: 200, tolerance: 1e-4 },
    }, { onProgress: add });
    add(result);
    // With y as well it ends at another shape, 502 rad/s, of which this gives up after the first of six vibrations.
    const again = symmetry.length > 1 ? undefined : (await engine.run({ ...part, kind: 'find-frequencies', loads: [[2]], load: 0, masses: [], massDensity: 1, density: result.density, level: topo.shownFrom(result.density) })).result.vibrations;
    return {
      first: 2 * Math.PI * (all[0] ?? NaN), design: 2 * Math.PI * (all.at(-1) ?? NaN), finished: 2 * Math.PI * (result.frequency ?? NaN), again: again && 2 * Math.PI * (again[0]?.frequency ?? NaN),
      volume: result.iterations.at(-1)?.volume,
    };
  }, symmetry);
  expect(seen.first).toBeGreaterThan(144);
  expect(seen.first).toBeLessThan(149);
  expect(seen.design).toBeGreaterThan(0.9 * 456.4);
  expect(seen.design).toBeLessThan(456.4);
  expect(seen.finished).toBeGreaterThan(seen.design);
  if (symmetry.length === 1) expect(Math.abs(seen.finished / (seen.again ?? NaN) - 1)).toBeLessThan(5e-3);
  expect(seen.volume).toBeCloseTo(0.5, 2);
});

/** An arm that carries a device beside its end: once more in meters, as a symmetric half of which all is computed, finer, and interrupted. */
test('an arm with a device swings faster than an even one, whatever its units', async ({ page }) => {
  test.setTimeout(180_000);
  const seen = await page.evaluate(async () => {
    const engine = topo.client();
    const run = async (unit: number, cellSize: number, symmetry: readonly ('x' | 'y' | 'z')[], pause = false) => {
      const size = [80, 20, 20].map((x) => x / unit) as [number, number, number];
      const { surface, faces: { ofTriangle } } = (await engine.run({ kind: 'open-file', name: 'arm.stl', bytes: topo.box(size), angle: 30 })).result;
      const { grid } = (await engine.run({ kind: 'plan-grid', cellSize: cellSize / unit, symmetry: [...symmetry] })).result;
      const end = (x: number) => Uint32Array.from([...ofTriangle.keys()].filter((t) => [0, 1, 2].every((c) => Math.abs((surface.points[3 * (surface.triangles[3 * t + c] ?? NaN)] ?? NaN) - x) < 1e-4 * size[0])));
      const all: number[] = [];
      const add = ({ iterations }: { iterations: readonly object[] }) => void all.push(...iterations.map((i) => ('frequency' in i ? Number(i.frequency) : NaN)));
      const spec = {
        kind: 'optimize-part' as const, surface, grid, symmetry: [...symmetry], material: { young: 210e3 * unit ** 2, poisson: 0.3 },
        conditions: [{ type: 'fixed' as const, triangles: end(0), components: [true, true, true] as [boolean, boolean, boolean] }],
        cases: [], worst: false, vibration: { masses: [{ triangles: end(size[0]), at: [100, 10, 20].map((x) => x / unit) as [number, number, number], mass: 2e-3 * unit }], massDensity: 7.85e-9 * unit ** 4 },
        parameters: { volumeFraction: 0.4, penalty: 3, epsilon: 1e-6, filterRadius: 5 / unit, moveLimit: 0.05, betaInterval: 15, betaMax: 32, maxIterations: pause ? 20 : 60, tolerance: 1e-4 },
      };
      let { result } = await engine.run(spec, { onProgress: add });
      add(result);
      if (pause) {
        ({ result } = await engine.run({ kind: 'resume', maxIterations: 60 }, { onProgress: add }));
        add(result);
      }
      return { first: all[0] ?? NaN, last: all.at(-1) ?? NaN, count: all.length, finished: result.frequency ?? NaN, cells: result.density.length };
    };
    return { plain: await run(1, 2.5, []), paused: await run(1, 2.5, [], true), meters: await run(1000, 2.5, []), half: await run(1, 2.5, ['y']), fine: await run(1, 5 / 3, ['y']) };
  });
  const { plain, paused, meters, half, fine } = seen;
  expect(plain.last).toBeGreaterThan(1.5 * plain.first);
  for (const other of [paused, meters, half]) {
    expect(other.count).toBe(plain.count);
    expect(Math.abs(other.last / plain.last - 1)).toBeLessThan(0.01);
    expect(Math.abs(other.finished / plain.finished - 1)).toBeLessThan(0.02);
  }
  expect(Math.abs(fine.finished / plain.finished - 1)).toBeLessThan(0.06);
});
