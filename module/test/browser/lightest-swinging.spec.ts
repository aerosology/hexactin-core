/** The lightest part with a natural frequency as high as asked for. */
import { expect, test } from '@playwright/test';
import type { JobSpec } from '../../../interface/protocol';
import type { Tools } from './page';

declare const topo: Tools;

/** An arm with a device beside its end, in `unit` mm; `aim`: Hz, or the share of material for the goal that looks for the highest frequency. */
interface Arm {
  readonly aim: { readonly leastFrequency: number } | { readonly volumeFraction: number };
  readonly unit?: number;
  readonly cellSize?: number;
  readonly maxIterations?: number;
  /** Of the device, in t. */
  readonly mass?: number;
  readonly keepsBest?: boolean;
  /** The run is left at this iteration, and another optimizer goes on from its design, as after a project was opened. */
  readonly leftAt?: number;
}

const run = async ({ aim, unit = 1, cellSize = 2.5, maxIterations = 90, mass = 2e-3, keepsBest = false, leftAt }: Arm) => {
  const engine = topo.client();
  const size = [80, 20, 20].map((x) => x / unit) as [number, number, number];
  const { surface, faces: { ofTriangle } } = (await engine.run({ kind: 'open-file', name: 'arm.stl', bytes: topo.box(size), angle: 30 })).result;
  const { grid } = (await engine.run({ kind: 'plan-grid', cellSize: cellSize / unit, symmetry: ['y'] })).result;
  const end = (x: number) => Uint32Array.from([...ofTriangle.keys()].filter((t) => [0, 1, 2].every((c) => Math.abs((surface.points[3 * (surface.triangles[3 * t + c] ?? NaN)] ?? NaN) - x) < 1e-4 * size[0])));
  const volumes: number[] = [];
  const add = ({ iterations }: { iterations: readonly { volume: number }[] }) => void volumes.push(...iterations.map(({ volume }) => volume));
  const spec = {
    kind: 'optimize-part' as const, surface, grid, symmetry: ['y'] as const, material: { young: 210e3 * unit ** 2, poisson: 0.3 },
    conditions: [{ type: 'fixed' as const, triangles: end(0), components: [true, true, true] as const }], cases: [], worst: false,
    vibration: { masses: [{ triangles: end(size[0]), at: [100, 10, 20].map((x) => x / unit) as [number, number, number], mass: mass * unit }], massDensity: 7.85e-9 * unit ** 4, ...('leastFrequency' in aim && aim) },
    parameters: { volumeFraction: 'volumeFraction' in aim ? aim.volumeFraction : 1, penalty: 3, epsilon: 1e-6, filterRadius: 5 / unit, moveLimit: 0.05, betaInterval: 18, betaMax: 64, maxIterations, tolerance: 1e-3, keepsBest },
  };
  const go = async (one: JobSpec<'optimize-part'>) => {
    const { result } = await engine.run(one, { onProgress: add });
    add(result);
    return result;
  };
  const from = leftAt === undefined ? undefined : (await go({ ...spec, parameters: { ...spec.parameters, maxIterations: leftAt } })).state;
  const result = await go({ ...spec, ...(from && { from }) });
  return { ended: result.ended, frequency: result.frequency ?? NaN, volume: result.kept?.volume ?? volumes.at(-1) ?? NaN, volumes };
};

test.beforeEach(async ({ page }) => {
  test.skip(test.info().project.name !== 'chromium', 'takes minutes, and its numbers are the same everywhere');
  test.setTimeout(150_000);
  await page.goto('/test/browser/index.html');
  await expect(page).toHaveTitle('ready');
});

test('the finished part swings as fast as asked for, with little material, in every unit and mesh', async ({ page }) => {
  // With struts of about one cell, one comes or goes until the end, and about one design in 15 is too slow just then.
  const plain = await page.evaluate(run, { aim: { leastFrequency: 150 }, maxIterations: 130, keepsBest: true });
  const meters = await page.evaluate(run, { aim: { leastFrequency: 150 }, unit: 1000, maxIterations: 130, keepsBest: true });
  const fine = await page.evaluate(run, { aim: { leastFrequency: 150 }, cellSize: 5 / 3, maxIterations: 130, keepsBest: true });
  // The first finished part is looked at in iteration 54; from there rounding can decide whether a strut is there.
  for (let i = 0; i < 50; i++) expect(Math.abs((meters.volumes[i] ?? NaN) / (plain.volumes[i] ?? NaN) - 1)).toBeLessThan(1e-3);
  // Nothing vanishes at once.
  for (const { volume, volumes } of [plain, meters, fine]) expect(Math.min(...volumes)).toBeGreaterThan(0.85 * volume);
  for (const { frequency } of [plain, meters, fine]) {
    expect(frequency).toBeGreaterThan(0.999 * 150);
    expect(frequency).toBeLessThan(1.05 * 150);
  }
  expect(plain.volume).toBeLessThan(0.3);
  expect(Math.abs(meters.volume / plain.volume - 1)).toBeLessThan(0.06);
  expect(Math.abs(fine.volume / plain.volume - 1)).toBeLessThan(0.1);
});

test('a light device needs hardly any part, but one that holds it', async ({ page }) => {
  const { frequency, volume } = await page.evaluate(run, { aim: { leastFrequency: 100 }, mass: 1e-4, maxIterations: 160, keepsBest: true });
  expect(frequency).toBeGreaterThan(0.999 * 100);
  expect(volume).toBeLessThan(0.15);
});

test('a run that goes on from a saved design does what one without a break does', async ({ page }) => {
  const whole = await page.evaluate(run, { aim: { leastFrequency: 250 }, maxIterations: 75 });
  const broken = await page.evaluate(run, { aim: { leastFrequency: 250 }, maxIterations: 75, leftAt: 62 });
  for (let i = 0; i < 75; i++) expect(Math.abs((broken.volumes[i] ?? NaN) - (whole.volumes[i] ?? NaN))).toBeLessThan(0.02);
});

test('with the same material the other goal finds nothing much faster, and the full part is all there is where too much is asked for', async ({ page }) => {
  const light = await page.evaluate(run, { aim: { leastFrequency: 250 } });
  const meters = await page.evaluate(run, { aim: { leastFrequency: 250 }, unit: 1000 });
  const fast = await page.evaluate(run, { aim: { volumeFraction: light.volume } });
  const tooMuch = await page.evaluate(run, { aim: { leastFrequency: 600 } });
  expect(light.frequency).toBeGreaterThan(0.97 * 250);
  expect(Math.abs(meters.volume / light.volume - 1)).toBeLessThan(0.02);
  expect(Math.abs(meters.frequency / light.frequency - 1)).toBeLessThan(0.01);
  expect(light.frequency / fast.frequency).toBeGreaterThan(0.95);
  expect(tooMuch.ended).toBe('converged');
  for (const volume of tooMuch.volumes) expect(volume).toBeCloseTo(1, 9);
  expect(tooMuch.frequency).toBeLessThan(330);
});
