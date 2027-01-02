/** The jobs that the module puts together from many parts, as a page sees them. */
import { expect, test } from '@playwright/test';
import type { FindBucklingSpec } from '../../../interface/cases';
import type { JobSpec } from '../../../interface/protocol';
import type { Tools } from './page';

declare const topo: Tools;
/** Of an arm with two forces. */
declare const engine: ReturnType<Tools['client']>;
declare const cases: JobSpec<'optimize-part'>;
declare const finished: Omit<FindBucklingSpec, 'kind'>;

test.beforeEach(async ({ page }) => {
  await page.goto('/test/browser/index.html');
  await expect(page).toHaveTitle('ready');
  await page.evaluate(async () => {
    const engine = topo.client();
    const { surface, faces: { ofTriangle } } = (await engine.run({ kind: 'open-file', name: 'arm.stl', bytes: topo.box([40, 10, 10]), angle: 30 })).result;
    const { grid } = (await engine.run({ kind: 'plan-grid', cellSize: 2.5, symmetry: [] })).result;
    const end = (x: number) => Uint32Array.from([...ofTriangle.keys()].filter((t) => [0, 1, 2].every((c) => surface.points[3 * (surface.triangles[3 * t + c] ?? NaN)] === x)));
    const part = {
      surface, grid, material: { young: 210e3, poisson: 0.3 },
      conditions: [{ type: 'fixed', triangles: end(0), components: [true, true, true] }, { type: 'force', triangles: end(40), force: [-100, 0, 0], per: 'total' }, { type: 'force', triangles: end(40), force: [0, 50, 0], per: 'total' }],
    } as const;
    const cases = {
      ...part, kind: 'optimize-part', cases: [{ weight: 1, forces: [1] }, { weight: 1, forces: [2] }],
      parameters: { volumeFraction: 0.5, penalty: 3, epsilon: 1e-6, filterRadius: 4, moveLimit: 0.05, betaInterval: 10, betaMax: 8, maxIterations: 20, tolerance: 1e-9 },
    } as const;
    const finished = { ...part, density: new Float32Array(grid.cells.reduce((count, n) => count * (n + 1), 1)).fill(1), level: 0.5 } as const;
    Object.assign(window, { engine, cases, finished });
  });
});

for (const worst of [true, false]) test(`a run for the ${worst ? 'worst' : 'mean'} of load cases that is stopped goes on as if it had not been`, async ({ page }) => {
  const seen = await page.evaluate(async (worst) => {
    // Long enough to be stopped on the way.
    const maxIterations = 100;
    const spec = { ...cases, worst, parameters: { ...cases.parameters, maxIterations } };
    const whole = (await engine.run(spec)).result;
    const numbers: number[] = [];
    const stopped = (await engine.run(spec, { onProgress: ({ iterations }) => { numbers.push(...iterations.map(({ number }) => number)); if (numbers.length > 3) engine.stop(); } })).result;
    // What only looks at the part leaves the run alone.
    await engine.run({ kind: 'group-faces', angle: 30 });
    const rest = (await engine.run({ kind: 'resume', maxIterations })).result;
    const from = (await engine.run({ ...spec, from: stopped.state })).result;
    const apart = (one: typeof whole) => one.state.design.reduce((most, x, i) => Math.max(most, Math.abs(x - (whole.state.design[i] ?? NaN))), 0);
    const compliance = (one: typeof whole) => one.iterations.at(-1)?.compliance ?? NaN;
    return { ended: stopped.ended, worse: Math.abs(compliance(from) / compliance(whole) - 1), at: stopped.state.iterations, resumed: apart(rest), reopened: apart(from), count: whole.state.iterations, cases: whole.deformations?.length };
  }, worst);
  expect(seen).toMatchObject({ ended: 'stopped', resumed: 0, count: 100, cases: 2 });
  expect(seen.at).toBeLessThan(seen.count);
  // The solver starts from nothing then. For the worst its rounding decides which of several parts that are as good comes out.
  if (worst) expect(seen.worse).toBeLessThan(2e-3);
  else expect(seen.reopened).toBeLessThan(1e-4);
});

test('each can be cancelled at any time, and the next job follows', { tag: '@single' }, async ({ page }) => {
  const seen = await page.evaluate(async () => {
    const endings: string[] = [];
    for (const spec of [{ ...cases, vibration: { massDensity: 7.85e-9, masses: [] } }, { ...finished, kind: 'find-buckling' }, { ...finished, kind: 'find-frequencies', massDensity: 7.85e-9, masses: [] }] as const) {
      for (const ms of [0, 5, 40]) {
        const abort = new AbortController();
        const run = topo.ending(engine.run(spec as typeof cases, { signal: abort.signal }));
        setTimeout(() => { abort.abort(); }, ms);
        endings.push(await run);
      }
      endings.push(await topo.ending(engine.run({ kind: 'group-faces', angle: 30 })));
    }
    const { vibrations } = (await engine.run({ ...finished, kind: 'find-frequencies', massDensity: 7.85e-9, masses: [] })).result;
    return { endings, count: vibrations.length };
  });
  // A short search may end before it is cancelled.
  expect([...new Set(seen.endings)].sort()).toEqual(['cancelled', 'done']);
  expect(seen.endings.slice(0, 4)).toEqual(['cancelled', 'cancelled', 'cancelled', 'done']);
  expect([seen.endings[7], seen.endings[11], seen.count]).toEqual(['done', 'done', 6]);
});

test('what does not go together is refused before anything is computed', async ({ page }) => {
  const seen = await page.evaluate(async () => {
    const { parameters } = cases;
    const vibration = { massDensity: 7.85e-9, masses: [] };
    return Promise.all([
      { ...cases, cases: [] }, { ...cases, cases: [{ weight: 0, forces: [1] }] }, { ...cases, parameters: { ...parameters, maxDisplacement: 1 } }, { ...cases, vibration, parameters: { ...parameters, volumeFraction: 1, maxStress: 1 } },
      { ...cases, worst: true, cases: [] }, { ...cases, worst: true, cases: [{ weight: 0, forces: [1] }] }, { ...cases, worst: true, parameters: { ...parameters, maxDisplacement: 1 } },
      { ...cases, vibration: { ...vibration, massDensity: 0 } }, { ...finished, kind: 'find-buckling', density: new Float32Array(3) }, { ...finished, kind: 'find-buckling', loads: [[1]], load: 1 },
    ].map(async (spec) => topo.ending(topo.client().run(spec as typeof cases))));
  });
  expect(seen).toEqual(Array(10).fill('bad-input'));
});

test('the goals of a frequency go with larger cells first, and with the best design only where there is a limit', async ({ page }) => {
  const seen = await page.evaluate(async () => {
    const [, pushed] = cases.conditions;
    if (pushed?.type !== 'force') throw new Error('it is pushed');
    const vibration = { massDensity: 7.85e-9, masses: [{ mass: 1e-3, at: [45, 5, 5] as const, triangles: pushed.triangles }] };
    const go = async (leastFrequency?: number) => {
      const parameters = { ...cases.parameters, filterRadius: 3, betaInterval: 8, maxIterations: 40, keepsBest: true };
      const { grid } = (await engine.run({ kind: 'plan-grid', cellSize: 2.5, symmetry: [], continuation: true })).result;
      const { result } = await engine.run({ ...cases, grid, continuation: { coarseIterations: 4 }, parameters, vibration: { ...vibration, ...(leastFrequency && { leastFrequency }) } });
      return { frequency: result.frequency ?? NaN, best: result.kept?.finishedFrequency ?? null, volume: result.iterations.at(-1)?.volume ?? NaN };
    };
    return { high: await go(), least: await go(200) };
  });
  expect(seen.high.best).toBeNull();
  expect(seen.high.volume).toBeCloseTo(0.5, 1);
  expect(seen.high.frequency).toBeGreaterThan(200);
  expect(seen.least.frequency).toBeGreaterThan(0.999 * 200);
  if (seen.least.best) expect(Math.abs(seen.least.best / seen.least.frequency - 1)).toBeLessThan(1e-3);
});

test('the lightest part with a least frequency has no given volume that its solid zones could exceed', async ({ page }) => {
  const seen = await page.evaluate(async () => {
    const { parameters, conditions } = cases;
    const [hold] = conditions;
    if (hold?.type !== 'fixed') throw new Error('it is held');
    const spec = {
      ...cases, cases: [], conditions: [...conditions, { type: 'solid', triangles: hold.triangles, depth: 15 }], parameters: { ...parameters, volumeFraction: 0.1, maxIterations: 3 },
    } as const;
    const vibration = { massDensity: 7.85e-9, masses: [] };
    return { given: await topo.ending(engine.run({ ...spec, vibration })), least: await topo.ending(engine.run({ ...spec, vibration: { ...vibration, leastFrequency: 1000 } })) };
  });
  expect(seen).toEqual({ given: 'bad-input', least: 'done' });
});
