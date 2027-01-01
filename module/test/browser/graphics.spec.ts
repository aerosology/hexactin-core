/** The solver on the graphics card against the one on the processor. Without a card Chromium computes the shaders on the processor, slowly. */
import { expect, test } from '@playwright/test';
import type { Tools } from './page';

declare const topo: Tools;

test.use({ launchOptions: { args: ['--enable-unsafe-webgpu', '--use-webgpu-adapter=swiftshader', '--enable-features=Vulkan'] } });

test.beforeEach(async ({ page }) => {
  await page.goto('/test/browser/index.html');
  await expect(page).toHaveTitle('ready');
});

/** Runs in the page: the same job on the processor and with the card. */
async function onBoth(job: 'box' | 'long beam' | 'half of a box' | 'box with springs' | 'bracket' | 'half of the bracket, uncertain direction' | 'bracket, large cubes first') {
  // Uneven, with an odd number of cells and long ones, in the units of another problem, and enough cells for a grid between the finest and the coarsest.
  const box: typeof topo.beam = {
    ...topo.beam,
    grid: { cells: [29, 16, 11], size: [2, 2.4, 5], origin: [0, 0, 0] },
    conditions: [
      { type: 'fixed', blocks: [{ min: [0, 0, 0], max: [0, 38.4, 55] }], components: [true, true, true] },
      { type: 'fixed', blocks: [{ min: [0, 0, 0], max: [58, 38.4, 0] }], components: [false, false, true] },
      { type: 'load', blocks: [{ min: [58, 0, 0], max: [58, 10, 55] }], traction: [0, -300, 100] },
      // Nearly without stiffness beside full cells: half precision of the card has to hold both.
      { type: 'void', blocks: [{ min: [14, 10, 15], max: [44, 28, 55] }] },
    ],
    parameters: { ...topo.beam.parameters, filterRadius: 3, betaInterval: 3, maxIterations: 8, epsilon: 1e-9 },
  };
  /** With a stiffness that the card cannot compute from the density, and held by springs at nodes alone. */
  const sprung: typeof topo.beam = {
    ...box,
    conditions: [
      { type: 'spring', blocks: [{ min: [0, 0, 0], max: [0, 38.4, 55] }], stiffness: [4e5, 2e5, 1e5] },
      { type: 'spring', blocks: [{ min: [0, 0, 0], max: [58, 38.4, 0] }], stiffness: [0, 3e4, 6e5] },
      { type: 'load', blocks: [{ min: [58, 0, 0], max: [58, 10, 55] }], traction: [0, -300, 100] },
    ],
    parameters: { ...box.parameters, penalty: 4, epsilon: 1e-6 },
  };
  /** Of a box that its load leaves symmetric. */
  const half: typeof topo.beam = {
    ...box,
    conditions: box.conditions.map((c) => (c.type === 'load' ? { ...c, blocks: [{ min: [58, 0, 0], max: [58, 38.4, 55] }], traction: [0, 0, 100] as const } : c)),
    symmetry: ['y'],
  };
  /** Bends so evenly that neighboring nodes move nearly alike, on three coarser grids. */
  const long: typeof topo.beam = {
    ...topo.beam,
    grid: { cells: [16, 96, 16], size: [1, 1, 1], origin: [0, 0, 0] },
    conditions: [
      { type: 'fixed', blocks: [{ min: [0, 0, 0], max: [16, 0, 16] }], components: [true, true, true] },
      { type: 'load', blocks: [{ min: [6, 96, 6], max: [10, 96, 10] }], traction: [0, 0, -2] },
    ],
    parameters: { ...topo.beam.parameters, maxIterations: 8 },
  };
  /** With `continuation` the card goes from the large cubes on to the small ones, and with `uncertain` from one mirroring to the other. */
  const bracket = async (continuation: boolean, uncertain: boolean) => {
    const [cellSize, geometry] = [2.5, topo.client({ lazy: true, build: 'single' })];
    const opened = (await geometry.run(await topo.bracket('stl'))).result;
    const { grid } = (await geometry.run({ kind: 'plan-grid', cellSize, symmetry: uncertain ? ['y'] : [], continuation })).result;
    geometry.dispose();
    const part = topo.bracketPart(opened, grid, cellSize, 8, uncertain);
    if (uncertain) {
      const conditions = part.conditions.map((c) => (c.type === 'force' ? { ...c, aim: 'any' as const } : c));
      return { ...part, conditions, parameters: { ...part.parameters, conservatism: 0.5 } };
    }
    return continuation ? { ...part, continuation: { coarseIterations: 3 } } : part;
  };
  const spec = job === 'box' ? box : job === 'long beam' ? long : job === 'half of a box' ? half : job === 'box with springs' ? sprung : await bracket(job === 'bracket, large cubes first', job === 'half of the bracket, uncertain direction');
  const runs = [];
  for (const graphics of [false, true]) {
    const engine = topo.client({ graphics: graphics && 'software-too' });
    const iterations: { compliance: number; steps: number; solving: number; givenUp: number }[] = [];
    const take = (fresh: readonly { compliance: number; solverIterations: number; graphics?: { solve: number; givenUp: number } }[]) => {
      iterations.push(...fresh.map((i) => ({ compliance: i.compliance, steps: i.solverIterations, solving: i.graphics?.solve ?? 0, givenUp: i.graphics?.givenUp ?? 0 })));
    };
    const { result } = await engine.run(spec, { onProgress: (p) => { take(p.iterations); } });
    take(result.iterations);
    const status = engine.getStatus();
    const { deformation } = result;
    runs.push({
      iterations, cells: spec.grid.cells.reduce((count, n) => count * n), design: [...result.state.design], card: status.state === 'ready' ? status.capabilities.graphics : undefined,
      displacement: typeof deformation === 'string' ? deformation : [...deformation.displacement],
    });
    engine.dispose();
  }
  return runs;
}

for (const job of ['box', 'long beam', 'half of a box', 'box with springs', 'bracket', 'half of the bracket, uncertain direction', 'bracket, large cubes first'] as const) {
  test(`the graphics card finds the same design: ${job}`, async ({ page }) => {
    const { build } = test.info().project.metadata;
    test.skip(test.info().project.name !== 'chromium', 'needs WebGPU and shared memory');
    test.setTimeout(120_000);
    expect(build).toBe('threaded');
    const [processor, card] = await page.evaluate(onBoth, job);
    expect(processor?.card).toBeUndefined();
    expect(card?.card).toHaveProperty('name');
    expect(card?.iterations).toHaveLength(8);
    if (job.startsWith('half')) expect(card?.design).toHaveLength((card?.cells ?? NaN) / 2);
    for (const [i, { compliance, steps, solving, givenUp }] of (card?.iterations ?? []).entries()) {
      expect(solving).toBeGreaterThan(0);
      expect(givenUp).toBe(0);
      // The processor corrects what the card gets wrong, which may take an iteration more. Two more would mean that the matrices lost digits.
      // One iteration after the change to small cubes it was two, 19 against 17, with the steps of a run that begins from that design.
      expect(steps).toBeLessThanOrEqual((processor?.iterations[i]?.steps ?? 0) + (job === 'bracket, large cubes first' ? 2 : 1));
      expect(Math.abs(compliance / (processor?.iterations[i]?.compliance ?? NaN) - 1)).toBeLessThan(1e-6);
    }
    // Equal bit for bit would mean that the card failed and the processor took over.
    expect(card?.design).not.toEqual(processor?.design);
    const furthest = (values: readonly number[] | string | undefined, from?: readonly number[] | string) =>
      typeof values === 'object' ? Math.max(...values.map((x, i) => Math.abs(x - (typeof from === 'object' ? (from[i] ?? NaN) : 0)))) : NaN;
    expect(furthest(card?.design, processor?.design)).toBeLessThan(1e-5);
    // Of the solid part, which the card solves from stored stiffnesses.
    expect(furthest(card?.displacement, processor?.displacement)).toBeLessThan(1e-5 * furthest(processor?.displacement));
  });
}

for (const mirrored of [false, true]) test(`the stress of each load is the same with one thread, several, and nearly so with the graphics card, ${mirrored ? 'each mirrored by itself' : 'on the whole'}`, async ({ page }) => {
  test.skip(test.info().project.name !== 'chromium', 'needs WebGPU and shared memory');
  test.setTimeout(120_000);
  const [one, three, card] = await page.evaluate(async (mirrored) => {
    const cellSize = 2.5;
    const found = [];
    for (const options of [{ build: 'single' }, { threads: 3 }, { graphics: 'software-too' }] as const) {
      const engine = topo.client(options);
      const opened = (await engine.run(await topo.bracket('stl'))).result;
      const { grid } = (await engine.run({ kind: 'plan-grid', cellSize, symmetry: mirrored ? ['y'] : [] })).result;
      const { parameters: { penalty, epsilon, filterRadius }, ...rest } = topo.bracketPart(opened, grid, cellSize, 1, mirrored);
      const [, pull] = rest.conditions;
      // Kept and reversed across y
      const own = mirrored && pull?.type === 'force' ? { conditions: [...rest.conditions, { ...pull, force: [0, 30, 0] as const }], loads: [[1], [2]], mirrorEach: true } : { loads: [[2], [3]] };
      const { zones } = (await engine.run({ ...rest, ...own, kind: 'analyze-part', parameters: { penalty, epsilon, filterRadius } })).result;
      const design = Float64Array.from(zones, (_, i) => 0.6 + 0.3 * ((i * 31) % 17) / 17);
      const { result } = await engine.run({ kind: 'evaluate', design, beta: 8, stress: { finished: true } });
      found.push({
        solving: result.graphics?.solve ?? 0, givenUp: result.graphics?.givenUp ?? 0,
        loads: result.loads.map(({ stress }) => stress && { mean: stress.mean, finished: stress.finished, derivative: [...stress.meanDerivative] }),
      });
      engine.dispose();
    }
    return found;
  }, mirrored);
  expect(one?.loads).toHaveLength(2);
  expect(three?.loads).toEqual(one?.loads);
  expect(card?.solving).toBeGreaterThan(0);
  expect(card?.givenUp).toBe(0);
  for (const [i, exact] of (one?.loads ?? []).entries()) {
    const found = card?.loads[i];
    if (!exact || !found || typeof exact.finished !== 'number' || typeof found.finished !== 'number') throw new Error('each load has a stress');
    // Equal bit for bit would mean that the card did nothing.
    expect(found.derivative).not.toEqual(exact.derivative);
    expect(Math.abs(found.mean / exact.mean - 1)).toBeLessThan(1e-6);
    expect(Math.abs(found.finished / exact.finished - 1)).toBeLessThan(1e-5);
    const most = Math.max(...exact.derivative.map(Math.abs));
    expect(Math.max(...exact.derivative.map((x, cell) => Math.abs(x - (found.derivative[cell] ?? NaN))))).toBeLessThan(1e-5 * most);
  }
});

test('without a usable graphics card the processor computes and says why', { tag: '@single' }, async ({ page }) => {
  test.skip(test.info().project.name === 'chromium', 'has a card');
  const seen = await page.evaluate(async () => {
    const engine = topo.client({ graphics: true });
    const { result } = await engine.run({ ...topo.beam, parameters: { ...topo.beam.parameters, maxIterations: 2 } });
    const status = engine.getStatus();
    return { iterations: result.state.iterations, graphics: status.state === 'ready' ? status.capabilities.graphics : undefined };
  });
  expect(seen.iterations).toBe(2);
  expect(seen.graphics).toHaveProperty('error');
});
