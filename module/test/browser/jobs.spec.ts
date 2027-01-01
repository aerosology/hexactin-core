/**
 * Files and optimizations in a real worker with real shared memory: first on a stand-in for the core that can be slow or crash at
 * will, then on the core itself.
 */
import { expect, test } from '@playwright/test';
import type { Tools } from './page';

declare const topo: Tools;

const threaded = () => test.info().project.metadata.build === 'threaded';

test.beforeEach(async ({ page }) => {
  await page.goto('/test/browser/index.html');
  await expect(page).toHaveTitle('ready');
});

test('opens a file and groups its faces again', { tag: '@single' }, async ({ page }) => {
  const seen = await page.evaluate(async () => {
    const geometry = topo.client({ stepMs: 30, lazy: true, build: 'single' });
    const spec = topo.file(1, 2, 3, 4, 5);
    const fractions: number[] = [];
    const { result } = await geometry.run(spec, { onProgress: (p) => fractions.push(p.fraction) });
    const again = await geometry.run({ kind: 'group-faces', angle: 60 });
    return { left: spec.bytes.byteLength, triangles: result.surface.triangles.length, fractions, areas: [...again.result.faces.areas] };
  });
  expect(seen).toMatchObject({ left: 0, triangles: 15, areas: [5, 60] });
  expect(seen.fractions.length).toBeGreaterThan(0);
});

test('a slow import and its crash disturb neither the page nor a computation', async ({ page }) => {
  const seen = await page.evaluate(async () => {
    const engine = topo.client({ stepMs: 20 });
    const geometry = topo.client({ stepMs: 300, lazy: true, build: 'single' });
    let ended = false;
    let iterations = 0;
    const run = engine.run({ ...topo.beam, parameters: { ...topo.beam.parameters, maxIterations: 150 } }, {
      onProgress: (p) => { iterations += p.iterations.length; },
    }).then(({ result }) => { ended = true; return iterations + result.iterations.length; });
    let longest = 0;
    let last = performance.now();
    const timer = setInterval(() => {
      longest = Math.max(longest, performance.now() - last);
      last = performance.now();
    }, 10);
    const opened = await topo.ending(geometry.run(topo.file(1, 2)));
    const during = iterations;
    const crashed = await topo.ending(geometry.run(topo.file(1, 255)));
    const lost = await topo.ending(geometry.run({ kind: 'group-faces', angle: 30 }));
    const reopened = await topo.ending(geometry.run(topo.file(1)));
    const alongside = !ended;
    clearInterval(timer);
    return { opened, during, crashed, lost, reopened, alongside, longest, total: await run };
  });
  expect(seen).toMatchObject({ opened: 'done', crashed: 'crashed', lost: 'bad-input', reopened: 'done', alongside: true, total: 150 });
  expect(seen.during).toBeGreaterThan(0);
  expect(seen.longest).toBeLessThan(250); // a step of the import takes 300 ms
});

test('stopping and going on gives the same design as running through', async ({ page }) => {
  const seen = await page.evaluate(async () => {
    const engine = topo.client({ stepMs: 10 });
    const whole = (await engine.run(topo.beam)).result;
    const half = (await engine.run(topo.beam, { onProgress: () => { engine.stop(); } })).result;
    const { result: rest } = await engine.run({ kind: 'resume', maxIterations: 30 });
    const early = engine.run(topo.beam);
    engine.stop(); // before the job has reached the worker
    const { iterations } = (await early).result.state;
    return { half: half.ended, at: half.state.iterations, whole: [...whole.state.design], rest: [...rest.state.design], shown: [...rest.density.slice(0, 2)], early: iterations };
  });
  expect(seen).toMatchObject({ half: 'stopped', shown: [30, 30], early: 1 });
  expect(seen.at).toBeLessThan(30);
  expect(seen.rest).toEqual(seen.whole);
});

test('trying numbers of threads during a run leaves the design as one thread computes it', async ({ page }) => {
  const seen = await page.evaluate(async () => {
    const spec = { ...topo.beam, grid: { cells: [240, 80, 1], size: [0.25, 0.25, 1], origin: [0, 0, 0] }, parameters: { ...topo.beam.parameters, maxIterations: 100 } } as const;
    const compute = async (options: { threads?: number }) => {
      const used = new Set<number | undefined>();
      const note = (iterations: readonly { threads?: number }[]) => { iterations.forEach((i) => used.add(i.threads)); };
      const { result } = await topo.client(options).run(spec, { onProgress: (p) => { note(p.iterations); } });
      note(result.iterations);
      return { design: result.state.design, used: [...used] };
    };
    const [one, free] = [await compute({ threads: 1 }), await compute({})];
    return { one: one.used, free: free.used, differ: one.design.filter((x, i) => x !== free.design[i]).length };
  });
  expect(seen.one).toEqual([1]);
  expect(seen.free.length).toBeGreaterThan(1);
  expect(seen.differ).toBe(0);
});

test('a cancel takes less than a second, also in the middle of a long step', { tag: '@single' }, async ({ page }) => {
  for (const stepMs of [20, 5000]) {
    const seen = await page.evaluate(async (stepMs) => {
      const engine = topo.client({ stepMs });
      const abort = new AbortController();
      const run = topo.ending(engine.run(topo.beam, { signal: abort.signal }));
      await topo.wait(300);
      const start = performance.now();
      abort.abort();
      const code = await run;
      const ms = performance.now() - start;
      return { code, ms, after: await topo.ending(engine.run({ kind: 'resume', maxIterations: 30 })) };
    }, stepMs);
    expect(seen).toMatchObject({ code: 'cancelled', after: 'bad-input' });
    expect(seen.ms).toBeLessThan(1000);
  }
});

test('a density belongs to the page, also after a cancel while the page is busy', async ({ page }) => {
  const seen = await page.evaluate(async () => {
    const abort = new AbortController();
    let raw: Float32Array | null = null;
    let whileBusy: number | undefined;
    const engine = topo.watched(20, (message) => {
      if (raw || message.type !== 'progress' || !('density' in message.progress) || !message.progress.density) return;
      raw = message.progress.density;
      abort.abort();
      const end = performance.now() + 400;
      while (performance.now() < end);
      whileBusy = raw[0];
    });
    let shown: Float32Array | null = null;
    const code = await topo.ending(engine.run(topo.beam, { signal: abort.signal, onProgress: (p) => { shown ??= p.density; } }));
    await topo.wait(200);
    return { code, whileBusy, shown: (shown as Float32Array | null)?.[0], afterwards: (raw as Float32Array | null)?.[0] };
  });
  expect(seen.code).toBe('cancelled');
  expect(seen.whileBusy).toBeGreaterThan(0);
  expect(seen.shown).toBe(seen.whileBusy);
  // The stand-in fills freed memory with -9.
  expect(seen.afterwards).toBe(seen.whileBusy);
});

test('the page chooses the number of threads', { tag: '@single' }, async ({ page }) => {
  const threads = await page.evaluate(async () => {
    const found: number[] = [];
    for (const threads of [1, 2]) {
      const engine = topo.client({ threads });
      await engine.run({ kind: 'system-check', cells: 16 });
      const status = engine.getStatus();
      if (status.state === 'ready') found.push(status.capabilities.threads);
      engine.dispose();
    }
    return found;
  });
  expect(threads).toEqual(threaded() ? [1, 2] : [1, 1]);
});

test.describe('the core itself', () => {
  test('opens the bracket while it computes the system check', async ({ page }) => {
    const seen = await page.evaluate(async () => {
      const [engine, geometry] = [topo.client(), topo.client({ lazy: true, build: 'single' })];
      const check = engine.run({ kind: 'system-check', cells: 128 });
      const faces = await geometry.run(await topo.bracket()).then(({ result }) => result.faces.areas.length);
      return { faces, iterations: (await check).result.iterations };
    });
    expect(seen.iterations).toBeGreaterThan(0);
    expect(seen.faces).toBe(10);
  });

  test('stops, goes on and cancels an optimization', { tag: '@single' }, async ({ page }) => {
    const seen = await page.evaluate(async () => {
      const engine = topo.client();
      // Long enough that the stop arrives before the end.
      const beam = { ...topo.beam, parameters: { ...topo.beam.parameters, maxIterations: 400 } };
      const first = (await engine.run(beam)).result;
      const half = (await engine.run(beam, { onProgress: () => { engine.stop(); } })).result;
      const { result: rest } = await engine.run({ kind: 'resume', maxIterations: 400 });
      const abort = new AbortController();
      const cancelled = topo.ending(engine.run(beam, { signal: abort.signal }));
      const start = performance.now();
      abort.abort();
      return { half: half.ended, whole: [...first.state.design], rest: [...rest.state.design], code: await cancelled, ms: performance.now() - start };
    });
    expect(seen).toMatchObject({ half: 'stopped', code: 'cancelled' });
    expect(seen.ms).toBeLessThan(1000);
    expect(seen.rest).toEqual(seen.whole);
  });

  test('computes half of a box that its load allows, and shows it whole', async ({ page }) => {
    const seen = await page.evaluate(async () => {
      const engine = topo.client();
      const pulled = { ...topo.beam, conditions: topo.beam.conditions.map((c) => (c.type === 'load' ? { ...c, traction: [0.2, 0, 0] as const } : c)) };
      const { found } = (await engine.run({ kind: 'find-symmetry', grid: pulled.grid, conditions: pulled.conditions })).result;
      const whole = (await engine.run(pulled)).result;
      const half = (await engine.run({ ...pulled, symmetry: ['y'] })).result;
      const compliance = [half, whole].map(({ iterations }) => iterations.at(-1)?.compliance ?? NaN);
      return { found, compliance, cells: half.state.design.length, difference: Math.max(...half.density.map((d, i) => Math.abs(d - (whole.density[i] ?? NaN)))) };
    });
    expect(seen).toMatchObject({ found: [{ symmetry: 'x', loaded: false }, { symmetry: 'y', loaded: true }], cells: 600 });
    expect(seen.compliance[0]).toBeCloseTo(seen.compliance[1] ?? NaN, 5);
    expect(seen.difference).toBeLessThan(1e-3);
  });
});
