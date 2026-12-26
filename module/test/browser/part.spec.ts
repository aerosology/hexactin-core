/** From the file of a part to its design, on the stand-in for the core and on the core itself. */
import { execFile } from 'node:child_process';
import { mkdtemp, readFile, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { basename, join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { promisify } from 'node:util';
import { expect, test } from '@playwright/test';
import type { Tools } from './page';

declare const topo: Tools;

const CELL = 2.5;
const path = (from: string) => fileURLToPath(new URL(`../../../${from}`, import.meta.url));

/** The checksum of the design that the command line finds for a job file; those of `fixtures/jobs/` say the same as `bracketPart`. */
async function natively(file: string): Promise<string> {
  const args = ['run', '--quiet', '--profile', 'test', '--package', 'topo-cli', '--', 'optimize', file, join(tmpdir(), `${basename(file)}.stl`)];
  const { stdout } = await promisify(execFile)('cargo', args, { cwd: path('core') });
  return stdout.trim().slice(-16);
}

/** FNV-1a over the bits, as in the core. */
function checksum(design: readonly number[]): string {
  let hash = 0xcbf29ce484222325n;
  for (const byte of new Uint8Array(Float64Array.from(design).buffer)) hash = BigInt.asUintN(64, (hash ^ BigInt(byte)) * 0x100000001b3n);
  return hash.toString(16).padStart(16, '0');
}

test.beforeEach(async ({ page }) => {
  await page.goto('/test/browser/index.html');
  await expect(page).toHaveTitle('ready');
});

test('the grid is planned while the other engine computes, and a refusal leaves the part open', async ({ page }) => {
  const seen = await page.evaluate(async () => {
    const engine = topo.client({ stepMs: 20 });
    const geometry = topo.client({ stepMs: 50, lazy: true, build: 'single' });
    await geometry.run(topo.file(1, 2));
    let ended = false;
    const run = engine.run({ ...topo.part, parameters: { ...topo.part.parameters, maxIterations: 100 } }).then(() => { ended = true; });
    const refused = await topo.ending(geometry.run({ kind: 'plan-grid', cellSize: -1, symmetry: [] }));
    const { cells, grid } = (await geometry.run({ kind: 'plan-grid', cellSize: 2, symmetry: [] })).result;
    const alongside = !ended;
    await run;
    return { refused, cells, size: grid.size, alongside };
  });
  expect(seen).toEqual({ refused: 'bad-input', cells: 1000, size: [2, 2, 2], alongside: true });
});

test('a part stops, goes on and is cancelled like an example, and the page keeps its surface', async ({ page }) => {
  const seen = await page.evaluate(async () => {
    const engine = topo.client({ stepMs: 10 });
    const whole = (await engine.run(topo.part)).result;
    const early = engine.run(topo.part);
    engine.stop(); // before the job has reached the worker: it ends with the first design, not without one
    const half = (await early).result;
    const { result: rest } = await engine.run({ kind: 'resume', maxIterations: 30 });
    const abort = new AbortController();
    const cancelled = topo.ending(engine.run(topo.part, { signal: abort.signal }));
    abort.abort();
    return {
      half: { ended: half.ended, at: half.state.iterations }, whole: [...whole.state.design], rest: [...rest.state.design],
      code: await cancelled, after: await topo.ending(engine.run({ kind: 'resume', maxIterations: 30 })), points: topo.part.surface.points.length,
    };
  });
  expect(seen).toMatchObject({ half: { ended: 'stopped', at: 1 }, code: 'cancelled', after: 'bad-input', points: 9 });
  expect(seen.rest).toEqual(seen.whole);
});

for (const [format, job] of [['stl', 'bracket'], ['msh', 'bracket-mesh']] as const) {
  test(`the bracket from its ${format} file has the same design here and natively, also when it is stopped on the way`, async ({ page }) => {
    test.setTimeout(180_000);
    const seen = await page.evaluate(async ([cellSize, format]) => {
      const [engine, geometry] = [topo.client(), topo.client({ lazy: true, build: 'single' })];
      const opened = (await geometry.run(await topo.bracket(format))).result;
      const grid = opened.mesh?.grid ?? (await geometry.run({ kind: 'plan-grid', cellSize, symmetry: [] })).result.grid;
      const part = topo.bracketPart(opened, grid, cellSize, 20);
      const whole = (await engine.run(part)).result;
      let stopped = false;
      const half = (await engine.run(part, { onProgress: () => { if (!stopped) engine.stop(); stopped = true; } })).result;
      const { result: rest } = await engine.run({ kind: 'resume', maxIterations: 20 });
      return { ended: whole.ended, half: half.ended, shown: whole.density.length, nodes: grid.cells.reduce((n, c) => n * (c + 1), 1), whole: [...whole.state.design], rest: [...rest.state.design] };
    }, [CELL, format] as const);
    expect(seen).toMatchObject({ ended: 'max-iterations', half: 'stopped' });
    expect(seen.shown).toBe(seen.nodes);
    expect(seen.rest).toEqual(seen.whole);
    expect(checksum(seen.whole)).toBe(await natively(path(`fixtures/jobs/${job}.json`)));
  });
}

test('hexahedra with bending modes give the same design here and natively, and another one than without', async ({ page }) => {
  test.setTimeout(180_000);
  // A bar of 12 × 3 × 2 that gets thinner towards its end, so that no cell is a brick
  const nodes = [0, 1, 2].flatMap((k) => [0, 1, 2, 3].flatMap((j) => Array.from({ length: 13 }, (_, i) => [i, j * (1 - i / 24), k * (1 - i / 36)])));
  const cells = [0, 1].flatMap((k) => [0, 1, 2].flatMap((j) => Array.from({ length: 12 }, (_, i) => {
    const below = [0, 1, 14, 13].map((n) => 1 + i + 13 * j + 52 * k + n);
    return [...below, ...below.map((n) => n + 52)];
  })));
  const lines = (rows: number[][]) => rows.map((row, i) => [i + 1, ...row].join(', ')).join('\n');
  const mesh = `*NODE\n${lines(nodes)}\n*ELEMENT, TYPE=C3D8\n${lines(cells)}\n`;
  const material = { young: 2000, poisson: 0.3 };
  const parameters = {
    volumeFraction: 0.5, penalty: 3, epsilon: 1e-6, filterRadius: 1.2, moveLimit: 0.05, betaInterval: 10, betaMax: 128, maxIterations: 15, tolerance: 1e-5,
  };
  const seen = await page.evaluate(async ({ mesh, material, parameters }) => {
    const engine = topo.client();
    const { surface, faces: { ofTriangle }, mesh: own } = (await engine.run({
      kind: 'open-file', name: 'bar.inp', bytes: new TextEncoder().encode(mesh).buffer, angle: 30,
    })).result;
    if (!own) throw new Error('there is a mesh');
    const across = (x: number) => {
      const triangle = ofTriangle.findIndex((_, t) => [0, 1, 2].every((c) => surface.points[3 * (surface.triangles[3 * t + c] ?? 0)] === x));
      return ofTriangle[triangle] ?? -1;
    };
    const [held, pulled] = [across(0), across(12)];
    const on = (face: number) => Uint32Array.from([...ofTriangle.keys()].filter((t) => ofTriangle[t] === face));
    const design = async (bendingModes: boolean) => [...(await engine.run({
      kind: 'optimize-part', surface, grid: own.grid, mesh: own.cells, material, parameters: { ...parameters, bendingModes },
      conditions: [
        { type: 'fixed', triangles: on(held), components: [true, true, true] },
        { type: 'force', triangles: on(pulled), force: [0, 0, -1], per: 'total' },
      ],
    })).result.state.design];
    return { held, pulled, plain: await design(false), bending: await design(true) };
  }, { mesh, material, parameters });
  const folder = await mkdtemp(join(tmpdir(), 'hexactine-'));
  await writeFile(join(folder, 'bar.inp'), mesh);
  const native = async (bendingModes: boolean) => {
    const file = join(folder, `bar-${String(bendingModes)}.json`);
    await writeFile(file, JSON.stringify({
      file: 'bar.inp', angle: 30, material, parameters: { ...parameters, bendingModes },
      conditions: [
        { type: 'fixed', faces: [seen.held], components: [true, true, true] },
        { type: 'force', faces: [seen.pulled], force: [0, 0, -1], per: 'total' },
      ],
    }));
    return natively(file);
  };
  expect(checksum(seen.plain)).toBe(await native(false));
  expect(checksum(seen.bending)).toBe(await native(true));
  expect(seen.bending).not.toEqual(seen.plain);
});

test('a mesh along the surface is the same here and natively, and an optimization runs on it', async ({ page }) => {
  test.setTimeout(180_000);
  const tube = path('fixtures/geometry/tube.stl');
  const made = join(await mkdtemp(join(tmpdir(), 'hexactine-')), 'tube.msh');
  await promisify(execFile)('cargo', ['run', '--quiet', '--profile', 'test', '--package', 'topo-cli', '--', 'mesh', tube, '1.3', made], { cwd: path('core') });
  const seen = await page.evaluate(async ({ tube, made }) => {
    const [engine, geometry] = [topo.client(), topo.client({ lazy: true, build: 'single' })];
    const open = async (name: string, bytes: number[]) => (await engine.run({ kind: 'open-file', name, bytes: Uint8Array.from(bytes).buffer, angle: 30 })).result;
    const native = (await open('tube.msh', made)).mesh;
    const { surface, faces, report } = await open('tube.stl', tube);
    const [{ result: fitted }, { result: threaded }] = [
      await geometry.run({ kind: 'open-file', name: 'tube.stl', bytes: Uint8Array.from(tube).buffer, angle: 30 }).then(() => geometry.run({ kind: 'fit-mesh', cellSize: 1.3, angle: 30 })),
      await engine.run({ kind: 'fit-mesh', cellSize: 1.3, angle: 30 }),
    ];
    const { grid, cells } = fitted.mesh;
    // The flat ends of the tube
    const ends = [0, 1].map((end) => {
      const level = end ? report.max : report.min;
      return [0, 1, 2].map((d) => {
        const at = (t: number) => [0, 1, 2].every((c) => Math.abs((surface.points[3 * (surface.triangles[3 * t + c] ?? 0) + d] ?? NaN) - (level[d] ?? NaN)) < 1e-6);
        const face = [...faces.ofTriangle].find((_, t) => at(t));
        return Uint32Array.from([...fitted.liesOn.keys()].filter((t) => faces.ofTriangle[fitted.liesOn[t] ?? 0] === face));
      }).reduce((a, b) => (b.length > a.length ? b : a));
    });
    const { result } = await engine.run({
      kind: 'optimize-part', surface: fitted.surface, grid, mesh: cells, material: { young: 2000, poisson: 0.3 },
      conditions: [
        { type: 'fixed', triangles: ends[0] ?? new Uint32Array(), components: [true, true, true] },
        { type: 'force', triangles: ends[1] ?? new Uint32Array(), force: [1, 1, 1], per: 'total' },
      ],
      parameters: { volumeFraction: 0.5, penalty: 3, epsilon: 1e-6, filterRadius: 3, moveLimit: 0.05, betaInterval: 10, betaMax: 128, maxIterations: 3, tolerance: 1e-5, bendingModes: true },
    });
    const same = (one: typeof cells | undefined) => one && [...one.points].join() === [...cells.points].join() && [...one.nodes].join() === [...cells.nodes].join();
    return {
      cells: cells.cellSizes.length, native: same(native?.cells), threaded: same(threaded.mesh.cells),
      ended: result.ended, cellsDesigned: result.state.design.length,
    };
  }, { tube: [...await readFile(tube)], made: [...await readFile(made)] });
  expect(seen.cells).toBeGreaterThan(100);
  expect(seen).toMatchObject({ native: true, threaded: true, ended: 'max-iterations', cellsDesigned: seen.cells });
});

test('half of the symmetric bracket is computed, with the same design here and natively, and shown whole', async ({ page }) => {
  test.setTimeout(180_000);
  const seen = await page.evaluate(async (cellSize) => {
    const [engine, geometry] = [topo.client(), topo.client({ lazy: true, build: 'single' })];
    const opened = (await geometry.run(await topo.bracket('stl'))).result;
    const { grid } = (await geometry.run({ kind: 'plan-grid', cellSize, symmetry: ['y'] })).result;
    const part = topo.bracketPart(opened, grid, cellSize, 20, true);
    const { found } = (await geometry.run({ kind: 'find-symmetry', surface: part.surface, conditions: part.conditions })).result;
    const { density, deformation, state } = (await engine.run(part)).result;
    if (typeof deformation === 'string') throw new Error(deformation);
    const [nx, ny, nz] = grid.cells;
    const across = nx + 1;
    /** The largest difference to the image of each node, and the largest value. */
    const compare = (values: Float32Array, sign = 1, each = 1, component = 0) => {
      let [difference, most] = [0, 0];
      for (let node = 0; node < density.length; node++) {
        const y = Math.floor(node / across) % (ny + 1);
        const value = (n: number) => values[each * n + component] ?? NaN;
        difference = Math.max(difference, Math.abs(value(node) - sign * value(node + across * (ny - 2 * y))));
        most = Math.max(most, Math.abs(value(node)));
      }
      return { difference, isZero: most === 0 };
    };
    const { stress, displacement } = deformation;
    return {
      found, cells: nx * ny * nz, design: [...state.design], shown: density.length, nodes: across * (ny + 1) * (nz + 1),
      images: [compare(density), compare(stress), compare(displacement, 1, 3, 0), compare(displacement, -1, 3, 1), compare(displacement, 1, 3, 2)],
    };
  }, CELL);
  expect(seen.found).toEqual([{ symmetry: 'y', loaded: true }]);
  expect(seen.design.length).toBe(seen.cells / 2);
  expect(seen.shown).toBe(seen.nodes);
  expect(seen.images).toEqual(Array(5).fill({ difference: 0, isZero: false }));
  expect(checksum(seen.design)).toBe(await natively(path('fixtures/jobs/bracket-symmetric.json')));
});

test('mesh continuation gives the same design here and natively, also when it is stopped on the large cells', async ({ page }) => {
  test.setTimeout(180_000);
  const seen = await page.evaluate(async (cellSize) => {
    const [engine, geometry] = [topo.client(), topo.client({ lazy: true, build: 'single' })];
    const opened = (await geometry.run(await topo.bracket('stl'))).result;
    const { grid } = (await geometry.run({ kind: 'plan-grid', cellSize, symmetry: [], continuation: true })).result;
    const part = { ...topo.bracketPart(opened, grid, cellSize, 20), continuation: { coarseIterations: 12 } };
    const whole = (await engine.run(part)).result;
    const run = engine.run(part);
    engine.stop();
    const half = (await run).result;
    const { result: rest } = await engine.run({ kind: 'resume', maxIterations: 20 });
    return {
      at: whole.state.iterations, whole: [...whole.state.design], rest: [...rest.state.design],
      half: { at: half.state.iterations, cells: half.state.design.length, nodes: half.density.length }, grid: grid.cells,
    };
  }, CELL);
  const [nx, ny, nz] = seen.grid;
  expect(seen.at).toBe(20);
  expect(seen.half).toEqual({ at: 1, cells: nx * ny * nz, nodes: (nx + 1) * (ny + 1) * (nz + 1) });
  expect(seen.rest).toEqual(seen.whole);
  expect(checksum(seen.whole)).toBe(await natively(path('fixtures/jobs/bracket-continuation.json')));
});
