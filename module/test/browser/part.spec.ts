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

/** The checksum of the design that the command line finds for a job file; those of the bracket in `fixtures/jobs/` say the same as `bracketPart`. */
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
  test(`the bracket from its ${format} file has the same design here and natively, also when it is stopped on the way`, { tag: '@single' }, async ({ page }) => {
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

test('a tube, which leaves half of its grid empty, has the same design here and natively', async ({ page }) => {
  test.setTimeout(180_000);
  const design = await page.evaluate(async () => {
    const [engine, geometry] = [topo.client(), topo.client({ lazy: true, build: 'single' })];
    const { surface, faces: { ofTriangle } } = (await geometry.run(await topo.tube())).result;
    const { grid } = (await geometry.run({ kind: 'plan-grid', cellSize: 0.5, symmetry: [] })).result;
    const end = (face: number) => Uint32Array.from([...ofTriangle.keys()].filter((t) => ofTriangle[t] === face));
    const { result } = await engine.run({
      kind: 'optimize-part', surface, grid, material: { young: 2000, poisson: 0.3 }, symmetry: [],
      conditions: [
        { type: 'fixed', triangles: end(0), components: [true, true, true] },
        { type: 'force', triangles: end(1), force: [10, 0, 20], per: 'total' },
      ],
      parameters: {
        volumeFraction: 0.4, penalty: 3, epsilon: 1e-6, filterRadius: 0.75, moveLimit: 0.05, betaInterval: 10, betaMax: 128, maxIterations: 15, tolerance: 1e-5,
      },
    });
    return [...result.state.design];
  });
  expect(checksum(design)).toBe(await natively(path('fixtures/jobs/tube.json')));
});

test('the bracket under its own weight is the same here and natively', async ({ page }) => {
  test.setTimeout(180_000);
  const design = await page.evaluate(async (cellSize) => {
    const [engine, geometry] = [topo.client(), topo.client({ lazy: true, build: 'single' })];
    const opened = (await geometry.run(await topo.bracket('stl'))).result;
    const { grid } = (await geometry.run({ kind: 'plan-grid', cellSize, symmetry: [] })).result;
    const part = topo.bracketPart(opened, grid, cellSize, 20);
    const { state } = (await engine.run({ ...part, conditions: [...part.conditions, { type: 'body-force', force: [0, 0, -0.004] }] })).result;
    return [...state.design];
  }, CELL);
  expect(checksum(design)).toBe(await natively(path('fixtures/jobs/bracket-weight.json')));
});

test('the bracket as light as possible is the same here and natively', async ({ page }) => {
  test.setTimeout(180_000);
  const seen = await page.evaluate(async (cellSize) => {
    const [engine, geometry] = [topo.client(), topo.client({ lazy: true, build: 'single' })];
    const opened = (await geometry.run(await topo.bracket('stl'))).result;
    const { grid } = (await geometry.run({ kind: 'plan-grid', cellSize, symmetry: [] })).result;
    const part = topo.bracketPart(opened, grid, cellSize, 25);
    const { state, iterations } = (await engine.run({ ...part, parameters: { ...part.parameters, volumeFraction: 1, maxDisplacement: 0.1, betaInterval: 5 } })).result;
    return { design: [...state.design], finished: state.finished, last: iterations.at(-1) };
  }, CELL);
  expect(checksum(seen.design)).toBe(await natively(path('fixtures/jobs/bracket-light.json')));
  expect(seen.finished).not.toBe(1);
  expect(seen.last?.displacement).toBeGreaterThan(0);
});

test('the bracket ends with the same best design here and natively, and with the same again from a saved state', async ({ page }) => {
  test.setTimeout(180_000);
  const seen = await page.evaluate(async (cellSize) => {
    const [engine, geometry] = [topo.client(), topo.client({ lazy: true, build: 'single' })];
    const opened = (await geometry.run(await topo.bracket('stl'))).result;
    const { grid } = (await geometry.run({ kind: 'plan-grid', cellSize, symmetry: [] })).result;
    const part = topo.bracketPart(opened, grid, cellSize, 24);
    const spec = { ...part, parameters: { ...part.parameters, volumeFraction: 1, maxDisplacement: 0.1, betaInterval: 5, keepsBest: true } };
    const first = (await engine.run(spec)).result;
    const again = (await engine.run({ ...spec, from: first.state })).result;
    const same = again.density.every((x, i) => x === first.density[i]) && JSON.stringify([again.kept, again.state.kept?.iteration]) === JSON.stringify([first.kept, first.state.kept?.iteration]);
    const { displacement } = typeof first.deformation === 'object' ? first.deformation : { displacement: [] };
    const most = first.density.reduce((far, x, node) => (x < 0.5 ? far : Math.max(far, Math.hypot(...displacement.slice(3 * node, 3 * node + 3)))), 0);
    return { kept: first.kept, iterations: again.iterations.length, same, most };
  }, CELL);
  expect(seen).toMatchObject({ kept: { beta: 16 }, iterations: 0, same: true });
  // Without the nodes of the loads that lie in the void
  expect(seen.most).toBeGreaterThan(0.05);
  expect(seen.most).toBeLessThan((seen.kept?.displacement ?? NaN) + 1e-6);
  expect(seen.kept?.displacement).toBeLessThan(0.1);
  const job = JSON.parse(await readFile(path('fixtures/jobs/bracket-light.json'), 'utf8')) as { file: string; parameters: object };
  const file = join(await mkdtemp(join(tmpdir(), 'hexactine-')), 'best.json');
  await writeFile(file, JSON.stringify({ ...job, file: join(path('fixtures/jobs'), job.file), parameters: { ...job.parameters, maxIterations: 24, keepsBest: true } }));
  const { stdout } = await promisify(execFile)('cargo', ['run', '--quiet', '--profile', 'test', '--package', 'topo-cli', '--', 'optimize', file, `${file}.stl`], { cwd: path('core') });
  expect(stdout).toContain(`the result is iteration ${String(seen.kept?.number)}, the lightest that meets its limits`);
});

for (const inCases of [false, true]) test(`the bracket as light as safe ${inCases ? 'in each of two load cases ' : ''}is the same here and natively, and says where the stress may be higher`, async ({ page }) => {
  test.setTimeout(180_000);
  const seen = await page.evaluate(async ([cellSize, inCases]) => {
    const [engine, geometry] = [topo.client(), topo.client({ lazy: true, build: 'single' })];
    const opened = (await geometry.run(await topo.bracket('stl'))).result;
    const { grid } = (await geometry.run({ kind: 'plan-grid', cellSize, symmetry: [] })).result;
    const part = topo.bracketPart(opened, grid, cellSize, 25);
    const forces = part.conditions.flatMap(({ type }, i) => (type === 'force' ? [i] : []));
    const cases = inCases ? { cases: forces.map((force) => ({ weight: 1, forces: [force] })) } : {};
    const { state, iterations } = (await engine.run({ ...part, ...cases, parameters: { ...part.parameters, volumeFraction: 1, maxStress: 1, betaInterval: 5 } })).result;
    return { design: [...state.design], finished: [state.finished].flat(), last: iterations.at(-1) };
  }, [CELL, inCases] as const);
  expect(checksum(seen.design)).toBe(await natively(path(`fixtures/jobs/bracket-safe${inCases ? '-cases' : ''}.json`)));
  expect(seen.finished).toHaveLength(inCases ? 2 : 1);
  expect(seen.finished).not.toContain(1);
  expect(seen.last?.stress).toBeGreaterThan(0);
  expect(seen.last?.displacement).toBeUndefined();
});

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

test('a quarter of a symmetric mesh file gives the same design here and natively, and as the whole', async ({ page }) => {
  test.setTimeout(180_000);
  // A bar of 8 × 4 × 4, pulled along its axis
  const at = (i: number, j: number, k: number) => 1 + i + 9 * j + 45 * k;
  const nodes = [0, 1, 2, 3, 4].flatMap((k) => [0, 1, 2, 3, 4].flatMap((j) => Array.from({ length: 9 }, (_, i) => [i, j, k])));
  const cells = [0, 1, 2, 3].flatMap((k) => [0, 1, 2, 3].flatMap((j) => Array.from({ length: 8 }, (_, i) =>
    [k, k + 1].flatMap((k) => [at(i, j, k), at(i + 1, j, k), at(i + 1, j + 1, k), at(i, j + 1, k)]))));
  const lines = (rows: number[][]) => rows.map((row, i) => [i + 1, ...row].join(', ')).join('\n');
  const mesh = `*NODE\n${lines(nodes)}\n*ELEMENT, TYPE=C3D8\n${lines(cells)}\n`;
  const material = { young: 2000, poisson: 0.3 };
  const parameters = {
    volumeFraction: 0.5, penalty: 3, epsilon: 1e-6, filterRadius: 1.5, moveLimit: 0.05, betaInterval: 10, betaMax: 128, maxIterations: 15, tolerance: 1e-5,
  };
  // The plane between y and z goes through cells, so it only keeps the design symmetric.
  const symmetry = ['y', 'z', 'y=z'] as const;
  const seen = await page.evaluate(async ({ mesh, material, parameters, symmetry }) => {
    const engine = topo.client();
    const { surface, faces: { ofTriangle }, mesh: own } = (await engine.run({
      kind: 'open-file', name: 'bar.inp', bytes: new TextEncoder().encode(mesh).buffer, angle: 30,
    })).result;
    if (!own) throw new Error('there is a mesh');
    const across = (x: number) => {
      const triangle = ofTriangle.findIndex((_, t) => [0, 1, 2].every((c) => surface.points[3 * (surface.triangles[3 * t + c] ?? 0)] === x));
      return ofTriangle[triangle] ?? -1;
    };
    const [held, pulled] = [across(0), across(8)];
    const on = (face: number) => Uint32Array.from([...ofTriangle.keys()].filter((t) => ofTriangle[t] === face));
    const part = {
      kind: 'optimize-part', surface, grid: own.grid, mesh: own.cells, material, parameters,
      conditions: [
        { type: 'fixed', triangles: on(held), components: [true, true, true] },
        { type: 'force', triangles: on(pulled), force: [1, 0, 0], per: 'total' },
      ],
    } as const;
    const { found } = (await engine.run({ kind: 'find-symmetry', surface, mesh: own.cells, conditions: part.conditions })).result;
    const whole = (await engine.run(part)).result;
    const share = (await engine.run({ ...part, symmetry })).result;
    const off = share.density.reduce((most, x, i) => Math.max(most, Math.abs(x - (whole.density[i] ?? NaN))), 0);
    return { held, pulled, found, off, cells: whole.state.design.length, design: [...share.state.design], deformation: typeof share.deformation };
  }, { mesh, material, parameters, symmetry });
  const loaded = seen.found.filter((f) => f.loaded).map((f) => [f.symmetry, f.mesh]);
  expect(loaded).toEqual([['y', 'divided'], ['z', 'divided'], ['y=z', 'crossed'], ['y=-z', 'crossed'], ['turn-x', 'crossed']]);
  expect(seen).toMatchObject({ cells: 128, deformation: 'object' });
  expect(seen.design.length).toBe(32);
  expect(seen.off).toBeLessThan(1e-3);
  const folder = await mkdtemp(join(tmpdir(), 'hexactine-'));
  await writeFile(join(folder, 'bar.inp'), mesh);
  const file = join(folder, 'bar.json');
  await writeFile(file, JSON.stringify({
    file: 'bar.inp', angle: 30, material, parameters, symmetry,
    conditions: [
      { type: 'fixed', faces: [seen.held], components: [true, true, true] },
      { type: 'force', faces: [seen.pulled], force: [1, 0, 0], per: 'total' },
    ],
  }));
  expect(checksum(seen.design)).toBe(await natively(file));
});

for (const [name, layer] of [['tube', false], ['round_cantilever', false], ['round_cantilever', true]] as const) test(`a mesh along the surface of ${name}${layer ? ' in one layer' : ''} is the same here and natively, and an optimization runs on it`, async ({ page }) => {
  test.setTimeout(180_000);
  const part = path(`fixtures/geometry/${name}.stl`);
  const made = join(await mkdtemp(join(tmpdir(), 'hexactine-')), 'made.msh');
  await promisify(execFile)('cargo', ['run', '--quiet', '--profile', 'test', '--package', 'topo-cli', '--', 'mesh', part, '1.3', made, ...(layer ? ['--layer'] : [])], { cwd: path('core') });
  const seen = await page.evaluate(async ({ part, made, layer }) => {
    const [engine, geometry] = [topo.client(), topo.client({ lazy: true, build: 'single' })];
    const open = async (name: string, bytes: number[]) => (await engine.run({ kind: 'open-file', name, bytes: Uint8Array.from(bytes).buffer, angle: 30 })).result;
    const native = (await open('made.msh', made)).mesh;
    const { surface, faces, report } = await open('part.stl', part);
    const [{ result: fitted }, { result: threaded }] = [
      await geometry.run({ kind: 'open-file', name: 'part.stl', bytes: Uint8Array.from(part).buffer, angle: 30 }).then(() => geometry.run({ kind: 'fit-mesh', cellSize: 1.3, angle: 30, layer })),
      await engine.run({ kind: 'fit-mesh', cellSize: 1.3, angle: 30, layer }),
    ];
    const { grid, cells } = fitted.mesh;
    // The two flat ends across y
    const ends = [report.min, report.max].map((level) => {
      const at = (t: number) => [0, 1, 2].every((c) => Math.abs((surface.points[3 * (surface.triangles[3 * t + c] ?? 0) + 1] ?? NaN) - level[1]) < 1e-6);
      const face = [...faces.ofTriangle].find((_, t) => at(t));
      return Uint32Array.from([...fitted.liesOn.keys()].filter((t) => faces.ofTriangle[fitted.liesOn[t] ?? 0] === face));
    });
    const { result } = await engine.run({
      kind: 'optimize-part', surface: fitted.surface, grid, mesh: cells, material: { young: 2000, poisson: 0.3 },
      conditions: [
        { type: 'fixed', triangles: ends[0] ?? new Uint32Array(), components: [true, true, true] },
        { type: 'force', triangles: ends[1] ?? new Uint32Array(), force: [1, 1, 1], per: 'total' },
      ],
      parameters: { volumeFraction: 0.5, penalty: 3, epsilon: 1e-6, filterRadius: 3, moveLimit: 0.05, betaInterval: 10, betaMax: 128, maxIterations: 3, tolerance: 1e-5, bendingModes: true },
    });
    const [msh, vtu, inGrid] = [
      await engine.run({ kind: 'save-mesh', format: 'msh', mesh: cells }),
      await geometry.run({ kind: 'save-mesh', format: 'vtu', mesh: cells, ...(result.meshDensity && { density: result.meshDensity }) }),
      await engine.run({ kind: 'save-mesh', format: 'vtu', surface, grid, density: result.density }),
    ].map(({ result }) => result.bytes);
    const again = async (name: string, bytes: Uint8Array | undefined) => (await open(name, [...(bytes ?? [])])).mesh?.cells;
    // The densities come first, after the length of their list.
    const start = new TextDecoder('latin1').decode(vtu).indexOf('\n_') + 2 + 8;
    const written = new Float32Array(vtu?.slice(start, start + 4 * (cells.points.length / 3)).buffer ?? new ArrayBuffer());
    const { cells: counted, grid: planned } = (await engine.run({ kind: 'plan-grid', cellSize: 1.3, symmetry: [] })).result;
    const cubes = await again('cubes.msh', (await engine.run({ kind: 'save-mesh', format: 'msh', surface, grid: planned })).result.bytes);
    const same = (one: typeof cells | undefined) => one && [...one.points].join() === [...cells.points].join() && [...one.nodes].join() === [...cells.nodes].join();
    return {
      cells: cells.cellSizes.length, native: same(native?.cells), threaded: same(threaded.mesh.cells),
      ended: result.ended, cellsDesigned: result.state.design.length,
      saved: msh?.join() === made.join(), savedVtu: same(await again('saved.vtu', vtu)), densities: written.join() === result.meshDensity?.join(), dense: Math.max(...written) > 0.5,
      shown: (await again('grid.vtu', inGrid))?.cellSizes.length, cubes: cubes?.cellSizes.length === counted,
    };
  }, { part: [...await readFile(part)], made: [...await readFile(made)], layer });
  expect(seen.cells).toBeGreaterThan(100);
  expect(seen).toMatchObject({ native: true, threaded: true, ended: 'max-iterations', cellsDesigned: seen.cells });
  expect(seen).toMatchObject({ saved: true, savedVtu: true, densities: true, dense: true, cubes: true });
  expect(seen.shown).toBeGreaterThan(seen.cells);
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
    const { stress, displacement, effects } = deformation;
    return {
      found, effects, cells: nx * ny * nz, design: [...state.design], shown: density.length, nodes: across * (ny + 1) * (nz + 1),
      images: [compare(density), compare(stress), compare(displacement, 1, 3, 0), compare(displacement, -1, 3, 1), compare(displacement, 1, 3, 2)],
    };
  }, CELL);
  expect(seen.found).toEqual([{ symmetry: 'y', loaded: true }]);
  expect(seen.design.length).toBe(seen.cells / 2);
  expect(seen.shown).toBe(seen.nodes);
  const [holds, moved] = seen.effects ?? [];
  if (holds?.type !== 'holds' || moved?.type !== 'moved') throw new Error('one support and one load');
  [-100, 0, -20].forEach((all, axis) => {
    expect(holds.force[axis]).toBeCloseTo(all, 2);
  });
  expect(moved.displacement[0]).toBeGreaterThan(0);
  // The triangles of the pin hole are not mirrored exactly.
  expect(moved.displacement[1] / moved.displacement[0]).toBeCloseTo(0, 5);
  [100, 0, 20].forEach((all, axis) => {
    expect(moved.force[axis]).toBeCloseTo(all, 9);
  });
  expect(seen.images).toEqual(Array(5).fill({ difference: 0, isZero: false }));
  expect(checksum(seen.design)).toBe(await natively(path('fixtures/jobs/bracket-symmetric.json')));
});

test('half of a flat plate in a single layer has the same design here and natively', async ({ page }) => {
  test.setTimeout(180_000);
  const size = [60, 40, 1] as const;
  /** Two triangles on each side, 60 × 40 × 1, counterclockwise as seen from outside. */
  const triangles = [0, 1, 2].flatMap((axis) => [0, 1].flatMap((end) => {
    const corner = (a: number, b: number) => {
      const at = [0, 0, 0];
      at[axis] = end * (size[axis] ?? 0);
      at[(axis + 1) % 3] = a * (size[(axis + 1) % 3] ?? 0);
      at[(axis + 2) % 3] = b * (size[(axis + 2) % 3] ?? 0);
      return at;
    };
    const around = [corner(0, 0), corner(1, 0), corner(1, 1), corner(0, 1)];
    if (end === 0) around.reverse();
    return [[0, 1, 2], [0, 2, 3]].map((of) => of.map((n) => around[n] ?? []));
  }));
  const facets = triangles.map((of) => `facet normal 0 0 0\nouter loop\n${of.map((p) => `vertex ${p.join(' ')}`).join('\n')}\nendloop\nendfacet`);
  const stl = `solid plate\n${facets.join('\n')}\nendsolid plate\n`;
  const material = { young: 2000, poisson: 0.3 };
  const parameters = {
    volumeFraction: 0.4, penalty: 3, epsilon: 1e-6, filterRadius: 1.5, moveLimit: 0.05, betaInterval: 10, betaMax: 128, maxIterations: 20, tolerance: 1e-5,
  };
  const seen = await page.evaluate(async ({ stl, material, parameters }) => {
    const engine = topo.client();
    const { surface, faces: { ofTriangle } } = (await engine.run({ kind: 'open-file', name: 'plate.stl', bytes: new TextEncoder().encode(stl).buffer, angle: 30 })).result;
    const { grid } = (await engine.run({ kind: 'plan-grid', cellSize: 1, symmetry: ['y'] })).result;
    const faceAt = (axis: number, x: number) => {
      const triangle = ofTriangle.findIndex((_, t) => [0, 1, 2].every((c) => surface.points[3 * (surface.triangles[3 * t + c] ?? 0) + axis] === x));
      return ofTriangle[triangle] ?? -1;
    };
    const [held, pulled, flat] = [faceAt(0, 0), faceAt(0, 60), [faceAt(2, 0), faceAt(2, 1)]];
    const on = (faces: number[]) => Uint32Array.from([...ofTriangle.keys()].filter((t) => faces.includes(ofTriangle[t] ?? -1)));
    const { result } = await engine.run({
      kind: 'optimize-part', surface, grid, material, parameters, symmetry: ['y'],
      conditions: [
        { type: 'fixed', triangles: on([held]), components: [true, true, true] },
        { type: 'fixed', triangles: on(flat), components: [false, false, true] },
        { type: 'force', triangles: on([pulled]), force: [0, 10, 0], per: 'total' },
      ],
    });
    return { cells: [...grid.cells], held, pulled, flat, design: [...result.state.design] };
  }, { stl, material, parameters });
  expect(seen.cells).toEqual([60, 40, 1]);
  // The mirroring reverses the force.
  expect(seen.design.length).toBe(60 * 20);
  const folder = await mkdtemp(join(tmpdir(), 'hexactine-'));
  await writeFile(join(folder, 'plate.stl'), stl);
  await writeFile(join(folder, 'plate.json'), JSON.stringify({
    file: 'plate.stl', angle: 30, cellSize: 1, material, parameters, symmetry: ['y'],
    conditions: [
      { type: 'fixed', faces: [seen.held], components: [true, true, true] },
      { type: 'fixed', faces: seen.flat, components: [false, false, true] },
      { type: 'force', faces: [seen.pulled], force: [0, 10, 0], per: 'total' },
    ],
  }));
  expect(checksum(seen.design)).toBe(await natively(join(folder, 'plate.json')));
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

test('small cells near the material only give the same design here and natively, and after a stop', async ({ page }) => {
  test.setTimeout(180_000);
  const seen = await page.evaluate(async (cellSize) => {
    const [engine, geometry] = [topo.client(), topo.client({ lazy: true, build: 'single' })];
    const opened = (await geometry.run(await topo.bracket('stl'))).result;
    const { grid } = (await geometry.run({ kind: 'plan-grid', cellSize, symmetry: [], continuation: true })).result;
    const spec = topo.bracketPart(opened, grid, cellSize, 24);
    const part = { ...spec, parameters: { ...spec.parameters, volumeFraction: 0.25 }, continuation: { coarseIterations: 10, nearMaterial: 5 } };
    const { state: whole } = (await engine.run(part)).result;
    const { state: first } = (await engine.run({ ...part, parameters: { ...part.parameters, maxIterations: 22 } })).result;
    const { state: rest } = (await engine.run({ ...part, from: first })).result;
    return { at: whole.iterations, whole: [...whole.design], rest: [...rest.design] };
  }, CELL);
  expect(seen.at).toBe(24);
  const empty = (design: readonly number[]) => design.map((x) => x === 0);
  expect(empty(seen.rest)).toEqual(empty(seen.whole));
  expect(Math.max(...seen.rest.map((x, i) => Math.abs(x - (seen.whole[i] ?? NaN))))).toBeLessThan(1e-3);
  expect(checksum(seen.whole)).toBe(await natively(path('fixtures/jobs/bracket-near-material.json')));
});

test('a result calculated once more is the same with one and with several threads', async ({ page }) => {
  test.setTimeout(180_000);
  const seen = await page.evaluate(async () => {
    const [engine, single] = [topo.client(), topo.client({ lazy: true, build: 'single' })];
    const opened = (await engine.run(await topo.bracket('stl'))).result;
    const { grid } = (await engine.run({ kind: 'plan-grid', cellSize: 4, symmetry: [] })).result;
    const { surface, material, conditions } = topo.bracketPart(opened, grid, 4, 1);
    const none = new Uint32Array();
    const spec = {
      kind: 'recalculate', surface, grid, material, conditions, cellSize: 4, level: 0.5, deviation: 0.1, held: none, loaded: none, moved: [],
      density: new Float32Array(grid.cells.reduce((n, c) => n * (c + 1), 1)).fill(1),
    } as const;
    const fractions: number[] = [];
    const [one, other] = [(await engine.run(spec, { onProgress: ({ fraction }) => fractions.push(fraction) })).result, (await single.run(spec)).result];
    const { cells, stress, displacement } = one.mesh;
    const { bytes } = (await single.run({ kind: 'save-mesh', format: 'vtu', mesh: cells, stress, displacement })).result;
    const header = new TextDecoder('latin1').decode(bytes.subarray(0, 1000));
    const start = header.indexOf('\n_') + 2 + 8;
    const written = new Float32Array(bytes.slice(start, start + 4 * stress.length).buffer);
    const again = (await single.run({ kind: 'open-file', name: 'refined.vtu', bytes: bytes.slice().buffer, angle: 30 })).result;
    const saved = {
      cells: cells.cellSizes.length, nodes: stress.length === cells.points.length / 3 && displacement.length === cells.points.length,
      sameMesh: again.mesh?.cells.points.join() === cells.points.join() && again.mesh.cells.nodes.join() === cells.nodes.join(),
      sameSurface: one.surface.points.every((x, i) => x === cells.points[3 * (cells.nodeOfPoint[Math.floor(i / 3)] ?? NaN) + (i % 3)]),
      sameStress: written.join() === stress.join(), names: [...header.matchAll(/Float32" Name="([^"]+)"/g)].map(([, name]) => name),
    };
    const plain = ({ stress, displacement, values, larger }: typeof one) => ({ stress: [...stress], displacement: [...displacement], values, larger: larger && { ...larger, stress: [...larger.stress] } });
    return { one: plain(one), other: plain(other), fractions, saved };
  });
  expect(seen.one.values.effects.map((e) => e.type)).toEqual(['holds', 'holds', 'moved', 'moved', 'holds', 'holds', 'none', 'none']);
  expect(seen.one.larger).not.toBeNull();
  expect(seen.fractions.length).toBeGreaterThan(2);
  expect(seen.other).toEqual(seen.one);
  expect(seen.saved).toEqual({ cells: seen.one.values.cells, nodes: true, sameMesh: true, sameSurface: true, sameStress: true, names: ['von Mises stress', 'displacement'] });
});

test('an optimizer outside gets what the one in the core works with, and each load as if it were alone', async ({ page }) => {
  test.setTimeout(180_000);
  const seen = await page.evaluate(async (cellSize) => {
    const [engine, geometry] = [topo.client(), topo.client({ lazy: true, build: 'single' })];
    const opened = (await geometry.run(await topo.bracket())).result;
    const { grid } = (await geometry.run({ kind: 'plan-grid', cellSize, symmetry: ['y'] })).result;
    // Halved, and without a bolt, whose contact would be found anew
    const inside = topo.bracketPart(opened, grid, cellSize, 19, true);
    const { density, deformation, iterations } = (await engine.run(inside)).result;
    const { state: { design } } = (await engine.run({ ...inside, parameters: { ...inside.parameters, maxIterations: 18 } })).result;
    const place = async (conditions: typeof inside.conditions, loads?: number[][], symmetry = inside.symmetry ?? []) => {
      const { penalty, epsilon, filterRadius } = inside.parameters;
      return (await engine.run({ ...inside, kind: 'analyze-part', conditions, symmetry, ...(loads && { loads }), parameters: { penalty, epsilon, filterRadius } })).result.zones;
    };
    const evaluate = async (of: Float64Array, beta = 2) => (await engine.run({ kind: 'evaluate', design: of.slice(), beta })).result;
    const farthest = (a: ArrayLike<number>, b: ArrayLike<number>) => Array.from(a).reduce((most, x, i) => Math.max(most, Math.abs(x - (b[i] ?? NaN))), a.length === b.length ? 0 : NaN);
    const most = (a: ArrayLike<number>) => Array.from(a).reduce((most, x) => Math.max(most, Math.abs(x)), 0);

    const zones = await place(inside.conditions);
    const same = await evaluate(design);
    const { loads: [moved] } = (await engine.run({ kind: 'deform' })).result;
    if (typeof moved !== 'object' || typeof deformation !== 'object') throw new Error('the part carries its load');

    // With a bolt, which touches other places under the second load
    const { conditions } = topo.bracketPart(opened, grid, cellSize, 1);
    const [first, second] = [2, 3];
    const others = conditions.filter((_, i) => i !== first && i !== second);
    const full = new Float64Array((await place(conditions, [[first], [second]], [])).length).fill(0.6);
    const both = await evaluate(full);
    const forces = (await engine.run({ kind: 'deform' })).result.loads.map((d) => (typeof d === 'object' ? d.effects?.map((e) => e.type === 'moved' && most(e.force) > 0) : []));
    const alone: Awaited<ReturnType<typeof evaluate>>['loads'][number][] = [];
    for (const n of [first, second]) {
      const one = conditions[n];
      if (!one) throw new Error('there is a force');
      await place([...others, one], undefined, []);
      alone.push(...(await evaluate(full)).loads);
    }
    const found = (await geometry.run({ kind: 'find-symmetry', surface: inside.surface, conditions, loads: [[first], [second]] })).result.found;
    return {
      cells: [zones.length, design.length], last: iterations.at(-1), compliance: same.loads[0]?.compliance, volume: same.volume, shown: farthest(same.density, density),
      moved: [moved.effects?.length, deformation.effects?.length],
      pairs: both.loads.map((l, i) => [l.compliance, alone[i]?.compliance ?? NaN, farthest(l.complianceDerivative, alone[i]?.complianceDerivative ?? []) / most(l.complianceDerivative)]),
      forces, found: found.map((f) => f.symmetry),
    };
  }, CELL);
  expect(seen.cells[0]).toBe(seen.cells[1]);
  expect(Math.abs((seen.compliance ?? NaN) / (seen.last?.compliance ?? NaN) - 1)).toBeLessThan(1e-6);
  // The filter starts from another vector.
  expect(seen.volume).toBeCloseTo(seen.last?.volume ?? NaN, 9);
  expect(seen.shown).toBeLessThan(1e-6);
  expect(seen.moved).toEqual([2, 2]);
  for (const [both = NaN, alone = NaN, change] of seen.pairs) {
    expect(Math.abs(both / alone - 1)).toBeLessThan(1e-5);
    expect(change).toBeLessThan(1e-4);
  }
  const only = (n: number) => Array.from({ length: 8 }, (_, i) => i === n);
  expect(seen.forces).toEqual([only(2), only(3)]);
  expect(seen.found).toContain('y');
});

test('a finished part moves under forces at its nodes', async ({ page }) => {
  test.setTimeout(180_000);
  const seen = await page.evaluate(async (cellSize) => {
    const [engine, geometry] = [topo.client(), topo.client({ lazy: true, build: 'single' })];
    const opened = (await geometry.run(await topo.bracket())).result;
    const { grid } = (await geometry.run({ kind: 'plan-grid', cellSize, symmetry: ['y'] })).result;
    const part = topo.bracketPart(opened, grid, cellSize, 25);
    const { density } = (await engine.run(part)).result;
    const { surface, conditions, parameters: { penalty, epsilon, filterRadius } } = part;
    const on = (type: string) => Uint32Array.from(conditions.flatMap((c) => (c.type === type && 'triangles' in c ? [...c.triangles] : [])));
    const saved = (await geometry.run({
      kind: 'save-result', format: 'stl', surface, grid, density, level: 0.5, deviation: 0, held: Uint32Array.from([...on('fixed'), ...on('bolt')]), loaded: on('force'), moved: [],
    })).result;
    await engine.run({ kind: 'analyze-part', surface, grid, conditions, material: part.material, parameters: { penalty, epsilon, filterRadius } });
    const { volumes, filled, loads } = (await engine.run({ kind: 'place-density', density, level: 0.5 })).result;
    const pull = (way: readonly number[]) => Float32Array.from({ length: 3 * volumes.length }, (_, i) => (volumes[Math.floor(i / 3)] ?? NaN) * (way[i % 3] ?? NaN));
    const ways = [[1, 0, 0], [0, 1, 0], [0, 0.5, 2]] as const;
    const { displacements } = (await engine.run({ kind: 'displace', forces: ways.map((way) => pull(way)) })).result;
    const work = ways.map((way) => displacements.map((u) => (typeof u === 'object' ? pull(way).reduce((sum, f, i) => sum + f * (u[i] ?? NaN), 0) : NaN)));
    // One of the forces acts beside what the design left there.
    const under = Float32Array.from(density, (x, i) => ([0, 1, 2].some((c) => loads[0]?.[3 * i + c]) ? 1 : x));
    await engine.run({ kind: 'place-density', density: under, level: 0.5 });
    const { displacements: [moved] } = (await engine.run({ kind: 'displace', forces: loads.map((f) => f.slice()) })).result;
    const own = loads.map((f) => [0, 1, 2].map((c) => f.reduce((sum, x, i) => (i % 3 === c ? sum + x : sum), 0)));
    const sum = (values: Float32Array) => values.reduce((a, b) => a + b, 0);
    const { ofTriangle, areas } = opened.faces;
    const given = conditions.flatMap((c) => (c.type === 'force' ? [c.force.map((f) => f * (c.per === 'area' ? (areas[ofTriangle[c.triangles[0] ?? -1] ?? -1] ?? NaN) : 1))] : []));
    return { volume: sum(volumes), inCells: (sum(filled) / 8) * grid.size[0] * grid.size[1] * grid.size[2], eighths: filled.length / 8, cells: grid.cells, saved: saved.volume, work, own, given, moved: typeof moved === 'object' };
  }, CELL);
  expect(Math.abs(seen.volume / seen.saved - 1)).toBeLessThan(0.01);
  expect(Math.abs(seen.inCells / seen.volume - 1)).toBeLessThan(1e-5);
  expect(seen.eighths).toBe(seen.cells[0] * seen.cells[1] * seen.cells[2]);
  // The forces at the nodes are those of the conditions, and the part carries them.
  expect(seen.own).toHaveLength(1);
  [0, 1, 2].forEach((c) => { expect(seen.own[0]?.[c]).toBeCloseTo(seen.given.reduce((sum, force) => sum + (force[c] ?? NaN), 0), 2); });
  expect(seen.moved).toBe(true);
  // Each force does the same work along the movement by the other as the other way round.
  for (const [i, row] of seen.work.entries()) {
    for (const [j, work] of row.entries()) {
      expect(row[i]).toBeGreaterThan(0);
      expect(Math.abs(work - (seen.work[j]?.[i] ?? NaN))).toBeLessThan(1e-5 * (row[i] ?? NaN));
    }
  }
});

test('a design moves under forces at its nodes, and the derivative is that of the compliance', async ({ page }) => {
  const seen = await page.evaluate(async (cellSize) => {
    const [engine, geometry] = [topo.client(), topo.client({ lazy: true, build: 'single' })];
    const opened = (await geometry.run(await topo.bracket())).result;
    const { grid } = (await geometry.run({ kind: 'plan-grid', cellSize, symmetry: [] })).result;
    const { surface, conditions, material, parameters: { penalty, epsilon, filterRadius } } = topo.bracketPart(opened, grid, cellSize, 1);
    const part = { kind: 'analyze-part', surface, grid, conditions: conditions.filter(({ type }) => type !== 'bolt'), material, parameters: { penalty, epsilon, filterRadius } } as const;
    const { zones } = (await engine.run(part)).result;
    const [force = new Float32Array()] = (await engine.run({ kind: 'place-density', density: new Float32Array((grid.cells[0] + 1) * (grid.cells[1] + 1) * (grid.cells[2] + 1)).fill(1), level: 0.5 })).result.loads;
    const { loads: [own], density } = (await engine.run({ kind: 'evaluate', design: Float64Array.from(zones, (_, i) => 0.5 + 0.3 * Math.sin(i)), beta: 2 })).result;
    const { displacements: [u] } = (await engine.run({ kind: 'displace', forces: [force.slice()] })).result;
    if (typeof u !== 'object' || !own) throw new Error('the design did not move');
    const work = force.reduce((sum, f, i) => sum + f * (u[i] ?? NaN), 0);
    const { derivative } = (await engine.run({ kind: 'differentiate', displacements: [u], weights: [-1], byDensity: new Float32Array(density.length) })).result;
    const largest = own.complianceDerivative.reduce((most, x) => Math.max(most, Math.abs(x)), 0);
    return { work: work / own.compliance, off: derivative.reduce((most, x, i) => Math.max(most, Math.abs(x - (own.complianceDerivative[i] ?? NaN))), 0) / largest };
  }, CELL);
  expect(Math.abs(seen.work - 1)).toBeLessThan(1e-5);
  expect(seen.off).toBeLessThan(1e-4);
});

test('both halves of a finished part move as the whole does', async ({ page }) => {
  const off = await page.evaluate(async () => {
    const engine = topo.client();
    const grid = { cells: [16, 8, 4], size: [2.5, 2.5, 2.5], origin: [0, 0, 0] } as const;
    // A box: corner n lies at the far end along x, y and z where its bits 1, 2 and 4 are set.
    const surface = {
      points: Float64Array.from({ length: 24 }, (_, i) => ((Math.floor(i / 3) >> (i % 3)) & 1 ? ([40, 20, 10][i % 3] ?? NaN) : 0)),
      triangles: Uint32Array.from([0, 4, 6, 0, 6, 2, 1, 3, 7, 1, 7, 5, 0, 1, 5, 0, 5, 4, 2, 6, 7, 2, 7, 3, 0, 2, 3, 0, 3, 1, 4, 5, 7, 4, 7, 6]),
    };
    const conditions = [{ type: 'fixed' as const, triangles: Uint32Array.of(0, 1), components: [true, true, true] as const }, { type: 'force' as const, triangles: Uint32Array.of(2, 3), force: [0, 0, 1] as const, per: 'total' as const }];
    const [nx, ny, nz] = [17, 9, 5] as const;
    const middle = (ny - 1) / 2;
    /** Pulls the corner with the smallest y at the end up and aside; the half also has it alone. */
    const movedBy = async (side: 'kept' | 'reversed' | null) => {
      const rows = side ? middle + 1 : ny;
      await engine.run({ kind: 'analyze-part', surface, grid, conditions, half: [null, side, null], material: { young: 1000, poisson: 0.3 }, parameters: { penalty: 3, epsilon: 1e-6, filterRadius: 4 } });
      await engine.run({ kind: 'place-density', density: new Float32Array(nx * rows * nz).fill(1), level: 0.5 });
      const force = new Float32Array(3 * nx * rows * nz);
      force.set(side ? [0, 0.5, 0.5] : [0, 1, 1], 3 * (nx - 1));
      const { displacements: [u] } = (await engine.run({ kind: 'displace', forces: [force] })).result;
      return (node: readonly [number, number, number], c: number) => (typeof u === 'object' ? (u[3 * (node[0] + nx * (node[1] + rows * node[2])) + c] ?? NaN) : NaN);
    };
    const [whole, kept, reversed] = [await movedBy(null), await movedBy('kept'), await movedBy('reversed')];
    let [most, apart] = [0, 0];
    for (let k = 0; k < nz; k++) for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) for (let c = 0; c < 3; c++) {
      const beyond = j > middle;
      const from = [i, beyond ? ny - 1 - j : j, k] as const;
      const mirrored = beyond && c === 1 ? -1 : 1;
      const sum = mirrored * (kept(from, c) + (beyond ? -1 : 1) * reversed(from, c));
      [most, apart] = [Math.max(most, Math.abs(whole([i, j, k], c))), Math.max(apart, Math.abs(sum - whole([i, j, k], c)))];
    }
    return apart / most;
  });
  expect(off).toBeLessThan(1e-4);
});
