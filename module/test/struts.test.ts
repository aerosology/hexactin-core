/** Reading and designing struts, from message to WebAssembly and back, and on the command line. */
import { execFile, execFileSync } from 'node:child_process';
import { mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { promisify } from 'node:util';
import { afterAll, beforeAll, beforeEach, expect, it, vi } from 'vitest';
import { shownFrom, type FaceCondition, type JobKind, type JobResult, type JobSpec, type Surface, type Vec3 } from '../../interface/protocol';
import type { DesignStrutsSpec } from '../../interface/struts';
import * as api from '../src/wasm/single/topo_wasm';
import { startEngine } from './support/start-engine';

vi.setConfig({ testTimeout: 180_000, hookTimeout: 300_000 }); // builds the command line if it is not there yet
vi.mock('manifold-3d/manifold.wasm?url', () => ({ default: `${process.cwd()}/../node_modules/manifold-3d/manifold.wasm` }));

const CORE = fileURLToPath(new URL('../../core', import.meta.url));
const SIZE: Vec3 = [40, 40, 60];

/** Binary */
function stl({ points, triangles }: Surface): Uint8Array {
  const bytes = new DataView(new ArrayBuffer(84 + (50 * triangles.length) / 3));
  bytes.setUint32(80, triangles.length / 3, true);
  triangles.forEach((point, i) => {
    for (let d = 0; d < 3; d++) bytes.setFloat32(84 + 50 * Math.floor(i / 3) + 12 * (1 + (i % 3)) + 4 * d, points[3 * point + d] ?? NaN, true);
  });
  return new Uint8Array(bytes.buffer);
}

/** The command line writes neither a name nor normals. */
function pointsOf(bytes: Uint8Array): string {
  const count = (bytes.length - 84) / 50;
  return Array.from({ length: count }, (_, i) => Buffer.from(bytes.slice(96 + 50 * i, 132 + 50 * i)).toString('hex')).join('\n');
}

const box: Surface = {
  points: Float64Array.from({ length: 24 }, (_, i) => ((Math.floor(i / 3) >> (i % 3)) & 1) * (SIZE[i % 3] ?? NaN)),
  triangles: Uint32Array.from([[0, 2, 3, 1], [4, 5, 7, 6], [0, 1, 5, 4], [2, 6, 7, 3], [0, 4, 6, 2], [1, 3, 7, 5]].flatMap(([a = 0, b = 0, c = 0, d = 0]) => [a, b, c, a, c, d])),
};
const [bottom, top] = [{ faces: [0], triangles: Uint32Array.of(0, 1) }, { faces: [1], triangles: Uint32Array.of(2, 3) }];
const conditions = [
  ...[[6, 6], [34, 6], [6, 34], [34, 34]].map(([x = 0, y = 0]) => ({ type: 'fixed', ...bottom, components: [true, true, true], within: { center: [x, y, 0], radius: 4 } })),
  ...[[0, 0, -100], [10, 0, 0]].map((force) => ({ type: 'force', ...top, force, per: 'total', within: { center: [20, 20, 60], radius: 4 } })),
];
const parameters = { volumeFraction: 0.04, penalty: 3, epsilon: 1e-6, filterRadius: 3, moveLimit: 0.1, betaInterval: 10, betaMax: 32, maxIterations: 60, tolerance: 1e-3 };
const material = { young: 2000, poisson: 0.3 };
const loads = [{ forces: [4], weight: 1 }, { forces: [5], weight: 1 }];
const limits = { thickness: 2, maxStress: 10, buckling: 2 };

let folder: string;
let memory: WebAssembly.Memory;
let engine: Awaited<ReturnType<typeof startEngine>>;
beforeAll(() => {
  folder = mkdtempSync(join(tmpdir(), 'hexactine-struts-'));
  execFileSync('cargo', ['build', '--quiet', '--profile', 'test', '--package', 'topo-cli'], { cwd: CORE });
  ({ memory } = api.initSync({ module: readFileSync(new URL('../src/wasm/single/topo_wasm_bg.wasm', import.meta.url)) }));
});
beforeEach(async () => {
  engine = await startEngine({ api, memory, build: 'single', threads: 1, cancelWord: null });
});
afterAll(() => {
  rmSync(folder, { recursive: true });
});

let id = 0;
async function run<K extends JobKind>(spec: JobSpec<K> & { readonly kind: K }): Promise<JobResult<K>> {
  engine.whilePausing(() => {
    engine.send({ type: 'density-read', id });
  });
  const end = await engine.finish(++id, { type: 'start', id, spec });
  if (end?.type !== 'done') throw new Error(JSON.stringify(end));
  return end.result;
}

async function optimized(): Promise<Omit<DesignStrutsSpec, 'kind' | 'search'>> {
  const own = conditions.map(({ type, triangles, ...rest }) => ({ type, triangles, ...rest })) as unknown as FaceCondition[];
  const { surface } = await run({ kind: 'open-file', name: 'box.stl', bytes: new Uint8Array(stl(box)).buffer, angle: 30 });
  const { grid } = await run({ kind: 'plan-grid', cellSize: 2, symmetry: [] });
  const { density } = await run({ kind: 'optimize-part', surface, grid, material, conditions: own, symmetry: [], parameters, cases: loads, mirrorEach: true });
  return { surface, grid, material, conditions: own, loads: loads.map(({ forces }) => forces), density, level: shownFrom(density), held: bottom.triangles, loaded: top.triangles, ...limits };
}

it('makes the same part of struts as the command line, and saves it', async () => {
  const [job, result, rebuilt] = ['job.json', 'result.stl', 'struts.stl'].map((name) => join(folder, name)) as [string, string, string];
  writeFileSync(join(folder, 'box.stl'), stl(box));
  const onFaces = conditions.map((condition) => ({ ...condition, triangles: undefined }));
  writeFileSync(job, JSON.stringify({ file: 'box.stl', angle: 30, cellSize: 2, material, conditions: onFaces, parameters, cases: loads, struts: { ...limits, search: false } }));
  const natively = promisify(execFile)(join(CORE, 'target/debug/hexactine'), ['optimize', job, result, '--struts', rebuilt, '--threads', '2']);

  const spec = await optimized();
  const read = await run({ ...spec, kind: 'read-struts' });
  expect(read.suitable).toBe(true);
  expect(read.covered).toBeGreaterThan(0.9);
  const { joints, ends, diameters, images } = read.struts;
  expect(joints.length).toBeGreaterThanOrEqual(15);
  expect(ends.length).toBe(2 * diameters.length);
  // Each load on its own permits both planes of symmetry.
  expect(Math.max(...[...new Set(images)].map((image) => images.filter((other) => other === image).length))).toBe(4);

  const made = await run({ ...spec, kind: 'design-struts', search: false });
  await natively;
  expect(made.holds).toEqual({ stress: true, buckling: true, space: true });
  expect(made.highest).toBeLessThanOrEqual(limits.maxStress);
  expect(made.buckling).toBeCloseTo(2, 2);
  expect(made.stress).toHaveLength(made.surface.points.length / 3);

  const { surface, grid, density, level, held, loaded } = spec;
  const saved = await run({ kind: 'save-result', format: 'stl', surface, grid, density, level, deviation: 0.025 * Math.min(...made.struts.diameters), held, loaded, moved: [], around: made.around });
  expect(pointsOf(saved.bytes) === pointsOf(readFileSync(rebuilt))).toBe(true);
});

it('takes the struts of the page instead of those of the result', async () => {
  const spec = await optimized();
  const { struts } = await run({ ...spec, kind: 'read-struts' });
  const first = struts.joints.length / 3;
  const at = (joint = 0): Vec3 => [0, 1, 2].map((d) => struts.joints[3 * joint + d] ?? NaN) as unknown as Vec3;
  const legs = Array.from(struts.diameters, (_, i) => [at(struts.ends[2 * i]), at(struts.ends[2 * i + 1])] as const).filter((ends) => ends.some((p) => p[2] < 5));
  const halfway = legs.map(([p, q]) => p.map((x, d) => (x + (q[d] ?? NaN)) / 2));
  // Around the middle of the box
  const ring = halfway.sort((p, q) => Math.atan2((p[1] ?? 0) - 20, (p[0] ?? 0) - 20) - Math.atan2((q[1] ?? 0) - 20, (q[0] ?? 0) - 20));
  expect(ring).toHaveLength(4);
  const drawn = {
    joints: Float64Array.of(...struts.joints, ...ring.flat()),
    ends: Uint32Array.of(...struts.ends, ...ring.flatMap((_, i) => [first + i, first + ((i + 1) % 4)])),
    diameters: Float64Array.of(...struts.diameters, ...ring.map(() => 2)),
    added: Uint8Array.of(...struts.added, ...ring.map(() => 1)),
  };
  const made = await run({ ...spec, kind: 'design-struts', search: false, struts: drawn });
  // Each passes through a plane of symmetry and consists of two halves.
  expect(made.struts.added.filter((added) => added === 1)).toHaveLength(8);
  const loose = { joints: Float64Array.of(0, 0, 0, 1, 1, 1), ends: Uint32Array.of(0, 1), diameters: Float64Array.of(1), added: Uint8Array.of(1) };
  await expect(run({ ...spec, kind: 'design-struts', search: false, struts: loose })).rejects.toThrow('bad-input');
});

it('ends the search with a stop, and has a part', async () => {
  const spec = await optimized();
  let stopped = false;
  engine.whilePausing(() => {
    const searching = engine.messages.some((m) => m.type === 'progress' && m.id === id && 'stage' in m.progress && m.progress.stage === 'search' && m.progress.fraction > 0.1);
    if (searching && !stopped) {
      stopped = true;
      engine.send({ type: 'stop', id });
    }
  });
  const end = await engine.finish(++id, { type: 'start', id, spec: { ...spec, kind: 'design-struts', search: true } });
  if (end?.type !== 'done' || end.result.kind !== 'design-struts') throw new Error(JSON.stringify(end));
  expect(stopped).toBe(true);
  const searched = engine.messages.flatMap((m) => (m.type === 'progress' && m.id === id && 'stage' in m.progress && m.progress.stage === 'search' ? [m.progress.fraction] : []));
  expect(searched.filter((fraction) => fraction > 0.3 && fraction < 1)).toEqual([]);
  expect(end.result.volume).toBeGreaterThan(0);
});
