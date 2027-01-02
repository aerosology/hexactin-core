/** Reading and designing struts, from message to WebAssembly and back, and on the command line. */
import { execFile, execFileSync } from 'node:child_process';
import { mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { promisify } from 'node:util';
import { afterAll, beforeAll, beforeEach, expect, it, vi } from 'vitest';
import { shownFrom, type FaceCondition, type JobKind, type JobResult, type JobSpec, type Vec3 } from '../../interface/protocol';
import type { DesignStrutsSpec } from '../../interface/struts';
import * as api from '../src/wasm/single/topo_wasm';
import { bottom, box, conditions, onFaces, pointsOf, stl, top } from './support/box-job';
import { startEngine } from './support/start-engine';

vi.setConfig({ testTimeout: 180_000, hookTimeout: 300_000 }); // builds the command line if it is not there yet
vi.mock('occt-wasm/dist/occt-wasm.wasm?url', () => ({ default: `${process.cwd()}/../node_modules/occt-wasm/dist/occt-wasm.wasm` }));
vi.mock('manifold-3d/manifold.wasm?url', () => ({ default: `${process.cwd()}/../node_modules/manifold-3d/manifold.wasm` }));

const CORE = fileURLToPath(new URL('../../core', import.meta.url));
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
  if (!made.shape) throw new Error('the zones are boxes and flat faces');
  const step = await run({
    kind: 'save-result', format: 'step', surface, grid, density, level, deviation: Math.min(...made.struts.diameters) / 30, held, loaded, moved: [],
    around: made.around, struts: made.struts, shape: made.shape,
  });
  expect(step).toMatchObject({ smooth: true, bodies: 1, joined: true });
  expect(new TextDecoder().decode(step.bytes).match(/CYLINDRICAL_SURFACE/g)?.length).toBeGreaterThanOrEqual(made.struts.diameters.length);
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
