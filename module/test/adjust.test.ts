/** Moving the surface of a result to its limits, from message to WebAssembly and back, and on the command line. */
import { execFile, execFileSync } from 'node:child_process';
import { mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { promisify } from 'node:util';
import { afterAll, beforeAll, beforeEach, expect, it, vi } from 'vitest';
import { shownFrom, type FaceCondition, type JobKind, type JobResult, type JobSpec, type Vec3 } from '../../interface/protocol';
import type { AdjustSurfaceSpec } from '../../interface/adjust';
import * as api from '../src/wasm/single/topo_wasm';
import { bottom, box, conditions, onFaces, pointsOf, stl, top } from './support/box-job';
import { startEngine } from './support/start-engine';

vi.setConfig({ testTimeout: 180_000, hookTimeout: 300_000 }); // builds the command line if it is not there yet
vi.mock('manifold-3d/manifold.wasm?url', () => ({ default: `${process.cwd()}/../node_modules/manifold-3d/manifold.wasm` }));

const CORE = fileURLToPath(new URL('../../core', import.meta.url));
const parameters = { volumeFraction: 0.08, penalty: 3, epsilon: 1e-6, filterRadius: 3, moveLimit: 0.1, betaInterval: 10, betaMax: 32, maxIterations: 40, tolerance: 1e-3 };
const material = { young: 2000, poisson: 0.3 };
const loads = [{ forces: [4], weight: 1 }, { forces: [5], weight: 1 }];
const mass = { mass: 1e-4, at: [20, 20, 65] as Vec3 };
const massDensity = 1e-9;

let folder: string;
let memory: WebAssembly.Memory;
let engine: Awaited<ReturnType<typeof startEngine>>;
beforeAll(() => {
  folder = mkdtempSync(join(tmpdir(), 'hexactine-adjust-'));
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
async function run<K extends JobKind>(spec: JobSpec<K> & { readonly kind: K }, whilePausing?: () => void): Promise<JobResult<K>> {
  engine.whilePausing(() => {
    engine.send({ type: 'density-read', id });
    whilePausing?.();
  });
  const end = await engine.finish(++id, { type: 'start', id, spec });
  if (end?.type !== 'done') throw new Error(JSON.stringify(end));
  return end.result;
}

async function optimized(): Promise<Omit<AdjustSurfaceSpec, 'thickness'>> {
  const own = conditions as unknown as FaceCondition[];
  const { surface } = await run({ kind: 'open-file', name: 'box.stl', bytes: new Uint8Array(stl(box)).buffer, angle: 30 });
  const { grid } = await run({ kind: 'plan-grid', cellSize: 2, symmetry: [] });
  const { density } = await run({ kind: 'optimize-part', surface, grid, material, conditions: own, symmetry: [], parameters, cases: loads, mirrorEach: true });
  return {
    kind: 'adjust-surface', surface, grid, material, conditions: own, loads: loads.map(({ forces }) => forces), density, level: shownFrom(density), deviation: 0.05,
    held: bottom.triangles, loaded: top.triangles, cellSize: 2, reach: parameters.filterRadius,
  };
}

it('makes the same part as the command line, and saves it', async () => {
  const [job, result, adjusted] = ['job.json', 'result.stl', 'adjusted.stl'].map((name) => join(folder, name)) as [string, string, string];
  const within = { center: [20, 20, 60] as Vec3, radius: 4 };
  const limits = { thickness: 1, maxStress: 20, leastFrequency: 150 };
  writeFileSync(join(folder, 'box.stl'), stl(box));
  writeFileSync(job, JSON.stringify({
    file: 'box.stl', angle: 30, cellSize: 2, material, conditions: onFaces, parameters, cases: loads, adjust: { ...limits, massDensity, masses: [{ ...mass, faces: top.faces, within }] },
  }));
  const natively = promisify(execFile)(join(CORE, 'target/debug/hexactine'), ['optimize', job, result, '--adjust', adjusted, '--threads', '2']);

  const spec = await optimized();
  const vibration = { massDensity, masses: [{ ...mass, triangles: top.triangles, within }], leastFrequency: limits.leastFrequency };
  const made = await run({ ...spec, thickness: limits.thickness, maxStress: limits.maxStress, vibration });
  await natively;
  expect(made.holds).toBe(true);
  expect(made.shift).not.toBe(0);
  expect(made.after.stress).toBeLessThanOrEqual(limits.maxStress);
  expect(made.after.frequency).toBeGreaterThanOrEqual(limits.leastFrequency);
  expect(made.stress).toHaveLength(made.surface.points.length / 3);
  expect(made.displacement).toHaveLength(made.surface.points.length);
  const ways = Array.from({ length: made.ways.length / 3 }, (_, i) => Math.hypot(...made.ways.subarray(3 * i, 3 * i + 3)));
  expect(ways).toHaveLength(made.stress.length);
  expect(ways.toSorted((a, b) => a - b)[ways.length >> 1]).toBeCloseTo(Math.abs(made.shift), 1);

  const { surface, grid, density, level, held, loaded } = spec;
  // The deviation of the command line, in cells of half the size
  const saved = await run({ kind: 'save-result', format: 'stl', surface, grid, density, level, deviation: 0.025, held, loaded, moved: [], around: made.around });
  expect(pointsOf(saved.bytes) === pointsOf(readFileSync(adjusted))).toBe(true);
});

it('ends with the best part so far after a stop, and refuses a job without a limit', async () => {
  const spec = await optimized();
  let stopped = false;
  const made = await run({ ...spec, thickness: 0, maxDisplacement: 1e-3 }, () => {
    const isSecond = engine.messages.some((m) => m.type === 'progress' && m.id === id && 'round' in m.progress && m.progress.round === 2);
    if (isSecond && !stopped) {
      stopped = true;
      engine.send({ type: 'stop', id });
    }
  });
  expect(stopped).toBe(true);
  expect(made).toMatchObject({ rounds: 1, shift: 0, holds: false, strictest: 'displacement', before: made.after });
  await expect(run({ ...spec, thickness: 0 })).rejects.toThrow('bad-input');
});
