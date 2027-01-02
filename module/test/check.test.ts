/** A finished STEP part, from its file to its values. */
import { readFileSync } from 'node:fs';
import { beforeEach, expect, it, vi } from 'vitest';
import type { CheckPartSpec } from '../../interface/check';
import type { FaceCondition, JobKind, JobResult, JobSpec, Surface, Vec3 } from '../../interface/protocol';
import * as api from '../src/wasm/single/topo_wasm';
import { startEngine } from './support/start-engine';

vi.setConfig({ testTimeout: 180_000 });
vi.mock('occt-wasm/dist/occt-wasm.wasm?url', () => ({ default: `${process.cwd()}/../node_modules/occt-wasm/dist/occt-wasm.wasm` }));

const { memory } = api.initSync({ module: readFileSync(new URL('../src/wasm/single/topo_wasm_bg.wasm', import.meta.url)) });
let engine: Awaited<ReturnType<typeof startEngine>>;
beforeEach(async () => {
  engine = await startEngine({ api, memory, build: 'single', threads: 1, cancelWord: null });
});

let id = 0;
async function run<K extends JobKind>(spec: JobSpec<K> & { readonly kind: K }): Promise<JobResult<K>> {
  const end = await engine.finish(++id, { type: 'start', id, spec });
  if (end?.type !== 'done') throw new Error(JSON.stringify(end));
  return end.result;
}

const open = (roundness?: number) => run({
  kind: 'open-file', name: 'bracket.step', bytes: new Uint8Array(readFileSync(new URL('../../fixtures/geometry/bracket.step', import.meta.url))).buffer, angle: 30, repair: true,
  ...(roundness !== undefined && { roundness }),
});

const at = ({ points }: Surface, p: number): Vec3 => [points[3 * p] ?? NaN, points[3 * p + 1] ?? NaN, points[3 * p + 2] ?? NaN];

/** The triangles in the plane where x is smallest or largest */
function end(surface: Surface, of: 'min' | 'max'): Uint32Array {
  const all = Array.from(surface.points.filter((_, i) => i % 3 === 0));
  const x = all.reduce((a, b) => Math[of](a, b));
  return Uint32Array.from({ length: surface.triangles.length / 3 }, (_, t) => t).filter((t) => [0, 1, 2].every((c) => Math.abs(at(surface, surface.triangles[3 * t + c] ?? NaN)[0] - x) < 1e-6));
}

it('calculates the bracket of a STEP file under two loads, its frequency and its sharp edges', async () => {
  const fine = await open();
  const { surface } = await open(6);
  expect(surface.triangles.length).toBeLessThan(0.7 * fine.surface.triangles.length);

  const face = end(surface, 'max');
  const force = (down: number): FaceCondition => ({ type: 'force', triangles: face, force: [0, 0, down], per: 'total' });
  const mass = 10;
  const spec: CheckPartSpec = {
    kind: 'check-part', surface, material: { young: 2000, poisson: 0.3 }, reach: 3, loads: [[1], [2]],
    conditions: [{ type: 'fixed', triangles: end(surface, 'min'), components: [true, true, true] }, force(-1000), force(-100)],
    vibration: { massDensity: 1e-9, masses: [{ mass, at: [40, 0, 0], triangles: face }] },
  };
  const made = await run(spec);
  const count = made.surface.points.length / 3;
  expect([made.stress.length, made.near.length, made.sharp.length, made.displacement.length]).toEqual([count, count, count, 3 * count]);
  expect(made.larger?.cells).toBeLessThan(made.values.cells / 2);

  // The displacement is that of the last load, a tenth of the other one.
  const last = Array.from({ length: count }, (_, p) => Math.hypot(...made.displacement.subarray(3 * p, 3 * p + 3))).reduce((a, b) => Math.max(a, b));
  expect(made.farthest / last).toBeCloseTo(10, 1);

  // A heavy mass on a light spring, which it can also turn or push aside
  const moved = made.values.effects[2];
  expect(made.values.effects[1]).toEqual({ type: 'none' });
  if (moved?.type !== 'moved') throw new Error('the force moves nothing');
  const alongForce = Math.sqrt(100 / Math.abs(moved.displacement[2]) / mass) / (2 * Math.PI);
  expect(made.frequency).toBeLessThan(1.001 * alongForce);
  expect(made.frequency).toBeGreaterThan(0.5 * alongForce);

  // Only the floor of the pin's hole meets its wall at an inner edge.
  const sharp = Array.from({ length: count }, (_, p) => p).filter((p) => made.sharp[p]);
  expect(sharp.length).toBeGreaterThan(20);
  expect(sharp.length).toBeLessThan(0.1 * count);
});

it('needs no frequency, and says why it cannot calculate a part', async () => {
  const { surface } = await open(6);
  const conditions: FaceCondition[] = [{ type: 'fixed', triangles: end(surface, 'min'), components: [true, true, true] }];
  const pull: FaceCondition = { type: 'force', triangles: end(surface, 'max'), force: [1, 0, 0], per: 'total' };
  const spec = { kind: 'check-part', surface, material: { young: 2000, poisson: 0.3 }, reach: 3 } as const;
  expect((await run({ ...spec, conditions: [...conditions, pull] })).frequency).toBeNull();
  const torn = { points: surface.points, triangles: surface.triangles.slice(3) };
  await expect(run({ ...spec, surface: torn, conditions: [...conditions, pull] })).rejects.toThrow('bad-input');
  const missing = { points: surface.points.slice(0, -3), triangles: surface.triangles };
  await expect(run({ ...spec, surface: missing, conditions: [...conditions, pull] })).rejects.toThrow('bad-input');
});
