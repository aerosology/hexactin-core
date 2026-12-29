import { readFileSync } from 'node:fs';
import { OcctKernel } from 'occt-wasm';
import { beforeAll, beforeEach, expect, it, vi } from 'vitest';
import type { GridSpec, JobKind, JobResult, JobSpec, Pocket, Surface, Vec3 } from '../../interface/protocol';
import { readStep } from '../src/step-file';
import * as api from '../src/wasm/single/topo_wasm';
import { startEngine } from './support/start-engine';

vi.setConfig({ testTimeout: 60_000 }); // OpenCascade takes over 5 s on a slow computer

// Vite gives the address of these files, Node needs their path.
vi.mock('manifold-3d/manifold.wasm?url', () => ({ default: `${process.cwd()}/../node_modules/manifold-3d/manifold.wasm` }));
vi.mock('occt-wasm/dist/occt-wasm.wasm?url', () => ({ default: `${process.cwd()}/../node_modules/occt-wasm/dist/occt-wasm.wasm` }));

/** A plate with a hole of radius 3 through its middle. */
const SIZE: Vec3 = [20, 20, 6];
const HOLE = 3;
let kernel: OcctKernel;
let memory: WebAssembly.Memory;
let engine: Awaited<ReturnType<typeof startEngine>>;
let step: ArrayBuffer;
let plate: Surface;
let wall: Uint32Array;
beforeAll(async () => {
  kernel = await OcctKernel.init();
  ({ memory } = api.initSync({ module: readFileSync(new URL('../src/wasm/single/topo_wasm_bg.wasm', import.meta.url)) }));
  const drill = kernel.translate(kernel.makeCylinder(HOLE, 20), 10, 10, -5);
  step = new TextEncoder().encode(kernel.exportStep(kernel.cut(kernel.makeBox(...SIZE), drill))).buffer;
  const { points, triangles, faces } = readStep(kernel, step);
  const job = api.OpenFileJob.from_step(1, points, triangles, faces);
  while (!job.step());
  const part = job.take();
  if (!part) throw new Error('no part');
  plate = { points: part.points(), triangles: part.triangles() };
  wall = where(([x, y]) => Math.abs(Math.hypot(x - 10, y - 10) - HOLE) < 0.1);
});

beforeEach(async () => {
  engine = await startEngine({ api, memory, build: 'single', threads: 1, cancelWord: null });
});

function where(holds: (p: Vec3) => boolean): Uint32Array {
  const { points, triangles } = plate;
  const corner = (i: number): Vec3 => [0, 1, 2].map((d) => points[3 * (triangles[i] ?? 0) + d]) as unknown as Vec3;
  const all = Array.from({ length: triangles.length / 3 }, (_, t) => t);
  return Uint32Array.from(all.filter((t) => [0, 1, 2].every((i) => holds(corner(3 * t + i)))));
}

let id = 0;
async function run<K extends JobKind>(spec: JobSpec<K> & { readonly kind: K }): Promise<JobResult<K>> {
  const end = await engine.finish(++id, { type: 'start', id, spec });
  if (end?.type === 'done' && end.result.kind === spec.kind) return end.result;
  throw new Error(JSON.stringify(end));
}

const grid: GridSpec = { cells: [20, 20, 6], size: [1, 1, 1], origin: [0, 0, 0] };
/** Everything is dense but the cells with their center in the pocket. */
function densityWith({ from: [,, floor], radius }: Pocket): Float32Array {
  const isDense = (i: number, j: number, k: number) => k + 0.5 < floor || Math.hypot(i + 0.5 - 10, j + 0.5 - 10) > radius;
  return Float32Array.from({ length: 21 * 21 * 7 }, (_, n) => {
    const at = [n % 21, Math.floor(n / 21) % 21, Math.floor(n / 441)] as const;
    const around = [0, 1, 2, 3, 4, 5, 6, 7].map((c) => [at[0] - (c & 1), at[1] - (c >> 1 & 1), at[2] - (c >> 2)] as const)
      .filter(([i, j, k]) => i >= 0 && i < 20 && j >= 0 && j < 20 && k >= 0 && k < 6);
    return around.filter((cell) => isDense(...cell)).length / around.length;
  });
}
const pocketAt = (floor: number): Pocket => ({ from: [10, 10, floor], to: [10, 10, 6], radius: 6 });
const none = new Uint32Array();

it('a hole tells where a head inside of it sits', async () => {
  const { holes: [hole] } = await run({ kind: 'find-holes', surface: plate, triangles: wall, within: { from: [0, 0, -1], to: [0, 0, 3.4] } });
  expect(hole).toMatchObject({ axis: 2, sunk: [false, true], flat: [true, true] });
  expect(hole?.ends[1]).toBeCloseTo(3.4, 9);
  expect(hole?.whole.map((x) => Math.round(1e6 * x))).toEqual([0, 6e6]);
});

// Between cells, where the density ends below or above the floor, and where it ends there
it.each([3.4, 2.6, 3])('a head at %d mm gets a flat seat in both files', async (floor) => {
  const pockets = [pocketAt(floor)];
  const spec = { kind: 'save-result', surface: plate, grid, density: densityWith(pocketAt(floor)), level: 0.5, deviation: 0, held: none, loaded: none, moved: [], pockets } as const;
  const exact = 400 * 6 - Math.PI * (9 * floor + 36 * (6 - floor));
  const stl = await run({ ...spec, format: 'stl' });
  expect(stl.bodies).toBe(1);
  expect(Math.abs(stl.volume / exact - 1)).toBeLessThan(2e-3);
  const saved = await run({ ...spec, format: 'step', bytes: step.slice() });
  const solid = kernel.importStep(new TextDecoder().decode(saved.bytes));
  expect(kernel.isValid(solid)).toBe(true);
  expect(Math.abs(kernel.getVolume(solid) / stl.volume - 1)).toBeLessThan(2e-3);
  const { points, triangles } = readStep(kernel, new Uint8Array(saved.bytes).buffer);
  let seat = 0;
  for (let t = 0; t < triangles.length; t += 3) {
    const [a, b, c] = [0, 1, 2].map((i) => points.subarray(3 * (triangles[t + i] ?? 0), 3 * (triangles[t + i] ?? 0) + 3)) as [Float64Array, Float64Array, Float64Array];
    if ([a, b, c].some((p) => Math.abs((p[2] ?? 0) - floor) > 1e-6)) continue;
    const at = (p: Float64Array, d: 0 | 1) => (p[d] ?? 0) - (a[d] ?? 0);
    seat += Math.abs(at(b, 0) * at(c, 1) - at(b, 1) * at(c, 0)) / 2;
  }
  expect(Math.abs(seat / (27 * Math.PI) - 1)).toBeLessThan(0.02);
});

it('the finished part hangs on the head inside its hole', async () => {
  const floor = 3.4;
  const right = where(([x]) => Math.abs(x - 20) < 1e-6);
  const { values: { effects }, surface } = await run({
    kind: 'recalculate', surface: plate, grid, density: densityWith(pocketAt(floor)), level: 0.5, deviation: 0.05,
    held: wall, loaded: right, moved: [], pockets: [pocketAt(floor)], material: { young: 2000, poisson: 0.3 }, cellSize: 1.2,
    conditions: [
      { type: 'bolt', triangles: wall, head: null, ends: [true, true], within: { from: [0, 0, 0], to: [0, 0, floor] } },
      { type: 'force', triangles: right, force: [0, 0, -50], per: 'total' },
    ],
  });
  expect(effects[0]).toMatchObject({ type: 'holds' });
  expect(effects[0]?.type === 'holds' && effects[0].force[2]).toBeCloseTo(50, 1);
  const inPocket = Array.from({ length: surface.points.length / 3 }, (_, p) => surface.points.subarray(3 * p, 3 * p + 3))
    .filter(([x = 0, y = 0, z = 0]) => Math.hypot(x - 10, y - 10) < 5.9 && z > floor + 1e-3);
  expect(inPocket).toEqual([]);
});

it('a seat is whole where a mesh with larger cells than the grid was emptied further', async () => {
  const pocket = pocketAt(3.7);
  const spec = { kind: 'save-result', format: 'stl', surface: plate, grid, density: densityWith(pocketAt(2.2)), level: 0.5, deviation: 0, held: none, loaded: none, moved: [], pockets: [pocket] } as const;
  const exact = 400 * 6 - Math.PI * (9 * 3.7 + 36 * 2.3);
  expect(Math.abs((await run({ ...spec, ofMesh: true })).volume / exact - 1)).toBeLessThan(2e-3);
  expect((await run(spec)).volume / exact).toBeLessThan(0.98);
});
