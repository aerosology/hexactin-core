import { readFileSync } from 'node:fs';
import { OcctKernel } from 'occt-wasm';
import { beforeAll, beforeEach, describe, expect, it, vi } from 'vitest';
import type { GridSpec, JobSpec, SaveResultResult, Surface, Vec3 } from '../../interface/protocol';
import { bodiesOf, stlOf, volumeOf } from '../src/result-mesh';
import { readStep } from '../src/step-file';
import * as api from '../src/wasm/single/topo_wasm';
import { startEngine } from './support/start-engine';

vi.setConfig({ testTimeout: 30_000 }); // OpenCascade takes over 5 s on a slow computer

// Vite gives the address of these files, Node needs their path.
vi.mock('manifold-3d/manifold.wasm?url', () => ({ default: `${process.cwd()}/../node_modules/manifold-3d/manifold.wasm` }));
vi.mock('occt-wasm/dist/occt-wasm.wasm?url', () => ({ default: `${process.cwd()}/../node_modules/occt-wasm/dist/occt-wasm.wasm` }));

const fixture = (path: string): ArrayBuffer => new Uint8Array(readFileSync(new URL(`../../fixtures/${path}`, import.meta.url))).buffer;

let kernel: OcctKernel;
let memory: WebAssembly.Memory;
let engine: Awaited<ReturnType<typeof startEngine>>;
let bracket: Surface;
beforeAll(async () => {
  kernel = await OcctKernel.init();
  ({ memory } = api.initSync({ module: readFileSync(new URL('../src/wasm/single/topo_wasm_bg.wasm', import.meta.url)) }));
  // As the core hands it to the page, with shared points.
  const { points, triangles, faces } = readStep(kernel, fixture('geometry/bracket.step'));
  const job = api.OpenFileJob.from_step(1, points, triangles, faces);
  while (!job.step());
  const part = job.take();
  if (!part) throw new Error('no part');
  bracket = { points: part.points(), triangles: part.triangles() };
});

beforeEach(async () => {
  engine = await startEngine({ api, memory, build: 'single', threads: 1, cancelWord: null });
});

let id = 10;
async function save(spec: Omit<JobSpec<'save-result'>, 'kind' | 'level' | 'deviation' | 'held' | 'loaded' | 'moved'> & Partial<JobSpec<'save-result'>>): Promise<SaveResultResult> {
  const none = new Uint32Array();
  const end = await engine.finish(++id, { type: 'start', id, spec: { kind: 'save-result', level: 0.5, deviation: 0, held: none, loaded: none, moved: [], ...spec } });
  if (end?.type === 'done' && end.result.kind === 'save-result') return end.result;
  throw new Error(JSON.stringify(end));
}

/** One corner in the origin. */
const cubes = (box: Vec3, size: number): GridSpec => ({ cells: [Math.ceil(box[0] / size), Math.ceil(box[1] / size), Math.ceil(box[2] / size)], size: [size, size, size], origin: [0, 0, 0] });
function densityOf({ cells, size, origin }: GridSpec, at: (p: Vec3) => number): Float32Array {
  const density: number[] = [];
  for (let k = 0; k <= cells[2]; k++) {
    for (let j = 0; j <= cells[1]; j++) {
      for (let i = 0; i <= cells[0]; i++) density.push(at([origin[0] + i * size[0], origin[1] + j * size[1], origin[2] + k * size[2]]));
    }
  }
  return Float32Array.from(density);
}
/** From 1 inside to 0 outside over a length of 4; `depth` is how far inside a place is. */
const soft = (depth: number) => Math.min(1, Math.max(0, 0.5 + depth / 4));
const from = ([x, y, z]: Vec3, [a, b, c]: Vec3) => Math.hypot(x - a, y - b, z - c);

function box([x, y, z]: Vec3): Surface {
  const points = Float64Array.from([0, 1, 2, 3, 4, 5, 6, 7].flatMap((corner) => [(corner & 1) * x, (corner >> 1 & 1) * y, (corner >> 2) * z]));
  const sides = [[0, 4, 6, 2], [1, 3, 7, 5], [0, 1, 5, 4], [2, 6, 7, 3], [0, 2, 3, 1], [4, 5, 7, 6]] as const;
  return { points, triangles: Uint32Array.from(sides.flatMap(([a, b, c, d]) => [a, b, c, a, c, d])) };
}

/** Joins the points at one place. */
function readStl(file: Uint8Array): Surface {
  const view = new DataView(file.buffer, file.byteOffset);
  const count = view.getUint32(80, true);
  expect(file.length).toBe(84 + 50 * count);
  const numbers = new Map<string, number>();
  const points: number[] = [];
  const triangles = Uint32Array.from({ length: 3 * count }, (_, i) => {
    const p = [0, 4, 8].map((d) => view.getFloat32(84 + 50 * Math.floor(i / 3) + 12 + 12 * (i % 3) + d, true));
    const key = p.join(' ');
    if (!numbers.has(key)) {
      numbers.set(key, numbers.size);
      points.push(...p);
    }
    return numbers.get(key) ?? NaN;
  });
  return { points: Float64Array.from(points), triangles };
}
const volume = (surface: Surface) => volumeOf(surface, Array(surface.triangles.length / 3).keys()).volume;
function expectClosed({ triangles }: Surface) {
  const sides = new Map<string, number>();
  for (let i = 0; i < triangles.length; i++) {
    const [a, b] = [String(triangles[i]), String(triangles[i % 3 === 2 ? i - 2 : i + 1])];
    expect(a).not.toBe(b);
    const [key, step] = a < b ? [`${a} ${b}`, 1] : [`${b} ${a}`, -1];
    sides.set(key, (sides.get(key) ?? 0) + step);
  }
  expect([...sides.values()].filter((n) => n !== 0)).toEqual([]);
}

function cylinders(file: Uint8Array | ArrayBuffer): string[] {
  const found = new Set<string>();
  for (const face of kernel.getSubShapes(kernel.importStep(new TextDecoder().decode(file)), 'face')) {
    const surface = kernel.surfaceData(face);
    if (surface.kind !== 'cylinder') continue;
    const { axis, location, radius } = surface;
    const along = axis.x * location.x + axis.y * location.y + axis.z * location.z;
    // 1e-6 of the size of the bracket.
    const rounded = (['x', 'y', 'z'] as const).flatMap((d) => [Math.abs(axis[d]), location[d] - along * axis[d]]);
    found.add([radius, ...rounded].map((x) => (Math.round(x * 1e4) / 1e4 + 0).toFixed(4)).join(' '));
  }
  return [...found].sort();
}

describe('the bracket', () => {
  /** Everything up to a wavy border behind the two holes for screws. */
  const wavy = ([x, y, z]: Vec3) => soft(60 + 3 * Math.sin(y / 4) + 2 * Math.sin(z / 3) - x);

  it.each([2, 4])('keeps its holes as true cylinders in a STEP file, with cells of %d mm', async (size) => {
    const grid = cubes([80, 50, 60], size);
    const spec = { surface: bracket, grid, density: densityOf(grid, wavy), deviation: 0.025 * size };
    const stl = await save({ ...spec, format: 'stl' });
    const mesh = readStl(stl.bytes);
    expectClosed(mesh);
    expect(volume(mesh) / stl.volume).toBeCloseTo(1, 5);
    // Not all of it, and nothing beyond the part.
    expect(stl.volume).toBeGreaterThan(165_000);
    expect(stl.volume).toBeLessThan(227_496 - 50_000);

    const step = await save({ ...spec, format: 'step', bytes: fixture('geometry/bracket.step') });
    const solid = kernel.importStep(new TextDecoder().decode(step.bytes));
    expect([kernel.isValid(solid), kernel.subShapeCount(solid, 'solid')]).toEqual([true, 1]);
    expect(Math.abs(kernel.getVolume(solid) / stl.volume - 1)).toBeLessThan(1e-3);
    const original = cylinders(fixture('geometry/bracket.step'));
    expect(original).toHaveLength(3);
    expect(cylinders(step.bytes)).toEqual(original);
  });

  it('keeps its holes also between curved faces, and opens again', async () => {
    const grid = cubes([80, 50, 60], 4);
    const spec = { surface: bracket, grid, density: densityOf(grid, wavy), deviation: 0.8 };
    const [stl, flat] = [await save({ ...spec, deviation: 0, format: 'stl' }), await save({ ...spec, deviation: 0.1, format: 'step', bytes: fixture('geometry/bracket.step') })];
    const step = await save({ ...spec, format: 'step', smooth: true, bytes: fixture('geometry/bracket.step') });
    expect(step.volume / stl.volume).toBeCloseTo(1, 1);
    expect(step.farthest).toBeLessThan(2);
    expect(step.faces.ofResult).toBeLessThan(flat.faces.ofResult / 2);
    expect(cylinders(step.bytes)).toEqual(cylinders(fixture('geometry/bracket.step')));
    const end = await engine.finish(++id, { type: 'start', id, spec: { kind: 'open-file', name: 'saved.step', bytes: new Uint8Array(step.bytes).buffer, angle: 30 } });
    const report = end?.type === 'done' && end.result.kind === 'open-file' ? end.result.report : null;
    expect((report?.volume ?? NaN) / step.volume).toBeCloseTo(1, 2);
  });

  // Thin walls in waves, finer than the cells: many of them meet in edges and points.
  const waves = (h: number) => ([x, y, z]: Vec3) => 0.8 - 0.9 * Math.abs(Math.sin(x / h) * Math.cos(y / h) + Math.sin(y / h) * Math.cos(z / h) + Math.sin(z / h) * Math.cos(x / h));
  it.each([
    ['stl', 2, 1],
    ['stl', 1.5, 1],
    ['stl', 2, 1e-3],
    ['step', 5, 1],
  ] as const)('touches itself nowhere in a file, so that %s opens as a closed part (cells of %d mm, size times %d)', async (format, cell, scale) => {
    const grid = cubes([80, 50, 60], cell);
    const density = densityOf(grid, waves(2.5 * cell));
    const scaled = { ...grid, size: [cell * scale, cell * scale, cell * scale] as const };
    const surface = { ...bracket, points: bracket.points.map((x) => x * scale) };
    const { bytes, volume: expected } = await save({ format, surface, grid: scaled, density, deviation: 0.05 * scale });
    if (format === 'stl') {
      const { triangles } = readStl(bytes);
      const edges = Map.groupBy(triangles, (a, i) => [a, triangles[i % 3 === 2 ? i - 2 : i + 1] ?? NaN].sort((p, q) => p - q).join(' '));
      expect([...edges.values()].filter((sides) => sides.length !== 2)).toEqual([]);
    } else expect(kernel.isValid(kernel.importStep(new TextDecoder().decode(bytes)))).toBe(true);
    const end = await engine.finish(++id, { type: 'start', id, spec: { kind: 'open-file', name: `saved.${format}`, bytes: new Uint8Array(bytes).buffer, angle: 30 } });
    const report = end?.type === 'done' && end.result.kind === 'open-file' ? end.result.report : null;
    expect((report?.volume ?? NaN) / expected).toBeCloseTo(1, 5);
  });

  it('becomes a solid of flat faces when it came as triangles', async () => {
    const grid = cubes([80, 50, 60], 4);
    const step = await save({ format: 'step', surface: bracket, grid, density: densityOf(grid, wavy), deviation: 0.1 });
    const solid = kernel.importStep(new TextDecoder().decode(step.bytes));
    expect([kernel.isValid(solid), kernel.subShapeCount(solid, 'solid')]).toEqual([true, 1]);
    expect(kernel.getVolume(solid) / step.volume).toBeCloseTo(1, 6);
    // What lies in one plane is one face: the sides of the block.
    expect(kernel.subShapeCount(solid, 'face')).toBeLessThan(step.faces.ofResult + step.faces.ofPart / 2);
    expect(cylinders(step.bytes)).toEqual([]);
  });

  it('needs fewer triangles with a larger deviation and keeps its volume', async () => {
    const grid = cubes([80, 50, 60], 2);
    const spec = { format: 'stl', surface: bracket, grid, density: densityOf(grid, wavy) } as const;
    const [exact, coarse] = [await save(spec), await save({ ...spec, deviation: 0.1 })];
    expect(coarse.faces.ofResult).toBeLessThan(0.7 * exact.faces.ofResult);
    expect(Math.abs(coarse.volume - exact.volume)).toBeLessThan(0.1 * 3000);
  });
});

describe('what belongs to the result', () => {
  const size: Vec3 = [40, 20, 20];
  const grid = cubes(size, 1);
  const surface = box(size);
  /** 0 and 1 are the two triangles at x = 0, 2 and 3 those at the other end. */
  const [left, right] = [Uint32Array.of(0, 1), Uint32Array.of(2, 3)];
  const plain = { surface, grid, format: 'stl' } as const;

  it('ends exactly at the sides of the part', async () => {
    const full = await save({ ...plain, density: densityOf(grid, () => 1), held: left, loaded: right });
    expect(full).toMatchObject({ bodies: 1, loose: 0, joined: true });
    expect(full.volume).toBeCloseTo(16_000, 6);
    const half = await save({ ...plain, density: densityOf(grid, ([, y]) => soft(12.3 - y)) });
    expect(half.volume).toBeCloseTo(40 * 20 * 12.3, 1);
  });

  const bar = ([, y, z]: Vec3) => 3 - Math.hypot(y - 5, z - 10);
  const ball = (p: Vec3) => 4 - from(p, [20, 14, 10]);
  it('leaves out what joins no force with a support, also in a STEP file', async () => {
    const density = densityOf(grid, (p) => soft(Math.max(bar(p), ball(p))));
    const stl = await save({ ...plain, density, held: left, loaded: right });
    expect(stl).toMatchObject({ bodies: 1, loose: 1, joined: true });
    expect(bodiesOf(readStl(stl.bytes))).toHaveLength(1);
    expect(Math.abs(stl.volume / (Math.PI * 9 * 40) - 1)).toBeLessThan(0.05);
    const part = new TextEncoder().encode(kernel.exportStep(kernel.makeBox(...size))).buffer;
    const step = await save({ ...plain, format: 'step', bytes: part, density, held: left, loaded: right });
    const solid = kernel.importStep(new TextDecoder().decode(step.bytes));
    expect([kernel.isValid(solid), kernel.subShapeCount(solid, 'solid')]).toEqual([true, 1]);
    expect(kernel.getVolume(solid) / stl.volume).toBeCloseTo(1, 5);
  });

  it('is everything when nothing joins a force with a support', async () => {
    const density = densityOf(grid, (p) => soft(Math.max(6 - p[0], p[0] - 34)));
    const both = { ...plain, density };
    expect(await save({ ...both, held: left, loaded: right })).toMatchObject({ bodies: 2, loose: 0, joined: false });
    expect(await save({ ...both, held: left, loaded: left })).toMatchObject({ bodies: 1, loose: 1, joined: true });
    expect(await save(both)).toMatchObject({ bodies: 2, loose: 0, joined: true });
    // Nothing but its weight acts.
    expect(await save({ ...both, held: left })).toMatchObject({ bodies: 1, loose: 1, joined: true });
    // A mechanism that has come apart between its actuator and its effector
    expect(await save({ ...both, held: left, loaded: left, moved: [right] })).toMatchObject({ bodies: 2, loose: 0, joined: false });
    expect(await save({ ...both, held: left, loaded: left, moved: [left, right] })).toMatchObject({ bodies: 2, loose: 0, joined: false });
    expect(await save({ ...both, held: left, loaded: left, moved: [left] })).toMatchObject({ bodies: 1, loose: 1, joined: true });
  });

  describe('calculated once more', () => {
    const pulled = async (density: Float32Array) => {
      const conditions = [
        { type: 'solid', triangles: right, depth: 2 },
        { type: 'fixed', triangles: left, components: [true, true, true] },
        { type: 'force', triangles: right, force: [1000, 0, 0], per: 'total' },
      ] as const;
      return engine.finish(++id, {
        type: 'start', id, spec: {
          kind: 'recalculate', surface: plain.surface, grid, density, level: 0.5, deviation: 0.05, held: left, loaded: right, moved: [],
          material: { young: 2000, poisson: 0.3 }, conditions, cellSize: 4, reach: 3,
        },
      });
    };

    it('has the stress of a pulled bar, whatever flies beside it', async () => {
      const high = 12.3;
      const end = await pulled(densityOf(grid, (p) => soft(Math.max(high - p[1], 2.5 - from(p, [20, 16.5, 10])))));
      if (end?.type !== 'done' || end.result.kind !== 'recalculate') throw new Error(JSON.stringify(end));
      const { surface: { points, triangles }, stress, displacement, near, stressInGrid, displacementInGrid, values, larger } = end.result;
      expect([triangles.length > 0, stress.length, displacement.length, larger?.stress.length]).toEqual([true, points.length / 3, points.length, points.length / 3]);
      expect(points.filter((_, i) => i % 3 === 1).reduce((a, b) => Math.max(a, b), 0)).toBeCloseTo(high, 1);
      expect(values.cells).toBeGreaterThan(2 * (larger?.cells ?? Infinity) - 1);
      expect(values.cellSize).toBeLessThan(0.75 * (larger?.cellSize ?? 0));
      expect(near).toHaveLength(points.length / 3);
      expect([...(near ?? [])].every((n, p) => { const x = points[3 * p] ?? NaN; return Math.abs(Math.min(x, 40 - x) - 3) < 1e-3 || n === Number(Math.min(x, 40 - x) < 3); })).toBe(true);
      const area = 20 * high;
      for (const each of [stress, larger?.stress ?? []]) {
        const farFromEnds = [...each].filter((_, p) => Math.abs((points[3 * p] ?? NaN) - 25) < 6);
        expect(farFromEnds.length).toBeGreaterThan(10);
        for (const s of farFromEnds) expect(Math.abs((s * area) / 1000 - 1)).toBeLessThan(0.03);
      }
      expect(stressInGrid).toHaveLength((grid.cells[0] + 1) * (grid.cells[1] + 1) * (grid.cells[2] + 1));
      const middle = [...stressInGrid].filter((_, i) => {
        const [x, y] = [i % (grid.cells[0] + 1), Math.floor(i / (grid.cells[0] + 1)) % (grid.cells[1] + 1)];
        return Math.abs(grid.origin[0] + x * grid.size[0] - 25) < 6 && grid.origin[1] + y * grid.size[1] < high;
      });
      expect(middle.length).toBeGreaterThan(10);
      for (const s of middle) expect(Math.abs((s * area) / 1000 - 1)).toBeLessThan(0.03);
      const [here, there] = [20, 30].map((x) => Math.round((x - grid.origin[0]) / grid.size[0])) as [number, number];
      const movedAt = (x: number) => displacementInGrid[3 * (x + 2 * (grid.cells[0] + 1) * (grid.cells[1] + 2))] ?? NaN;
      const stretch = (movedAt(there) - movedAt(here)) / ((there - here) * grid.size[0]);
      expect(Math.abs((stretch * area * 2000) / 1000 - 1)).toBeLessThan(0.05);
      for (const { effects } of [values, larger ?? values]) {
        const [zone, held, loaded] = effects;
        expect(zone).toEqual({ type: 'none' });
        if (held?.type !== 'holds' || loaded?.type !== 'moved') throw new Error('a support and a load were given');
        expect(held.force[0]).toBeCloseTo(-1000, 2);
        // Held across at one end, it is a little stiffer.
        expect(Math.abs(loaded.displacement[0] / ((1000 * 40) / (2000 * area)) - 1)).toBeLessThan(0.02);
      }
    });

    it('is refused in pieces', async () => {
      const end = await pulled(densityOf(grid, (p) => soft(Math.max(6 - p[0], p[0] - 34))));
      expect(end).toMatchObject({ type: 'failed', issue: { code: 'bad-input', message: 'the result does not join its loads with its supports yet: let it compute longer' } });
    });
  });

  it('may be hollow, with another body inside', async () => {
    const at: Vec3 = [20, 10, 10];
    const density = densityOf(grid, (p) => soft(Math.max(from(p, at) - 7, 3 - from(p, at))));
    const stl = await save({ ...plain, density });
    expect(stl.bodies).toBe(2);
    expectClosed(readStl(stl.bytes));
    const bodies = bodiesOf(readStl(stl.bytes));
    expect(bodies.map(({ shells }) => shells.length)).toEqual([2, 1]);
    const step = await save({ ...plain, format: 'step', density });
    const solid = kernel.importStep(new TextDecoder().decode(step.bytes));
    expect([kernel.isValid(solid), kernel.subShapeCount(solid, 'solid'), kernel.subShapeCount(solid, 'shell')]).toEqual([true, 2, 3]);
    expect(kernel.getVolume(solid) / stl.volume).toBeCloseTo(1, 6);
    // With a force and a support on the outer body, the inner one goes.
    expect(await save({ ...plain, density, held: left, loaded: right })).toMatchObject({ bodies: 1, loose: 1 });
  });

  /** The boxes as one surface without shared points, and as a STEP file. */
  const boxes = (...list: readonly (readonly [Vec3, Vec3])[]) => {
    const [points, triangles]: [number[], number[]] = [[], []];
    for (const [min, max] of list) {
      const one = box([max[0] - min[0], max[1] - min[1], max[2] - min[2]]);
      triangles.push(...one.triangles.map((p) => p + points.length / 3));
      points.push(...one.points.map((x, i) => x + (min[i % 3] ?? 0)));
    }
    const solids = list.map(([a, b]) => kernel.makeBoxFromCorners({ x: a[0], y: a[1], z: a[2] }, { x: b[0], y: b[1], z: b[2] }));
    return {
      surface: { points: Float64Array.from(points), triangles: Uint32Array.from(triangles) },
      bytes: () => new TextEncoder().encode(kernel.exportStep(kernel.makeCompound(solids))).buffer,
    };
  };

  it.each([
    ['touch', [[0, 0, 0], [20, 20, 20]], [[20, 4, 4], [40, 16, 16]], 8000 + 20 * 144],
    ['overlap', [[0, 0, 0], [24, 20, 20]], [[16, 0, 0], [40, 20, 20]], 16_000],
    ['have a gap that no cell sees', [[0, 0, 0], [19.8, 20, 20]], [[20.2, 0, 0], [40, 20, 20]], 39.6 * 400],
  ] as const)('keeps all of a part whose bodies %s', async (_, one, two, expected) => {
    const part = boxes(one, two);
    // Held at the outer end of the first body, pulled at that of the second one.
    const spec = { ...plain, surface: part.surface, density: densityOf(grid, () => 1), held: left, loaded: Uint32Array.of(14, 15) };
    const stl = await save(spec);
    expect(stl).toMatchObject({ loose: 0, joined: true });
    expect(stl.volume).toBeCloseTo(expected, 6);
    const step = await save({ ...spec, format: 'step', bytes: part.bytes() });
    const solid = kernel.importStep(new TextDecoder().decode(step.bytes));
    expect([kernel.isValid(solid), kernel.subShapeCount(solid, 'solid')]).toEqual([true, stl.bodies]);
    expect(kernel.getVolume(solid)).toBeCloseTo(expected, 4);
  });

  it('has a hollow where it is, not in a larger body beside it', async () => {
    const [large, small]: [Vec3, Vec3] = [[10, 10, 10], [30, 10, 10]];
    const density = densityOf(grid, (p) => soft(Math.max(9 - from(p, large), 3 - Math.abs(from(p, small) - 5))));
    const bodies = bodiesOf(readStl((await save({ ...plain, density })).bytes));
    expect(bodies.map(({ shells }) => shells.length)).toEqual([1, 2]);
  });

  it('may be hollow twice, one body in the other', async () => {
    const at: Vec3 = [20, 20, 20];
    const large = cubes([40, 40, 40], 1);
    // Shells from 3 to 9 and from 13 to 18.
    const density = densityOf(large, (p) => soft(Math.max(3 - Math.abs(from(p, at) - 6), 2.5 - Math.abs(from(p, at) - 15.5))));
    const stl = await save({ surface: box([40, 40, 40]), grid: large, format: 'stl', density });
    const bodies = bodiesOf(readStl(stl.bytes));
    expect(bodies.map(({ shells }) => shells.length)).toEqual([2, 2]);
    const ball = (radius: number) => (4 / 3) * Math.PI * radius ** 3;
    expect(bodies.map(({ volume: v }) => v / 1000)).toEqual([expect.closeTo((ball(18) - ball(13)) / 1000, 0), expect.closeTo((ball(9) - ball(3)) / 1000, 0)]);
  });

  it('is nothing without dense places, and a part without an inside is refused', async () => {
    await expect(save({ ...plain, density: densityOf(grid, () => 0.4) })).rejects.toThrow(/bad-input.*nothing of the result is dense enough/);
    const open = { points: surface.points, triangles: surface.triangles.slice(3) };
    await expect(save({ ...plain, surface: open, density: densityOf(grid, () => 1) })).rejects.toThrow(/bad-input.*no clear inside/);
    const lost = kernel.exportStep(kernel.makeBox(5, 5, 5));
    await expect(save({ ...plain, format: 'step', bytes: new TextEncoder().encode(lost).buffer, density: densityOf(grid, () => 1) })).rejects.toThrow(/bad-input.*could not be cut cleanly/);
  });

  it('has the same shape in every size', async () => {
    const density = densityOf(grid, (p) => soft(bar(p)));
    const plainVolume = (await save({ ...plain, density, deviation: 0.02 })).volume;
    for (const scale of [0.01, 100]) {
      const scaled = (v: Vec3): Vec3 => [v[0] * scale, v[1] * scale, v[2] * scale];
      const other = await save({
        ...plain, density, deviation: 0.02 * scale, surface: { ...surface, points: surface.points.map((x) => x * scale) }, grid: { ...grid, size: scaled(grid.size) },
      });
      expect(other.volume / scale ** 3 / plainVolume).toBeCloseTo(1, 6);
    }
  });
});

it('saves a part that touches itself along an edge, as a mesh of cubes often does', async () => {
  // A plate of 4 x 4 cubes, 2 thick; two that touch along an edge are missing.
  const there = ([x, y, z]: Vec3) => x >= 0 && x < 4 && y >= 0 && y < 4 && z >= 0 && z < 2 && !(x === y && (x === 1 || x === 2));
  const points: number[] = [];
  const triangles: number[] = [];
  const numbers = new Map<string, number>();
  const corner = (p: number[]) => {
    const key = p.join(' ');
    if (!numbers.has(key)) {
      numbers.set(key, numbers.size);
      points.push(...p);
    }
    return numbers.get(key) ?? NaN;
  };
  for (let n = 0; n < 32; n++) {
    const cell = [n % 4, Math.floor(n / 4) % 4, Math.floor(n / 16)] as const;
    if (!there(cell)) continue;
    for (const d of [0, 1, 2] as const) {
      for (const far of [0, 1]) {
        const beside: [number, number, number] = [...cell];
        beside[d] += far ? 1 : -1;
        if (there(beside)) continue;
        // Counterclockwise as seen from outside.
        const [a = 0, b = 0, c = 0, e = 0] = [[0, 0], [1, 0], [1, 1], [0, 1]].map(([u = 0, v = 0]) => {
          const p: [number, number, number] = [...cell];
          p[d] += far;
          p[(d + 1) % 3] = (p[(d + 1) % 3] ?? 0) + u;
          p[(d + 2) % 3] = (p[(d + 2) % 3] ?? 0) + v;
          return corner(p);
        });
        triangles.push(...(far ? [a, b, c, a, c, e] : [a, c, b, a, e, c]));
      }
    }
  }
  const surface = { points: Float64Array.from(points), triangles: Uint32Array.from(triangles) };
  expect(volume(surface)).toBeCloseTo(28, 9);
  const grid = cubes([4, 4, 2], 0.4);
  const { bytes } = await save({ format: 'stl', surface, grid, density: densityOf(grid, () => 1) });
  expect(volume(readStl(bytes))).toBeCloseTo(28, 3);
});

it('a part that touches itself at an edge is opened mended on request, and cuts a result', async () => {
  const [one, other] = [box([10, 10, 10]), box([10, 10, 10])];
  const surface = { points: Float64Array.from([...one.points, ...other.points.map((x, i) => x + (i % 3 === 2 ? 0 : 10))]), triangles: Uint32Array.from([...one.triangles, ...other.triangles.map((p) => p + 8)]) };
  const open = async (repair: boolean) => {
    const end = await engine.finish(++id, { type: 'start', id, spec: { kind: 'open-file', name: 'two.stl', bytes: stlOf(surface), angle: 30, repair } });
    if (end?.type !== 'done' || end.result.kind !== 'open-file') throw new Error(JSON.stringify(end));
    return end.result;
  };
  const before = await open(false);
  expect([before.report.volume, before.report.crowdedEdges.length, before.repair]).toEqual([null, 2, undefined]);
  const after = await open(true);
  expect(after.report).toMatchObject({ volume: 2000, bodies: 2 });
  expect(after.repair).toMatchObject({ removed: 0, joined: 0, holes: 0, holeArea: 0, cracks: 0, separated: 1 });
  expect(after.repair?.places).toHaveLength(8);
  const grid = cubes([20, 20, 10], 1);
  expect((await save({ format: 'stl', surface: after.surface, grid, density: densityOf(grid, () => 1) })).volume).toBeCloseTo(2000, 3);
});
