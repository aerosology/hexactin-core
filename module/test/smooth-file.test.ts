import { readFileSync } from 'node:fs';
import { OcctKernel } from 'occt-wasm';
import { beforeAll, beforeEach, describe, expect, it, vi } from 'vitest';
import type { JobSpec, SaveResultResult, Surface, Vec3 } from '../../interface/protocol';
import * as api from '../src/wasm/single/topo_wasm';
import { startEngine } from './support/start-engine';

vi.setConfig({ testTimeout: 60_000 }); // OpenCascade takes over 5 s on a slow computer

// Vite gives the address of these files, Node needs their path.
vi.mock('manifold-3d/manifold.wasm?url', () => ({ default: `${process.cwd()}/../node_modules/manifold-3d/manifold.wasm` }));
vi.mock('occt-wasm/dist/occt-wasm.wasm?url', () => ({ default: `${process.cwd()}/../node_modules/occt-wasm/dist/occt-wasm.wasm` }));

let kernel: OcctKernel;
let memory: WebAssembly.Memory;
let engine: Awaited<ReturnType<typeof startEngine>>;
beforeAll(async () => {
  kernel = await OcctKernel.init();
  ({ memory } = api.initSync({ module: readFileSync(new URL('../src/wasm/single/topo_wasm_bg.wasm', import.meta.url)) }));
});
beforeEach(async () => {
  engine = await startEngine({ api, memory, build: 'single', threads: 1, cancelWord: null });
});

const SIZE: Vec3 = [20, 12, 10];

/** Positive inside: a bar through both ends of the part, whose underside lies in the floor of the part. */
const bar: Shape = ([, y, z]) => 4 - Math.hypot(y - 6, Math.max(0, z - 3));
/** Around it a hollow that the sides do not reach. */
const hollow: Shape = ([x, y, z]) => Math.min(bar([x, y, z]), Math.hypot(x - 10, y - 6, z - 3) - 2);
/** And a crumb that touches nothing. */
const crumb: Shape = (p) => Math.max(bar(p), 1.2 - Math.hypot(p[0] - 10, p[1] - 1.8, p[2] - 8.2));
type Shape = (p: Vec3) => number;

function box(scale: number): Surface {
  const points = Float64Array.from([0, 1, 2, 3, 4, 5, 6, 7].flatMap((c) => SIZE.map((side, d) => (c >> d & 1 ? scale * side : 0))));
  const sides = [[0, 4, 6, 2], [1, 3, 7, 5], [0, 1, 5, 4], [2, 6, 7, 3], [0, 2, 3, 1], [4, 5, 7, 6]] as const;
  return { points, triangles: Uint32Array.from(sides.flatMap(([a, b, c, d]) => [a, b, c, a, c, d])) };
}

let id = 10;
async function save(shape: Shape, { scale = 1, cell = 1, ...more }: Partial<JobSpec<'save-result'>> & { scale?: number; cell?: number } = {}): Promise<SaveResultResult> {
  const cells: Vec3 = [SIZE[0] / cell, SIZE[1] / cell, SIZE[2] / cell];
  const density: number[] = [];
  for (let k = 0; k <= cells[2]; k++) for (let j = 0; j <= cells[1]; j++) for (let i = 0; i <= cells[0]; i++) {
    density.push(Math.min(1, Math.max(0, 0.5 + shape([i * cell, j * cell, k * cell]) / (2 * cell))));
  }
  const grid = { cells, size: [scale * cell, scale * cell, scale * cell], origin: [0, 0, 0] } as const;
  const spec = {
    kind: 'save-result', format: 'step', smooth: true, surface: box(scale), grid, density: Float32Array.from(density), level: 0.5, deviation: 0.2 * scale * cell,
    held: Uint32Array.of(0, 1), loaded: Uint32Array.of(2, 3), moved: [], ...more,
  } as const;
  const end = await engine.finish(++id, { type: 'start', id, spec });
  if (end?.type === 'done' && end.result.kind === 'save-result') return end.result;
  throw new Error(JSON.stringify(end));
}

function read(bytes: Uint8Array) {
  const shape = kernel.importStep(new TextDecoder().decode(bytes));
  const surfaces = kernel.getSubShapes(shape, 'face').map((face) => kernel.surfaceData(face));
  const radii = surfaces.flatMap((surface) => (surface.kind === 'cylinder' ? [surface.radius] : []));
  const planes = surfaces.filter((surface) => surface.kind === 'plane').length;
  return { radii, planes, isValid: kernel.isValid(shape), solids: kernel.subShapeCount(shape, 'solid'), faces: surfaces.length, volume: kernel.getVolume(shape) };
}

/** Half a cylinder over a block, without the part's ends */
const BAR = SIZE[0] * (4 * 4 * Math.PI / 2 + 8 * 3);

describe('a STEP file of curved faces', () => {
  it('is one solid with the sides of the part as planes, of any units and cells', async () => {
    const results = [await save(bar), await save(bar, { scale: 32 }), await save(bar, { cell: 0.5 })];
    for (const [i, { bytes, ...result }] of results.entries()) {
      const unit = i === 1 ? 32 : 1;
      const file = read(bytes);
      expect(file).toMatchObject({ isValid: true, solids: 1, planes: 3 });
      // The triangles around coarse cells enclose 1 % less.
      expect(Math.abs(file.volume / unit ** 3 / BAR - 1)).toBeLessThan(i === 2 ? 0.005 : 0.015);
      expect(result.volume / file.volume).toBeCloseTo(1, 6);
      expect((result.farthest ?? NaN) / unit).toBeLessThan(0.3);
      expect(result.faces).toEqual({ ofResult: file.faces, ofPart: 0 });
    }
    // Another factor can round to another layout.
    expect(results[1]?.faces).toEqual(results[0]?.faces);
  });

  it('keeps hollows, true cylinders of pockets, and leaves loose bodies out', async () => {
    const inside = await save(hollow);
    expect(read(inside.bytes)).toMatchObject({ isValid: true, solids: 1, planes: 3 });
    expect((BAR - read(inside.bytes).volume) / (4 / 3 * Math.PI * 8)).toBeCloseTo(1, 0);

    const pocket = { from: [10, 6, -1], to: [10, 6, 11], radius: 1.5 } as const;
    const bored = read((await save(crumb, { pockets: [pocket] })).bytes);
    expect(bored).toMatchObject({ isValid: true, solids: 1, radii: [1.5] });
    const loose = await save(crumb);
    expect(loose).toMatchObject({ bodies: 1, loose: 1, smooth: true });
    expect(read(loose.bytes).volume / BAR).toBeCloseTo(0.99, 2);
  });

  it('keeps a body inside of the hollow of another one, and a thin fin', async () => {
    const from = ([x, y, z]: Vec3) => Math.hypot(x - 10, y - 6, z - 5);
    const none = new Uint32Array();
    const nested = await save((p) => Math.max(Math.min(4.6 - from(p), from(p) - 3.4), 2 - from(p)), { held: none, loaded: none, cell: 0.5 });
    const file = read(nested.bytes);
    expect(file).toMatchObject({ isValid: true, solids: 2 });
    expect(file.volume / (4 / 3 * Math.PI * (4.6 ** 3 - 3.4 ** 3 + 2 ** 3))).toBeCloseTo(1, 1);

    const fin = ([x, y, z]: Vec3) => Math.max(2.3 - z, Math.min(0.5 - Math.abs(y - 6.2), 3 - Math.abs(x - 10.2), 8.3 - z));
    const [stl, step] = [await save(fin, { format: 'stl', deviation: 0 }), await save(fin)];
    expect(stl.volume - 2.3 * SIZE[0] * SIZE[1]).toBeGreaterThan(20);
    expect(Math.abs(read(step.bytes).volume - stl.volume)).toBeLessThan(4);
  });

  it('is the part itself where nothing of its surface is free, also with a pocket', async () => {
    const pocket = { from: [10, 6, -1], to: [10, 6, 11], radius: 1.5 } as const;
    const [full, bored] = [read((await save(() => 9)).bytes), read((await save(() => 9, { pockets: [pocket] })).bytes)];
    expect(full).toMatchObject({ isValid: true, solids: 1, planes: 6, faces: 6 });
    expect(full.volume).toBeCloseTo(SIZE[0] * SIZE[1] * SIZE[2], 6);
    expect(bored.isValid).toBe(true);
    expect((full.volume - bored.volume) / (10 * Math.PI * 1.5 ** 2)).toBeCloseTo(1, 1);
  });

  it('is as close to a plate of one layer, however thick or thin that is', async () => {
    const strut = ([x, y]: Vec3) => 2 - Math.abs(y - 6 - (x - 10) / 4) / Math.hypot(1, 1 / 4);
    for (const thick of [0.1, 2, 20]) {
      const scaled = box(1);
      for (let p = 2; p < scaled.points.length; p += 3) scaled.points[p] = scaled.points[p] ? thick : 0;
      const density = [0, 1].flatMap(() => Array.from({ length: 21 * 13 }, (_, n) => Math.min(1, Math.max(0, 0.5 + strut([n % 21, Math.floor(n / 21), 0]) / 2))));
      const file = await save(bar, { surface: scaled, grid: { cells: [20, 12, 1], size: [1, 1, thick], origin: [0, 0, 0] }, density: Float32Array.from(density) });
      expect(file.farthest).toBeLessThan(0.3);
      expect(Math.abs(file.more ?? NaN)).toBeLessThan(0.01);
      expect(read(file.bytes)).toMatchObject({ isValid: true, solids: 1, planes: 4 });
    }
  });

  it('is refused without a deviation', async () => {
    await expect(save(bar, { deviation: 0 })).rejects.toThrow('largest deviation above zero');
  });
});
