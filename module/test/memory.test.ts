/** Every test has a core of its own: one that has grown before would hide a leak. */
import { readFileSync } from 'node:fs';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import type { JobSpec } from '../../interface/protocol';
import { bracketPart } from './support/bracket';
import { startEngine } from './support/start-engine';

const stl = readFileSync(new URL('../../fixtures/geometry/bracket.stl', import.meta.url));
const msh = readFileSync(new URL('../../core/topo-geom/tests/files/bracket.msh', import.meta.url));
const bracket = (name = 'bracket.stl'): JobSpec<'open-file'> => ({ kind: 'open-file', name, bytes: new Uint8Array(name === 'bracket.stl' ? stl : msh).buffer, angle: 30 });
const beam = (): JobSpec<'optimize'> => ({
  kind: 'optimize',
  grid: { cells: [60, 20, 1], size: [1, 1, 1], origin: [0, 0, 0] },
  material: { young: 100, poisson: 0.25 },
  conditions: [
    { type: 'fixed', blocks: [{ min: [0, 0, 0], max: [0, 20, 1] }], components: [true, true, true] },
    { type: 'fixed', blocks: [{ min: [0, 0, 0], max: [60, 20, 1] }], components: [false, false, true] },
    { type: 'load', blocks: [{ min: [60, 8, 0], max: [60, 12, 1] }], traction: [0, -0.2, 0] },
  ],
  parameters: {
    volumeFraction: 0.5, penalty: 3, epsilon: 1e-6, filterRadius: 1.2, moveLimit: 0.02, betaInterval: 10, betaMax: 128, maxIterations: 3, tolerance: 1e-5,
  },
});

let memory: WebAssembly.Memory;
let malloc: (size: number, align: number) => number;
let engine: Awaited<ReturnType<typeof startEngine>>;
beforeEach(async () => {
  vi.resetModules();
  const api = await import('../src/wasm/single/topo_wasm');
  ({ memory, __wbindgen_malloc: malloc } = api.initSync({ module: readFileSync(new URL('../src/wasm/single/topo_wasm_bg.wasm', import.meta.url)) }));
  engine = await startEngine({ api, memory, build: 'single', threads: 1, cancelWord: null });
});
afterEach(() => {
  vi.unstubAllGlobals();
});

describe('the memory of the core', () => {
  /** The first runs may still grow it. */
  const settles = async (spec: () => JobSpec, runs = 20) => {
    const sizes: number[] = [];
    let id = 100;
    engine.whilePausing(() => { engine.send({ type: 'density-read', id }); });
    while (sizes.length < runs) {
      const end = await engine.finish(++id, { type: 'start', id, spec: spec() });
      expect(end).toMatchObject({ type: 'done' });
      sizes.push(memory.buffer.byteLength);
    }
    expect(sizes[runs - 1]).toBe(sizes[runs / 2 - 1]);
  };
  it.each(['bracket.stl', 'bracket.msh'])('does not grow over 40 imports of %s', (name) => settles(() => bracket(name), 40));
  it('does not grow over 20 optimizations', () => settles(beam));

  const opened = async (name?: string) => {
    const end = await engine.finish(1, { type: 'start', id: 1, spec: bracket(name) });
    if (end?.type !== 'done' || end.result.kind !== 'open-file') throw new Error(JSON.stringify(end));
    return end.result;
  };
  it('does not grow over 100 plans of a grid', { timeout: 60_000 }, async () => {
    await opened();
    await settles(() => ({ kind: 'plan-grid', cellSize: 5, symmetry: [] }), 100);
  });
  it('does not grow over 20 meshes along the surface', { timeout: 60_000 }, async () => {
    await opened();
    await settles(() => ({ kind: 'fit-mesh', cellSize: 2.5, angle: 30 }));
  });
  it.each(['bracket.stl', 'bracket.msh'])('does not grow over 20 optimizations of %s', { timeout: 60_000 }, async (name) => {
    const part = await opened(name);
    const grid = part.mesh?.grid ?? { cells: [16, 10, 12], size: [5, 5, 5], origin: [0, 0, 0] };
    await settles(() => bracketPart(part, grid, 5, 3));
  });
});

it('grows in large steps, however little is asked for', () => {
  const sizes = new Set<number>();
  // 100 MB, which would be 1600 steps of 64 KB.
  for (let i = 0; i < 10_000; i++) {
    malloc(10_000, 8);
    sizes.add(memory.buffer.byteLength);
  }
  expect(Math.max(...sizes)).toBeGreaterThan(1e8);
  // An eighth more each time, from about 1 MB on.
  expect(sizes.size).toBeLessThan(50);
});

it('refuses a part that JavaScript has no room for, and keeps the one before', async () => {
  await engine.finish(1, { type: 'start', id: 1, spec: bracket() });
  const Original = Float64Array;
  vi.stubGlobal('Float64Array', class extends Original {
    constructor(from: ArrayBuffer, at?: number, length?: number) {
      if (ArrayBuffer.isView(from)) throw new RangeError('Array buffer allocation failed');
      super(from, at, length);
    }
  });
  const end = await engine.finish(2, { type: 'start', id: 2, spec: bracket() });
  vi.unstubAllGlobals();
  expect(end).toMatchObject({ type: 'failed', issue: { code: 'out-of-memory', message: expect.stringMatching(/not enough memory/) as string } });
  expect(await engine.finish(3, { type: 'start', id: 3, spec: { kind: 'group-faces', angle: 30 } })).toMatchObject({ type: 'done' });
});
