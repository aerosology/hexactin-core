/** The job `evaluate` with the stress of each load, from message to WebAssembly and back. */
import { readFileSync } from 'node:fs';
import { beforeAll, beforeEach, expect, it, vi } from 'vitest';
import { shownFrom, type FaceCondition, type GridSpec, type JobKind, type JobResult, type JobSpec, type OpenFileResult } from '../../interface/protocol';
import * as api from '../src/wasm/single/topo_wasm';
import { bracketPart } from './support/bracket';
import { startEngine } from './support/start-engine';

vi.setConfig({ testTimeout: 120_000 });

const CELL = 5;
const read = (from: string) => readFileSync(new URL(from, import.meta.url));

let memory: WebAssembly.Memory;
let engine: Awaited<ReturnType<typeof startEngine>>;
beforeAll(() => {
  ({ memory } = api.initSync({ module: read('../src/wasm/single/topo_wasm_bg.wasm') }));
});
beforeEach(async () => {
  engine = await startEngine({ api, memory, build: 'single', threads: 1, cancelWord: null });
});

let id = 0;
async function run<K extends JobKind>(spec: JobSpec<K> & { readonly kind: K }): Promise<JobResult<K>> {
  const end = await engine.finish(++id, { type: 'start', id, spec });
  if (end?.type !== 'done') throw new Error(JSON.stringify(end));
  return end.result;
}

/** With a grid that falls onto itself across y if `symmetric`. */
async function open(symmetric: boolean): Promise<{ part: OpenFileResult; grid: GridSpec }> {
  const part = await run({ kind: 'open-file', name: 'bracket.stl', bytes: new Uint8Array(read('../../fixtures/geometry/bracket.stl')).buffer, angle: 30 });
  const { grid } = await run({ kind: 'plan-grid', cellSize: CELL, symmetry: symmetric ? ['y'] : [] });
  return { part, grid };
}

/** With a bolt, springs and zones, each force a load of its own; or `symmetric`, where `half` of it is computed. */
async function place(symmetric: boolean, half = symmetric, change: Partial<JobSpec<'analyze-part'>> = {}): Promise<Uint8Array> {
  const { part, grid } = await open(symmetric);
  const { parameters: { penalty, epsilon, filterRadius }, symmetry, ...rest } = bracketPart(part, grid, CELL, 1, symmetric);
  const own: JobSpec<'analyze-part'> = {
    ...rest, kind: 'analyze-part', loads: symmetric ? [[1]] : [[2], [3]], parameters: { penalty, epsilon, filterRadius }, ...(half && symmetry && { symmetry }), ...change,
  };
  return (await run(own)).zones;
}

it('returns mean, derivative and highest stress of each load, and only what is asked for', async () => {
  const zones = await place(false);
  const design = () => Float64Array.from(zones, (_, i) => 0.6 + 0.3 * ((i * 31) % 17) / 17);
  const evaluate = (stress?: { finished: boolean }, of = design()) => run({ kind: 'evaluate', design: of, beta: 8, ...(stress && { stress }) });
  const all = await evaluate({ finished: true });
  expect(all.loads).toHaveLength(2);
  const deformed = await run({ kind: 'deform' });
  for (const [i, { stress }] of all.loads.entries()) {
    if (!stress || typeof stress.finished !== 'number') throw new Error('the part carries each load');
    expect(stress.mean).toBeGreaterThan(0);
    expect(stress.meanDerivative).toHaveLength(zones.length);
    expect(stress.meanDerivative.every((x, cell) => zones[cell] === 0 || x === 0)).toBe(true);
    // The highest one anywhere is at a support, where it does not count.
    const there = deformed.loads[i];
    if (typeof there !== 'object') throw new Error(there);
    expect(stress.finished).toBeGreaterThan(stress.mean);
    expect(stress.finished).toBeLessThan(there.stress.reduce((most, x) => Math.max(most, x), 0));
  }
  expect(shownFrom(all.density)).toBe(0.5);
  const [first] = all.loads;
  const without = await evaluate({ finished: false });
  expect(Object.keys(without.loads[0]?.stress ?? {})).toEqual(['mean', 'meanDerivative']);
  expect((await evaluate()).loads.every((load) => !('stress' in load))).toBe(true);

  const cell = first?.stress?.meanDerivative.findIndex((x) => Math.abs(x) > 1e-4 * (first.stress?.mean ?? 0)) ?? -1;
  const moved = async (by: number) => (await evaluate({ finished: false }, design().map((x, i) => (i === cell ? x + by : x)))).loads[0]?.stress?.mean ?? NaN;
  const difference = ((await moved(1e-3)) - (await moved(-1e-3))) / 2e-3;
  expect((first?.stress?.meanDerivative[cell] ?? NaN) / difference).toBeCloseTo(1, 2);
});

it('is the same for a symmetric part and for half of it', async () => {
  const found = [];
  for (const half of [false, true]) {
    const zones = await place(true, half);
    const { loads: [load] } = await run({ kind: 'evaluate', design: new Float64Array(zones.length).fill(0.7), beta: 4, stress: { finished: true } });
    if (!load?.stress || typeof load.stress.finished !== 'number') throw new Error('the part carries its load');
    const { mean, meanDerivative, finished } = load.stress;
    found.push({ cells: zones.length, mean, sum: meanDerivative.reduce((a, b) => a + b), finished });
  }
  const [whole, half] = found;
  if (!whole || !half) throw new Error('both were evaluated');
  expect(whole.cells).toBe(2 * half.cells);
  for (const key of ['mean', 'sum', 'finished'] as const) expect(half[key] / whole[key]).toBeCloseTo(1, 4);
});

it('is the same for half of a part that keeps one load and reverses the other', async () => {
  const { part, grid } = await open(true);
  const { parameters: { penalty, epsilon, filterRadius }, conditions, ...rest } = bracketPart(part, grid, CELL, 1, true);
  const along = conditions[1];
  if (along?.type !== 'force') throw new Error('there is a force');
  const both = {
    ...rest, kind: 'analyze-part', conditions: [...conditions, { ...along, force: [0, 30, 0] }], loads: [[1], [2]], parameters: { penalty, epsilon, filterRadius },
  } as const;
  const { found } = await run({ kind: 'find-symmetry', surface: part.surface, conditions: both.conditions, loads: both.loads });
  expect(found).toEqual([{ symmetry: 'y', loaded: false, each: true }]);
  // Without the field the whole is computed, as in version 1.1.
  const cells = [];
  const seen = [];
  for (const change of [{ symmetry: [] }, {}, { mirrorEach: true }]) {
    const { zones } = await run<'analyze-part'>({ ...both, ...change });
    cells.push(zones.length);
    const evaluated = await run({ kind: 'evaluate', design: new Float64Array(zones.length).fill(0.7), beta: 4, stress: { finished: true } });
    seen.push({ evaluated, deformed: (await run({ kind: 'deform' })).loads });
  }
  const [whole, , half] = seen;
  expect(cells).toEqual([cells[0], cells[0], (cells[0] ?? NaN) / 2]);
  for (const load of [0, 1]) {
    const [a, b] = [half, whole].map((of) => of?.evaluated.loads[load]);
    const [u, v] = [half, whole].map((of) => of?.deformed[load]);
    if (!a?.stress || !b?.stress || typeof u !== 'object' || typeof v !== 'object') throw new Error('the part carries each load');
    expect(a.compliance / b.compliance).toBeCloseTo(1, 5);
    expect(a.stress.mean / b.stress.mean).toBeCloseTo(1, 4);
    expect(Number(a.stress.finished) / Number(b.stress.finished)).toBeCloseTo(1, 4);
    // The triangles of the round faces are not quite the same on both sides.
    const most = v.displacement.reduce((max, x) => Math.max(max, Math.abs(x)), 0);
    expect(u.displacement).toHaveLength(v.displacement.length);
    expect(u.displacement.every((x, i) => Math.abs(x - (v.displacement[i] ?? NaN)) < 1e-3 * most)).toBe(true);
  }
});

it('gives a load a body force of its own', async () => {
  const { part, grid } = await open(true);
  const { parameters: { penalty, epsilon, filterRadius }, conditions, ...rest } = bracketPart(part, grid, CELL, 1, true);
  const weights = [[0, 0, -0.01], [0, 0.02, 0]].map((force) => ({ type: 'body-force', force }) as FaceCondition);
  const both = {
    ...rest, kind: 'analyze-part', conditions: [...conditions, ...weights], loads: [[1, 2], [3]], parameters: { penalty, epsilon, filterRadius }, mirrorEach: true,
  } as const;
  // Named in no load, the second one acts with the force as well, which goes on otherwise.
  const symmetric = async (loads: number[][]) => (await run({ kind: 'find-symmetry', surface: part.surface, conditions: both.conditions, loads })).found;
  expect(await symmetric(both.loads.map((load) => [...load]))).toEqual([{ symmetry: 'y', loaded: false, each: true }]);
  expect(await symmetric([[1, 2]])).toEqual([{ symmetry: 'y', loaded: false }]);
  const evaluated = async (change: Partial<typeof both> | { conditions: FaceCondition[]; loads: number[][] }) => {
    const { zones } = await run<'analyze-part'>({ ...both, ...change });
    return (await run({ kind: 'evaluate', design: new Float64Array(zones.length).fill(0.7), beta: 4 })).loads.map((load) => load.compliance);
  };
  const [first = NaN, second = NaN] = await evaluated({});
  const [own = NaN] = await evaluated({ conditions: [...conditions, ...weights.slice(0, 1)], loads: [[1]] });
  expect(first / own).toBeCloseTo(1, 5);
  expect(second).toBeGreaterThan(0);
  expect(first / second).not.toBeCloseTo(1, 1);
});

it('says so where the finished part does not carry the load, and refuses a force of uncertain direction', async () => {
  const zones = await place(false);
  const empty = await run({ kind: 'evaluate', design: new Float64Array(zones.length).fill(0.01), beta: 32, stress: { finished: true } });
  expect(empty.loads.map((load) => load.stress?.finished)).toEqual(['not-carried', 'not-carried']);
  // Without the design only the zone is solid. The second load acts on a face that springs hold at its sides.
  for (const [density, beta] of [[0, 1], [0, 64], [1e-3, 1], [1e-3, 64]] as const) {
    const gone = await run({ kind: 'evaluate', design: new Float64Array(zones.length).fill(density), beta, stress: { finished: true } });
    expect(gone.loads[1]?.stress?.finished).toBe('not-carried');
  }

  const { part: { surface, faces }, grid } = await open(false);
  const on = (face: number) => Uint32Array.from([...faces.ofTriangle.keys()].filter((t) => faces.ofTriangle[t] === face));
  const turning = await run({
    kind: 'analyze-part', surface, grid, material: { young: 2000, poisson: 0.3 }, parameters: { penalty: 3, epsilon: 1e-6, filterRadius: 1.5 * CELL, conservatism: 0.5 },
    conditions: [{ type: 'fixed', triangles: on(8), components: [true, true, true] }, { type: 'force', triangles: on(0), force: [0, 0, 10], per: 'total', aim: 'any' }],
  });
  const design = () => new Float64Array(turning.zones.length).fill(0.5);
  await run({ kind: 'evaluate', design: design(), beta: 1 });
  await expect(run({ kind: 'evaluate', design: design(), beta: 1, stress: { finished: false } })).rejects.toThrow(/bad-input.*uncertain direction/);
});
