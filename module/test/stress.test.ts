/** The job `evaluate` with the stress of each load, from message to WebAssembly and back. */
import { readFileSync } from 'node:fs';
import { beforeAll, beforeEach, expect, it, vi } from 'vitest';
import { shownFrom, type GridSpec, type JobKind, type JobResult, type JobSpec, type OpenFileResult } from '../../interface/protocol';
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

async function open(symmetry: readonly 'y'[] = []): Promise<{ part: OpenFileResult; grid: GridSpec }> {
  const part = await run({ kind: 'open-file', name: 'bracket.stl', bytes: new Uint8Array(read('../../fixtures/geometry/bracket.stl')).buffer, angle: 30 });
  const { grid } = await run({ kind: 'plan-grid', cellSize: CELL, symmetry });
  return { part, grid };
}

/** With a bolt, springs and zones, or symmetric; each force is a load of its own. */
async function place(symmetric: boolean): Promise<Uint8Array> {
  const { part, grid } = await open(symmetric ? ['y'] : []);
  const { parameters: { penalty, epsilon, filterRadius }, ...rest } = bracketPart(part, grid, CELL, 1, symmetric);
  return (await run({ ...rest, kind: 'analyze-part', loads: symmetric ? [[1]] : [[2], [3]], parameters: { penalty, epsilon, filterRadius } })).zones;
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
