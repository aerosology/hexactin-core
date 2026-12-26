/** The engine on the real one-thread core, under Node. Needs `npm run build:core`. */
import { readFileSync } from 'node:fs';
import { describe, expect, it } from 'vitest';
import reference from '../../fixtures/system-check.json';
import { chosenThreads, defaultThreads, type LoadedCore } from '../src/core-load';
import type { JobSpec, SystemCheckProgress } from '../../interface/protocol';
import * as single from '../src/wasm/single/topo_wasm';
import { startEngine } from './support/start-engine';

const { memory } = single.initSync({ module: readFileSync(new URL('../src/wasm/single/topo_wasm_bg.wasm', import.meta.url)) });
const core: LoadedCore = { api: single, memory, build: 'single', threads: 1, cancelWord: null };

describe('the engine', () => {
  it('computes the reference solution', async () => {
    const { finish } = await startEngine(core);
    const { iterations, center, checksum } = reference;
    expect(await finish(1, { type: 'start', id: 1, spec: { kind: 'system-check', cells: reference.cells } })).toMatchObject({
      type: 'done',
      result: { iterations, center, checksum, helped: 0 },
    });
  });

  it('reports growing progress and stops when a cancel arrives between two steps', async () => {
    const { messages, send, finish, whilePausing } = await startEngine(core);
    whilePausing(() => {
      if (messages.filter((m) => m.type === 'progress').length === 3) send({ type: 'cancel', id: 5 });
    });
    expect(await finish(5, { type: 'start', id: 5, spec: { kind: 'system-check', cells: 128 } })).toMatchObject({ issue: { code: 'cancelled' } });
    const progress = messages.flatMap((m) => (m.type === 'progress' ? [m.progress as SystemCheckProgress] : []));
    expect(progress).toHaveLength(3);
    expect(progress[2]?.iterations).toBeGreaterThan(progress[0]?.iterations ?? Infinity);
    expect(progress[2]?.fraction).toBeGreaterThan(progress[0]?.fraction ?? Infinity);
  });

  it('passes on what the core refuses', async () => {
    const { finish } = await startEngine(core);
    const end = await finish(1, { type: 'start', id: 1, spec: { kind: 'system-check', cells: 33 } });
    expect(end).toMatchObject({ issue: { code: 'bad-input', message: expect.stringContaining('33') as string } });
  });

  it('says what it is, with one version everywhere', async () => {
    const { messages } = await startEngine(core);
    const { version } = JSON.parse(readFileSync(new URL('../../package.json', import.meta.url), 'utf8')) as { version: string };
    expect(messages[0]).toMatchObject({ capabilities: { version: expect.stringMatching(`^${version}\\+`) as string, source: expect.stringMatching(`/tree/v${version}$`) as string } });
  });

  it('refuses a kind of job it does not know, and lives on', async () => {
    const { finish } = await startEngine(core);
    const unknown = { kind: 'fold-laundry' } as unknown as JobSpec;
    expect(await finish(1, { type: 'start', id: 1, spec: unknown })).toMatchObject({ issue: { code: 'bad-input', message: expect.stringContaining('fold-laundry') as string } });
    expect(await finish(2, { type: 'start', id: 2, spec: { kind: 'system-check', cells: 16 } })).toMatchObject({ type: 'done' });
  });

  it('refuses a second job at the same time', async () => {
    const { finish, whilePausing, send } = await startEngine(core);
    whilePausing(() => {
      send({ type: 'cancel', id: 1 });
    });
    const spec = { kind: 'system-check', cells: 128 } as const;
    const second = finish(2, { type: 'start', id: 1, spec }, { type: 'start', id: 2, spec });
    expect(await second).toMatchObject({ issue: { code: 'busy' } });
    expect(await finish(1)).toMatchObject({ issue: { code: 'cancelled' } });
  });
});

describe('the exports for files and optimizations', () => {
  const refusal = (f: () => unknown): string => {
    try {
      f();
    } catch (e) {
      return e instanceof Error ? `${e.name}: ${e.message}` : String(e);
    }
    return 'accepted';
  };
  const problem = () => new single.GridProblem(new Uint32Array([60, 20, 1]), new Float64Array([1, 1, 1]), new Float64Array(3), 100, 0.25);

  it('has its exports and refuses in its own words', () => {
    const p = problem();
    p.fix(new Float64Array([0, 0, 0, 0, 20, 1]), true, true, false);
    p.load(new Float64Array([60, 8.5, 0, 60, 11.5, 1]), new Float64Array([0, -0.2, 0]));
    p.void(new Float64Array([20, 5, 0, 30, 15, 1]));
    const start = () => new single.OptimizationJob(1, p, new single.OptimizationParameters());
    expect(refusal(start)).toMatch(/^bad-input: /); // no parameter is set
    expect(refusal(() => new single.OpenFileJob(1, 'part.stl', new Uint8Array([1])))).toMatch(/^bad-input: /);
  });

  it('refuses counts that JavaScript would bend into integers', () => {
    const start = (iterations: number, limit: number) => {
      const parameters = new single.OptimizationParameters();
      parameters.max_iterations = limit;
      return refusal(() => {
        parameters.go_on_from(new Float64Array(1200), iterations, 1);
        return new single.OptimizationJob(1, problem(), parameters);
      });
    };
    expect(start(0, 10)).not.toMatch(/whole number/);
    for (const wrong of [-1, 2.7, NaN]) {
      expect(start(0, wrong)).toMatch(/whole number/);
      expect(start(wrong, 10)).toMatch(/whole number/);
    }
  });

  it('refuses a part whose arrays do not fit', () => {
    const part = (points: number, triangles: number, cells = 3) =>
      new single.PartProblem(new Float64Array(points), new Uint32Array(triangles), new Uint32Array(cells), new Float64Array(3), new Float64Array(3), 100, 0.25);
    expect(refusal(() => part(4, 3))).toMatch(/^bad-input: the points .*three values/);
    expect(refusal(() => part(3, 5))).toMatch(/^bad-input: the triangles .*three values/);
    expect(refusal(() => part(3, 3, 2))).toMatch(/^bad-input: cells/);
    expect(refusal(() => { part(3, 3).force(new Uint32Array(1), new Float64Array(2), false); })).toMatch(/^bad-input: force/);
    expect(refusal(() => { part(3, 3).spring(new Uint32Array(1), new Float64Array(4), true); })).toMatch(/^bad-input: spring stiffness/);
  });

  it('starts one job with a part, and nothing but steps before it is placed', () => {
    const part = new single.PartProblem(new Float64Array(9), new Uint32Array(3), new Uint32Array(3), new Float64Array(3), new Float64Array(3), 100, 0.25);
    const start = () => single.OptimizationJob.on_part(100, part, new single.OptimizationParameters());
    const job = start();
    expect(refusal(start)).toBe('bad-input: another job has taken this part');
    expect(job.last()).toBeUndefined();
    expect(refusal(() => job.show_density())).toBe('bad-input: the optimization has not started yet');
    expect(refusal(() => job.step())).toMatch(/^bad-input: /);
    expect(refusal(() => job.step())).toBe('bad-input: this run has failed before');
  });

  it('is cancelled between placing a part and creating its optimization', () => {
    const points = new Float64Array([0, 0, 0, 2, 0, 0, 0, 2, 0, 0, 0, 2]);
    const part = new single.PartProblem(
      points, new Uint32Array([0, 2, 1, 0, 1, 3, 0, 3, 2, 1, 2, 3]), new Uint32Array([2, 2, 2]), new Float64Array([1, 1, 1]), new Float64Array(3), 100, 0.25,
    );
    part.fix(new Uint32Array([0]), true, true, true);
    part.force(new Uint32Array([3]), new Float64Array([0, 0, 1]), false);
    const job = single.OptimizationJob.on_part(101, part, new single.OptimizationParameters());
    expect(refusal(() => job.step())).toBe('accepted');
    single.cancel(101);
    expect(refusal(() => job.step())).toBe('cancelled: cancelled');
  });

  it('refuses numbers that are no place', () => {
    const p = problem();
    expect(refusal(() => { p.solid(new Float64Array(5)); })).toMatch(/^bad-input: .*six numbers/);
    expect(refusal(() => { p.load(new Float64Array(6), new Float64Array(2)); })).toMatch(/^bad-input: traction/);
    expect(refusal(() => new single.OpenFileJob(1, 'part.stl', new Uint8Array()))).toBe('bad-input: the file is empty');
  });
});

it('leaves a third of the processors to the page', () => {
  expect([1, 2, 4, 8, 12].map(defaultThreads)).toEqual([1, 2, 3, 5, 8]);
});

it('takes the number of threads the page asks for, within what the computer has', () => {
  expect([undefined, 1, 3, 0, -2, NaN, 2.7, 99].map((wanted) => chosenThreads(8, wanted))).toEqual([5, 1, 3, 1, 1, 1, 2, 8]);
});
