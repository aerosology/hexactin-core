import { beforeEach, expect, it, vi } from 'vitest';
import type { EngineWorker } from '../../interface/client';
import { INTERFACE, type Capabilities, type FromEngine, type JobProgress, type JobResult, type JobSpec, type ToEngine } from '../../interface/protocol';
import { createConductor, type Conducted } from '../src/conductor';

const capabilities: Capabilities = { name: 'core', version: '1', license: '', source: '', build: 'threaded', threads: 2, cores: 4 };
const FIND = { kind: 'find-frequencies' } as JobSpec;
const CASES = { kind: 'optimize-part', cases: [], parameters: { maxStress: 1 } } as unknown as JobSpec;
/** Also several load cases without a limited stress are one job of the core. */
const PLAIN = { kind: 'optimize-part', cases: [], worst: true, parameters: {} } as unknown as JobSpec;
const RESUME: JobSpec = { kind: 'resume', maxIterations: 9 };
const RESULT = { kind: 'find-frequencies', vibrations: [] } satisfies JobResult;
const OWN = 2 ** 31;

interface Running {
  readonly spec: JobSpec;
  readonly signal: AbortSignal;
  report(progress: JobProgress): void;
  end(result?: JobResult): void;
  fail(e: Error): void;
}

let page: { readonly message: FromEngine; readonly moved: readonly Transferable[] | undefined }[];
let relay: ToEngine[];
let running: Running[];
let core: EngineWorker;
let keeps: boolean;
let parts: Record<'stop' | 'forget', ReturnType<typeof vi.fn>>;
let conductor: ReturnType<typeof createConductor>;

const start = (id: number, spec: JobSpec) => { conductor.fromPage({ type: 'start', id, spec }); };
const settled = () => new Promise((resolve) => setTimeout(resolve));
const answers = () => page.map(({ message: m }) => ('id' in m ? [m.type, m.id, ...(m.type === 'failed' ? [m.issue.code] : [])] : [m.type]));

beforeEach(() => {
  [page, relay, running, keeps] = [[], [], [], false];
  parts = { stop: vi.fn(), forget: vi.fn() };
  conductor = createConductor((message, moved) => page.push({ message, moved }), (message) => relay.push(message), (startCore) => {
    core = startCore();
    const run: Conducted['run'] = (spec, { signal, onProgress }) => new Promise((resolve, reject) => {
      signal.addEventListener('abort', () => { reject(Object.assign(new Error('cancelled'), { code: 'cancelled' })); });
      if (signal.aborted) reject(Object.assign(new Error('cancelled'), { code: 'cancelled' }));
      running.push({ spec, signal, report: onProgress, end: (result = RESULT) => { resolve(result); }, fail: reject });
    });
    return Promise.resolve({ run, canResume: () => keeps, ...parts } as unknown as Conducted);
  });
  conductor.fromRelay({ type: 'ready', interface: INTERFACE, capabilities });
});

it('passes on all but the jobs of many parts', async () => {
  for (const spec of [PLAIN, RESUME]) {
    start(1, spec);
    conductor.fromRelay({ type: 'failed', id: 1, issue: { code: 'bad-input', message: '' } });
  }
  expect(relay.map((m) => m.type)).toEqual(['start', 'start']);
  for (const [i, spec] of [FIND, { kind: 'find-buckling' } as JobSpec, CASES, { kind: 'optimize-part', vibration: {} } as JobSpec].entries()) {
    start(i + 2, spec);
    await settled();
    running.at(-1)?.end();
    await settled();
  }
  expect(running).toHaveLength(4);
  expect(relay).toHaveLength(2);
  expect(answers()).toEqual([['ready'], ['failed', 1, 'bad-input'], ['failed', 1, 'bad-input'], ['done', 2], ['done', 3], ['done', 4], ['done', 5]]);
});

it('tells the jobs of the page from their parts', async () => {
  start(1, FIND);
  await settled();
  const heard: FromEngine[] = [];
  core.onmessage = ({ data }: MessageEvent<FromEngine>) => heard.push(data);
  core.postMessage({ type: 'init' });
  core.postMessage({ type: 'start', id: 1, spec: PLAIN });
  core.postMessage({ type: 'cancel', id: 1 });
  expect(relay.map((m) => 'id' in m && m.id)).toEqual([OWN + 1, OWN + 1]);
  conductor.fromRelay({ type: 'done', id: OWN + 1, result: RESULT, ms: 1 });
  expect(heard).toEqual([{ type: 'ready', interface: INTERFACE, capabilities }, { type: 'done', id: 1, result: RESULT, ms: 1 }]);
  expect(answers()).toEqual([['ready']]);
});

it('takes one job at a time, whoever does it', async () => {
  start(1, FIND);
  start(2, PLAIN);
  start(3, FIND);
  expect(relay).toEqual([]);
  await settled();
  running[0]?.end();
  await settled();
  start(4, PLAIN);
  start(5, FIND); // the core refuses it
  expect(relay.map((m) => 'id' in m && m.id)).toEqual([4, 5]);
  expect(answers()).toEqual([['ready'], ['failed', 2, 'busy'], ['failed', 3, 'busy'], ['done', 1]]);
});

it('cancels and stops its own job only, even before it began', async () => {
  conductor.fromPage({ type: 'cancel', id: 1 });
  start(1, FIND);
  await settled();
  conductor.fromPage({ type: 'stop', id: 2 });
  start(2, CASES);
  await settled();
  expect(parts.stop).toHaveBeenCalledTimes(1);
  relay = [];
  conductor.fromPage({ type: 'stop', id: 2 });
  expect(parts.stop).toHaveBeenCalledTimes(2);
  conductor.fromPage({ type: 'cancel', id: 2 });
  await settled();
  // The cancel word of the core must stay free for the parts.
  expect(relay).toEqual([]);
  expect(answers()).toEqual([['ready'], ['failed', 1, 'cancelled'], ['failed', 2, 'cancelled']]);
  conductor.fromPage({ type: 'cancel', id: 3 });
  expect(relay).toEqual([{ type: 'cancel', id: 3 }]);
});

it('goes on with the run that was last', async () => {
  start(1, CASES);
  await settled();
  keeps = true;
  running[0]?.end();
  await settled();
  start(2, { kind: 'group-faces', angle: 30 });
  conductor.fromRelay({ type: 'done', id: 2, result: RESULT, ms: 1 });
  expect(parts.forget).not.toHaveBeenCalled();
  start(3, RESUME);
  await settled();
  expect(running.map(({ spec }) => spec.kind)).toEqual(['optimize-part', 'resume']);
  running[1]?.end();
  await settled();
  start(4, PLAIN);
  expect(parts.forget).toHaveBeenCalledTimes(1);
});

it('shows a copy of the density, and the next one once the page has taken it', async () => {
  start(1, CASES);
  await settled();
  const density = Float32Array.of(1, 2);
  const report = () => running[0]?.report({ iterations: [], density });
  report();
  density.fill(9);
  report();
  conductor.fromPage({ type: 'density-read', id: 1 });
  report();
  expect(page.slice(1).map(({ message: m }) => (m.type === 'progress' && 'density' in m.progress ? m.progress.density : undefined))).toEqual([Float32Array.of(1, 2), null, Float32Array.of(9, 9)]);
  expect(relay).toEqual([]);
});

it('leaves the density out where there is no memory for a copy, and shows the next one', async () => {
  start(1, CASES);
  await settled();
  const density = Float32Array.of(1, 2);
  vi.spyOn(density, 'slice').mockImplementationOnce(() => { throw new RangeError('Array buffer allocation failed'); });
  running[0]?.report({ iterations: [], density });
  running[0]?.report({ iterations: [], density });
  expect(page.slice(1).map(({ message: m }) => (m.type === 'progress' && 'density' in m.progress ? m.progress.density : undefined))).toEqual([null, density]);
});

it('refuses its jobs before the core is there, and takes them afterwards', async () => {
  const messages: FromEngine[] = [];
  const early = createConductor((message) => messages.push(message), () => undefined, () => Promise.resolve({ run: () => Promise.resolve(RESULT), canResume: () => false, ...parts } as unknown as Conducted));
  early.fromPage({ type: 'start', id: 1, spec: FIND });
  await settled();
  early.fromRelay({ type: 'ready', interface: INTERFACE, capabilities });
  early.fromPage({ type: 'start', id: 2, spec: FIND });
  await settled();
  expect(messages).toMatchObject([{ type: 'failed', id: 1, issue: { code: 'unavailable' } }, { type: 'ready' }, { type: 'done', id: 2 }]);
});

it('takes an error of the browser with a number as its code for a crash', async () => {
  start(1, FIND);
  await settled();
  running[0]?.fail(new DOMException('no', 'DataCloneError'));
  await settled();
  expect(answers().at(-1)).toEqual(['failed', 1, 'crashed']);
});

it('gives the arrays of a result away, but not those of a run that can go on', async () => {
  const result = { kind: 'find-frequencies', vibrations: [{ frequency: 1, shape: new Float32Array(3), moving: [0, 0, 0] }] } as const satisfies JobResult;
  for (const [id, keep, moved] of [[1, false, [result.vibrations[0].shape.buffer]], [2, true, []]] as const) {
    start(id, CASES);
    await settled();
    keeps = keep;
    running.at(-1)?.end(result);
    await settled();
    expect(page.at(-1)?.moved).toEqual(moved);
  }
});
