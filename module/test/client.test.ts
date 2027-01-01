import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { EngineClient, type EngineWorker } from '../../interface/client';
import { INTERFACE, type FromEngine, type JobSpec, type ToEngine } from '../../interface/protocol';

const SPEC: JobSpec = { kind: 'system-check', cells: 32 };
const RESULT = { kind: 'system-check', iterations: 1, residual: 0, center: 0, checksum: '', helped: 0 } as const;

class FakeWorker implements EngineWorker {
  onmessage: EngineWorker['onmessage'] = null;
  onerror: EngineWorker['onerror'] = null;
  readonly received: ToEngine[] = [];
  terminated = false;
  postMessage(message: ToEngine, transfer: Transferable[] = []) {
    this.received.push(structuredClone(message, { transfer }));
  }
  terminate() {
    this.terminated = true;
  }
  say(message: FromEngine) {
    this.onmessage?.({ data: message } as MessageEvent<FromEngine>);
  }
  ready(version = INTERFACE) {
    this.say({ type: 'ready', interface: version, capabilities: { name: 'fake', version: '0', license: '', source: '', build: 'single', threads: 1, cores: 4 } });
  }
  types() {
    return this.received.map((m) => m.type);
  }
}

let workers: FakeWorker[];
let client: EngineClient;
const worker = (): FakeWorker => {
  const last = workers.at(-1);
  if (!last) throw new Error('no worker');
  return last;
};

beforeEach(() => {
  vi.useFakeTimers();
  workers = [];
  client = new EngineClient(() => {
    const w = new FakeWorker();
    workers.push(w);
    return w;
  }, { graceMs: 100 });
});
afterEach(() => {
  client.dispose();
  vi.useRealTimers();
});

const flush = () => vi.advanceTimersByTimeAsync(0);

describe('a job', () => {
  it('waits for the engine, reports progress and resolves', async () => {
    const seen: number[] = [];
    const run = client.run(SPEC, { onProgress: (p) => seen.push(p.fraction) });
    await flush();
    expect(worker().types()).toEqual(['init']);
    worker().ready();
    await flush();
    expect(worker().received.at(-1)).toEqual({ type: 'start', id: 1, spec: SPEC });
    worker().say({ type: 'progress', id: 1, progress: { fraction: 0.5, iterations: 3 } });
    worker().say({ type: 'done', id: 1, result: RESULT, ms: 7 });
    await expect(run).resolves.toEqual({ result: RESULT, ms: 7 });
    expect(seen).toEqual([0.5]);
  });

  it('is refused while another one runs', async () => {
    worker().ready();
    const first = client.run(SPEC);
    await expect(client.run(SPEC)).rejects.toMatchObject({ code: 'busy' });
    await flush();
    worker().say({ type: 'done', id: 1, result: RESULT, ms: 1 });
    await first;
  });

  it('rejects with the reason of the core', async () => {
    worker().ready();
    const run = client.run(SPEC);
    await flush();
    worker().say({ type: 'failed', id: 1, issue: { code: 'out-of-memory', message: 'too large' } });
    await expect(run).rejects.toMatchObject({ code: 'out-of-memory', message: 'too large' });
  });

  it('ignores messages of an earlier job', async () => {
    worker().ready();
    const first = client.run(SPEC);
    await flush();
    worker().say({ type: 'done', id: 1, result: RESULT, ms: 1 });
    await first;
    const second = client.run(SPEC);
    await flush();
    worker().say({ type: 'failed', id: 1, issue: { code: 'cancelled', message: 'late' } });
    worker().say({ type: 'done', id: 2, result: RESULT, ms: 2 });
    await expect(second).resolves.toMatchObject({ ms: 2 });
  });
});

describe('an optimization', () => {
  const OPTIMIZE: JobSpec<'optimize'> = {
    kind: 'optimize',
    grid: { cells: [1, 1, 1], size: [1, 1, 1], origin: [0, 0, 0] },
    material: { young: 1, poisson: 0 },
    conditions: [],
    parameters: {
      volumeFraction: 0.5, penalty: 3, epsilon: 1e-6, filterRadius: 1, moveLimit: 0.02, betaInterval: 50, betaMax: 128, maxIterations: 1, tolerance: 1e-5,
    },
  };

  it('hands the page each density and tells the engine that it may send the next', async () => {
    const seen: (Float32Array | null)[] = [];
    worker().ready();
    void client.run(OPTIMIZE, { onProgress: (p) => seen.push(p.density) }).catch(() => undefined);
    await flush();
    worker().say({ type: 'progress', id: 1, progress: { iterations: [], density: new Float32Array([0.25, 0.5]) } });
    expect(seen).toEqual([new Float32Array([0.25, 0.5])]);
    expect(worker().received.at(-1)).toEqual({ type: 'density-read', id: 1 });
    worker().say({ type: 'progress', id: 1, progress: { iterations: [], density: null } });
    expect(worker().types().filter((t) => t === 'density-read')).toHaveLength(1);
  });

  it('answers the engine also when nobody listens to the progress', async () => {
    worker().ready();
    void client.run(OPTIMIZE).catch(() => undefined);
    await flush();
    worker().say({ type: 'progress', id: 1, progress: { iterations: [], density: new Float32Array(1) } });
    expect(worker().received.at(-1)).toEqual({ type: 'density-read', id: 1 });
  });

  it('is asked to stop by its id', async () => {
    worker().ready();
    client.stop();
    expect(worker().types()).toEqual(['init']);
    void client.run(OPTIMIZE).catch(() => undefined);
    await flush();
    client.stop();
    expect(worker().received.at(-1)).toEqual({ type: 'stop', id: 1 });
  });
});

describe('a cancel', () => {
  it('names the job and keeps the engine that answers', async () => {
    worker().ready();
    const abort = new AbortController();
    const run = client.run(SPEC, { signal: abort.signal });
    await flush();
    abort.abort();
    expect(worker().types()).toEqual(['init', 'start', 'cancel']);
    expect(worker().received.at(-1)).toEqual({ type: 'cancel', id: 1 });
    worker().say({ type: 'failed', id: 1, issue: { code: 'cancelled', message: 'cancelled' } });
    await expect(run).rejects.toMatchObject({ code: 'cancelled' });
    await vi.advanceTimersByTimeAsync(1000);
    expect(workers).toHaveLength(1);
  });

  it('replaces an engine that does not answer in time', async () => {
    worker().ready();
    const abort = new AbortController();
    const run = client.run(SPEC, { signal: abort.signal });
    const rejected = expect(run).rejects.toMatchObject({ code: 'cancelled' });
    await flush();
    abort.abort();
    await vi.advanceTimersByTimeAsync(99);
    expect(workers).toHaveLength(1);
    await vi.advanceTimersByTimeAsync(1);
    await rejected;
    expect(workers).toHaveLength(2);
    expect(workers[0]?.terminated).toBe(true);
    expect(client.getStatus().state).toBe('starting');
  });

  it('before the engine is ready never starts the job', async () => {
    const abort = new AbortController();
    const run = client.run(SPEC, { signal: abort.signal });
    abort.abort();
    await expect(run).rejects.toMatchObject({ code: 'cancelled' });
    worker().ready();
    await flush();
    expect(worker().types()).toEqual(['init']);
  });
});

describe('a crash', () => {
  it('ends the job and starts a new engine', async () => {
    worker().ready();
    const run = client.run(SPEC);
    await flush();
    worker().say({ type: 'fatal', message: 'unreachable' });
    await expect(run).rejects.toMatchObject({ code: 'crashed', message: 'unreachable' });
    expect(workers).toHaveLength(2);
    worker().ready();
    const next = client.run(SPEC);
    await flush();
    worker().say({ type: 'done', id: 2, result: RESULT, ms: 1 });
    await expect(next).resolves.toMatchObject({ ms: 1 });
  });

  it('during the start is final, not a loop', async () => {
    const run = client.run(SPEC);
    worker().say({ type: 'fatal', message: 'no memory' });
    await expect(run).rejects.toMatchObject({ code: 'unavailable', message: 'no memory' });
    expect(client.getStatus()).toEqual({ state: 'failed', message: 'no memory' });
    expect(workers).toHaveLength(1);
  });
});

it('refuses a core that speaks another version of the interface', async () => {
  const run = client.run(SPEC);
  worker().ready(INTERFACE + 1);
  await expect(run).rejects.toMatchObject({ code: 'unavailable', message: expect.stringContaining(`version ${String(INTERFACE + 1)}`) as string });
  expect(workers).toHaveLength(1);
});

describe('a file', () => {
  const open = (bytes: ArrayBuffer): JobSpec<'open-file'> => ({ kind: 'open-file', name: 'a.stl', bytes, angle: 30 });

  it('moves to the engine', async () => {
    worker().ready();
    const bytes = new Uint8Array([1, 2, 3]).buffer;
    void client.run(open(bytes)).catch(() => undefined);
    await flush();
    expect(bytes.byteLength).toBe(0);
    expect(worker().received.at(-1)).toMatchObject({ spec: { bytes: new Uint8Array([1, 2, 3]).buffer } });
  });

  it('moves like the design of an evaluation', async () => {
    worker().ready();
    const design = Float64Array.of(0.5, 1);
    void client.run({ kind: 'evaluate', design, beta: 1 }).catch(() => undefined);
    await flush();
    expect(design).toHaveLength(0);
    expect(worker().received.at(-1)).toMatchObject({ spec: { design: Float64Array.of(0.5, 1) } });
  });

  it('moves like the forces of a displacement', async () => {
    worker().ready();
    const forces = [Float32Array.of(1, 2, 3), Float32Array.of(4, 5, 6)];
    void client.run({ kind: 'displace', forces }).catch(() => undefined);
    await flush();
    expect(forces.map((f) => f.length)).toEqual([0, 0]);
    expect(worker().received.at(-1)).toMatchObject({ spec: { forces: [Float32Array.of(1, 2, 3), Float32Array.of(4, 5, 6)] } });
  });

  it('moves like the displacements of a derivative', async () => {
    worker().ready();
    const [displacements, byDensity] = [[Float32Array.of(1, 2, 3)], Float32Array.of(4)];
    void client.run({ kind: 'differentiate', displacements, weights: [1], byDensity }).catch(() => undefined);
    await flush();
    expect([displacements[0]?.length, byDensity.length]).toEqual([0, 0]);
    expect(worker().received.at(-1)).toMatchObject({ spec: { displacements: [Float32Array.of(1, 2, 3)], byDensity: Float32Array.of(4) } });
  });

  it('that was moved away before is refused, and the next job runs', async () => {
    worker().ready();
    const bytes = new ArrayBuffer(3);
    structuredClone(bytes, { transfer: [bytes] });
    await expect(client.run(open(bytes))).rejects.toMatchObject({ code: 'bad-input' });
    const next = client.run(SPEC);
    await flush();
    worker().say({ type: 'done', id: 2, result: RESULT, ms: 1 });
    await expect(next).resolves.toMatchObject({ ms: 1 });
  });
});

describe('a lazy client', () => {
  it('starts its worker with the first job only', async () => {
    let started: FakeWorker | undefined;
    const lazy = new EngineClient(() => (started = new FakeWorker()), { lazy: true, build: 'single' });
    await flush();
    expect(started).toBeUndefined();
    const run = lazy.run(SPEC);
    await flush();
    expect(started?.received).toEqual([{ type: 'init', build: 'single' }]);
    started?.ready();
    await flush();
    started?.say({ type: 'done', id: 1, result: RESULT, ms: 1 });
    await expect(run).resolves.toMatchObject({ ms: 1 });
    lazy.dispose();
  });
});

describe('the choice of the graphics card', () => {
  it('starts a new engine that is told of it, and only when it changes', () => {
    const first = worker();
    first.ready();
    client.setGraphics(true);
    expect(first.terminated).toBe(true);
    expect(client.getStatus().state).toBe('starting');
    expect(worker().received).toEqual([{ type: 'init', graphics: true }]);
    client.setGraphics(true);
    expect(workers).toHaveLength(2);
    client.setGraphics(false);
    expect(workers).toHaveLength(3);
    expect(worker().received).toEqual([{ type: 'init' }]);
  });

  it('comes with another number of threads as well, and both choices stay', () => {
    worker().ready();
    client.setThreads(6);
    client.setGraphics(true);
    expect(worker().received).toEqual([{ type: 'init', threads: 6, graphics: true }]);
    client.setThreads(6);
    expect(workers).toHaveLength(3);
    client.setThreads(undefined);
    expect(worker().received).toEqual([{ type: 'init', graphics: true }]);
  });

  it('is refused while a job runs', async () => {
    worker().ready();
    const run = client.run(SPEC);
    await flush();
    expect(() => {
      client.setGraphics(true);
    }).toThrow('another job is running');
    expect(() => {
      client.setThreads(2);
    }).toThrow('another job is running');
    expect(workers).toHaveLength(1);
    worker().say({ type: 'done', id: 1, result: RESULT, ms: 1 });
    await run;
  });

  it('waits in a lazy client for its first job', async () => {
    const started: FakeWorker[] = [];
    const lazy = new EngineClient(() => { started.push(new FakeWorker()); return started.at(-1) ?? new FakeWorker(); }, { lazy: true });
    lazy.setGraphics(true);
    expect(started).toHaveLength(0);
    void lazy.run(SPEC).catch(() => undefined);
    await flush();
    expect(started[0]?.received).toEqual([{ type: 'init', graphics: true }]);
    lazy.dispose();
  });
});

it('replaces an engine that does not hear a cancel within a second', async () => {
  let started = 0;
  let last = new FakeWorker();
  const slow = new EngineClient(() => { started++; return (last = new FakeWorker()); });
  last.ready();
  const abort = new AbortController();
  const rejected = expect(slow.run(SPEC, { signal: abort.signal })).rejects.toMatchObject({ code: 'cancelled' });
  await flush();
  abort.abort();
  await vi.advanceTimersByTimeAsync(950);
  await rejected;
  expect(started).toBe(2);
  slow.dispose();
});

it.each([true, false])('refuses a job after it was closed (lazy: %s)', async (lazy) => {
  const started: FakeWorker[] = [];
  const closed = new EngineClient(() => { started.push(new FakeWorker()); return started.at(-1) ?? new FakeWorker(); }, { lazy });
  started[0]?.ready();
  closed.dispose();
  await expect(closed.run(SPEC)).rejects.toMatchObject({ code: 'unavailable' });
  expect(started).toHaveLength(lazy ? 0 : 1);
});
