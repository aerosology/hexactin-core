import { beforeEach, describe, expect, it, vi } from 'vitest';
import { INTERFACE, type Capabilities, type FromEngine, type ToEngine } from '../../interface/protocol';
import { buffersIn, createRelay } from '../src/relay';

const capabilities: Capabilities = { name: 'core', version: '1', license: '', source: '', build: 'threaded', threads: 2, cores: 4 };
const inCore = (...values: number[]): Float32Array => {
  const density = new Float32Array(new SharedArrayBuffer(4 * values.length));
  density.set(values);
  return density;
};
const progress = (density: Float32Array | null) => ({ type: 'progress', id: 1, progress: { iterations: [], density } }) as const;

let page: FromEngine[];
let core: ToEngine[];
let relay: ReturnType<typeof createRelay>;
const densities = () => page.map((m) => (m.type === 'progress' && 'density' in m.progress ? m.progress.density : undefined));

beforeEach(() => {
  page = [];
  core = [];
  relay = createRelay((m) => page.push(m), (m) => core.push(m));
});

it('says which interface it speaks and keeps the cancel word', () => {
  const cancelWord = new Int32Array(new SharedArrayBuffer(4));
  relay.fromCore({ type: 'ready', capabilities, cancelWord });
  expect(page).toEqual([{ type: 'ready', interface: INTERFACE, capabilities }]);
  relay.fromPage({ type: 'cancel', id: 7 });
  expect(cancelWord[0]).toBe(7);
  expect(core).toEqual([{ type: 'cancel', id: 7 }]);
});

describe('a density', () => {
  it('reaches the page as a copy, and the core may write the next at once', () => {
    const density = inCore(0.25, 0.5);
    relay.fromCore(progress(density));
    density.fill(9);
    expect(densities()).toEqual([new Float32Array([0.25, 0.5])]);
    expect(buffersIn(page)).toHaveLength(1);
    expect(core).toEqual([{ type: 'density-read', id: 1 }]);
  });

  it('is left out until the page has taken the one before, also for the next job', () => {
    relay.fromCore(progress(inCore(1)));
    relay.fromCore(progress(inCore(2)));
    relay.fromPage({ type: 'density-read', id: 1 });
    relay.fromCore(progress(inCore(3)));
    relay.fromCore({ ...progress(inCore(4)), id: 2 });
    relay.fromPage({ type: 'density-read', id: 1 }); // late, for the job before
    relay.fromCore({ ...progress(inCore(5)), id: 2 });
    expect(densities().map((d) => d?.[0])).toEqual([1, undefined, 3, 4, undefined]);
    expect(core.map((m) => m.type)).toEqual(Array(5).fill('density-read'));
  });

  it('is left out when there is no memory for the copy', () => {
    const density = inCore(1);
    vi.stubGlobal('Float32Array', function noMemory() {
      throw new RangeError('Array buffer allocation failed');
    });
    try {
      relay.fromCore(progress(density));
    } finally {
      vi.unstubAllGlobals();
    }
    relay.fromCore(progress(density));
    expect(densities()).toEqual([null, new Float32Array([1])]);
    expect(core).toHaveLength(2);
  });
});

it('moves each buffer once and no shared memory', () => {
  const buffer = new ArrayBuffer(16);
  expect(buffersIn({ a: new Uint8Array(buffer, 0, 4), b: [new Uint8Array(buffer, 4)], bytes: new ArrayBuffer(3), shared: inCore(1), n: null })).toEqual([buffer, new ArrayBuffer(3)]);
});
