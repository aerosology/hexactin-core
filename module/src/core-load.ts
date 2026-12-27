import type { Graphics } from './graphics';
import type { PoolMessage, PoolStart } from './pool-worker';
import threadedUrl from './wasm/threaded/topo_wasm_bg.wasm?url';

export type CoreApi = Omit<typeof import('./wasm/threaded/topo_wasm'), 'default' | 'initSync'>;

export interface LoadedCore {
  readonly api: CoreApi;
  readonly memory: WebAssembly.Memory;
  readonly build: 'threaded' | 'single';
  readonly threads: number;
  /** Where the core is free to choose: so many could compute. */
  readonly mostThreads?: number;
  readonly cancelWord: Int32Array | null;
  readonly graphics?: Graphics;
}

/** The rest is for the page and the drawing; beyond that the solver waits for memory. */
export const defaultThreads = (cores: number): number => Math.max(Math.min(cores, 2), Math.round((cores * 2) / 3));

/** Clamped to what the computer has. */
export const chosenThreads = (cores: number, wanted: number): number => Math.min(Math.max(1, Math.trunc(wanted) || 1), cores);

export async function loadSingle(): Promise<LoadedCore> {
  const { default: init, ...api } = await import('./wasm/single/topo_wasm');
  const { memory } = await init();
  api.setup();
  return { api, memory, build: 'single', threads: 1, cancelWord: null };
}

/** With `mostThreads` so many are started, and those beyond `threads` rest. */
export async function loadThreaded(threads: number, mostThreads?: number): Promise<LoadedCore> {
  const { default: init, ...api } = await import('./wasm/threaded/topo_wasm');
  const module = await WebAssembly.compileStreaming(fetch(threadedUrl));
  const { memory } = await init({ module_or_path: module });
  api.setup();
  const start: PoolStart = { module, memory, failedPtr: api.pool_failed_ptr() };
  await Promise.all(Array.from({ length: (mostThreads ?? threads) - 1 }, () => startPoolWorker(start)));
  api.set_threads(threads);
  return { api, memory, build: 'threaded', threads, ...(mostThreads !== undefined && { mostThreads }), cancelWord: new Int32Array(memory.buffer, api.cancel_ptr(), 1) };
}

/** Without a reference a worker may be collected. */
const pool: Worker[] = [];

function startPoolWorker(start: PoolStart): Promise<void> {
  return new Promise((resolve, reject) => {
    const worker = new Worker(new URL('./pool-worker.ts', import.meta.url), { type: 'module', name: 'topo-pool' });
    pool.push(worker);
    worker.onmessage = (e: MessageEvent<PoolMessage>) => {
      if (e.data === 'ready') resolve();
      else reject(new Error(e.data.error));
    };
    worker.onerror = (e) => {
      reject(new Error(e.message || 'a pool worker could not be loaded'));
    };
    worker.postMessage(start);
  });
}
