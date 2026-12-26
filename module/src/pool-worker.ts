/// <reference lib="webworker" />
import init, { pool_worker } from './wasm/threaded/topo_wasm';

declare const self: DedicatedWorkerGlobalScope;

export interface PoolStart {
  readonly module: WebAssembly.Module;
  readonly memory: WebAssembly.Memory;
  readonly failedPtr: number;
}
export type PoolMessage = 'ready' | { readonly error: string };

const STACK_BYTES = 1 << 20;

self.onmessage = async ({ data }: MessageEvent<PoolStart>) => {
  const post = (message: PoolMessage) => {
    self.postMessage(message);
  };
  try {
    await init({ module_or_path: data.module, memory: data.memory, thread_stack_size: STACK_BYTES });
  } catch (e) {
    post({ error: String(e) });
    return;
  }
  post('ready');
  try {
    pool_worker(); // never returns
  } catch {
    // This thread trapped; the engine worker waits inside the core and sees this word.
    Atomics.store(new Int32Array(data.memory.buffer, data.failedPtr, 1), 0, 1);
  }
};
