/** Stands between the page, which gets plain messages only, and the worker of the core, whose memory is shared here. */
import { INTERFACE, type Capabilities, type FromEngine, type JobId, type ToEngine } from '../../interface/protocol';

/** What the worker of the core says beside `FromEngine`. In the `threaded` build a `density` lies in the memory of the core. */
export type FromCore =
  | Exclude<FromEngine, { type: 'ready' }>
  | {
      readonly type: 'ready';
      readonly capabilities: Capabilities;
      /** Takes the id of the job to cancel, also inside a step; null without shared memory. */
      readonly cancelWord: Int32Array | null;
    };

/** These buffers move to the receiver; shared memory stays where it is. */
export function buffersIn(value: unknown): ArrayBuffer[] {
  const found = (v: unknown): ArrayBuffer[] => {
    if (v instanceof ArrayBuffer) return [v];
    if (ArrayBuffer.isView(v)) return found(v.buffer);
    return typeof v === 'object' && v !== null ? Object.values(v).flatMap(found) : [];
  };
  return [...new Set(found(value))];
}

/** `moved`: the buffers that go along with a message; all of it when left out. */
export function createRelay(toPage: (message: FromEngine) => void, toCore: (message: ToEngine, moved?: Transferable[]) => void) {
  let cancelWord: Int32Array | null = null;
  /** The job whose last density the page has not taken yet. */
  let unread: JobId = 0;

  return {
    fromPage(message: ToEngine, moved?: Transferable[]): void {
      if (message.type === 'density-read') {
        if (message.id === unread) unread = 0;
        return;
      }
      if (message.type === 'cancel' && cancelWord) Atomics.store(cancelWord, 0, message.id);
      toCore(message, moved);
    },

    fromCore(message: FromCore): void {
      if (message.type === 'ready') {
        cancelWord = message.cancelWord;
        toPage({ type: 'ready', interface: INTERFACE, capabilities: message.capabilities });
        return;
      }
      const inCore = message.type === 'progress' && 'density' in message.progress ? message.progress.density : null;
      if (message.type !== 'progress' || !inCore) {
        toPage(message);
        return;
      }
      const { id, progress } = message;
      let density: Float32Array | null = null;
      if (unread !== id) {
        try {
          // A copy, since the core reuses and frees its memory.
          density = inCore.buffer instanceof ArrayBuffer ? inCore : new Float32Array(inCore);
          unread = id;
        } catch {
          // No memory for the copy: the page gets the next one.
        }
      }
      toCore({ type: 'density-read', id });
      toPage({ type: 'progress', id, progress: { ...progress, density } });
    },
  };
}

export const coreWorker = (): Worker => new Worker(new URL('./core-worker.ts', import.meta.url), { type: 'module', name: 'topo-core' });

/** A relay for the worker of a core. */
export function connectRelay(core: Worker, toPage: (message: FromEngine) => void): ReturnType<typeof createRelay> {
  const relay = createRelay(toPage, (message, moved) => {
    core.postMessage(message, moved ?? buffersIn(message));
  });
  core.onmessage = (e: MessageEvent<FromCore>) => {
    relay.fromCore(e.data);
  };
  core.onerror = (e) => {
    e.preventDefault();
    relay.fromCore({ type: 'fatal', message: e.message || 'the core could not be loaded' });
  };
  return relay;
}
