import type { EngineWorker } from '../../interface/client';
import type { FromEngine } from '../../interface/protocol';
import { connectRelay, coreWorker } from './relay';

/** A second core beside the first one. It answers like the worker that a page loads, but without the jobs of `conductor.ts`. */
export function startCore(): EngineWorker {
  const core = coreWorker();
  const relay = connectRelay(core, (data) => {
    worker.onmessage?.({ data } as MessageEvent<FromEngine>);
  });
  const worker: EngineWorker = {
    onmessage: null,
    onerror: null,
    postMessage: (message, moved = []) => {
      relay.fromPage(message, moved);
    },
    terminate: () => {
      core.terminate();
    },
  };
  return worker;
}
