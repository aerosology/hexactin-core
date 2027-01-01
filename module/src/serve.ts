/// <reference lib="webworker" />
import type { ToEngine } from '../../interface/protocol';
import { createConductor } from './conductor';
import { buffersIn, connectRelay } from './relay';

declare const self: DedicatedWorkerGlobalScope;

/** Answers the page for the core in this worker. */
export function serve(core: Worker): void {
  const conductor = createConductor(
    (message, moved) => {
      self.postMessage(message, moved ?? buffersIn(message));
    },
    (message, moved) => {
      relay.fromPage(message, moved);
    },
    async (start) => (await import('./conducted')).createConducted(start),
  );
  const relay = connectRelay(core, (message) => {
    conductor.fromRelay(message);
  });
  self.onmessage = (e: MessageEvent<ToEngine>) => {
    conductor.fromPage(e.data);
  };
}
