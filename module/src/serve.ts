/// <reference lib="webworker" />
import type { ToEngine } from '../../interface/protocol';
import { buffersIn, connectRelay } from './relay';

declare const self: DedicatedWorkerGlobalScope;

/** Answers the page for the core in this worker. */
export function serve(core: Worker): void {
  const relay = connectRelay(core, (message) => {
    self.postMessage(message, buffersIn(message));
  });
  self.onmessage = (e: MessageEvent<ToEngine>) => {
    relay.fromPage(e.data);
  };
}
