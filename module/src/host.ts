/// <reference lib="webworker" />
import { createEngine, type EngineHost } from './engine';
import type { ToEngine } from '../../interface/protocol';
import { buffersIn } from './relay';

declare const self: DedicatedWorkerGlobalScope;

export function serveEngine(load: EngineHost['load']): void {
  const channel = new MessageChannel();
  const host: EngineHost = {
    cores: self.navigator.hardwareConcurrency,
    post: (message) => {
      self.postMessage(message, buffersIn(message));
    },
    load,
    // setTimeout would wait at least 4 ms.
    pause: () =>
      new Promise((resolve) => {
        channel.port1.onmessage = () => {
          resolve();
        };
        channel.port2.postMessage(null);
      }),
  };
  const handle = createEngine(host);
  self.onmessage = (e: MessageEvent<ToEngine>) => {
    handle(e.data);
  };
}
