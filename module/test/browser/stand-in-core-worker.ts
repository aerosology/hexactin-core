/// <reference lib="webworker" />
import { serveEngine } from '../../src/host';
import { createStandIn } from '../support/stand-in-core';

declare const self: DedicatedWorkerGlobalScope;

serveEngine(({ build }) =>
  Promise.resolve({ core: createStandIn({ shared: self.crossOriginIsolated && build !== 'single', stepMs: Number(self.name) }).core }),
);
