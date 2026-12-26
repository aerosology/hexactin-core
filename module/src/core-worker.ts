/// <reference lib="webworker" />
import { chosenThreads, loadSingle, loadThreaded } from './core-load';
import { serveEngine } from './host';

declare const self: DedicatedWorkerGlobalScope;

serveEngine(async ({ build, threads }) => {
  if (build === 'single' || !self.crossOriginIsolated) return { core: await loadSingle() };
  try {
    return { core: await loadThreaded(chosenThreads(self.navigator.hardwareConcurrency, threads)) };
  } catch (e) {
    return { core: await loadSingle(), note: `The threads could not be started: ${String(e)}` };
  }
});
