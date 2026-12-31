/// <reference lib="webworker" />
import { chosenThreads, defaultThreads, loadSingle, loadThreaded, type LoadedCore } from './core-load';
import { startGraphics } from './graphics';
import { serveEngine } from './host';
import { messageOf } from './issue';

declare const self: DedicatedWorkerGlobalScope;

serveEngine(async ({ build, threads, graphics }) => {
  if (build === 'single' || !self.crossOriginIsolated) return { core: await loadSingle(), graphicsError: 'without shared memory the graphics card cannot be used' };
  let core: LoadedCore;
  try {
    const cores = self.navigator.hardwareConcurrency;
    core = await (threads === undefined ? loadThreaded(defaultThreads(cores), cores) : loadThreaded(chosenThreads(cores, threads)));
  } catch (e) {
    return { core: await loadSingle(), note: `The threads could not be started: ${String(e)}` };
  }
  if (!graphics) return { core };
  try {
    return { core: { ...core, graphics: await startGraphics(core.memory, graphics === 'software-too') } };
  } catch (e) {
    return { core, graphicsError: messageOf(e) };
  }
});
