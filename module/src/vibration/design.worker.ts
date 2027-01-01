/// <reference lib="webworker" />
/** In a worker of its own, as `../load-cases/distribution.worker.ts`. */
import { DesignSearch, type Asked, type Level, type PlacedDesign, type Slowest } from './design';
import type { Moved } from './displace';

declare const self: DedicatedWorkerGlobalScope;

export type ToWorker = { readonly placed: PlacedDesign } | { readonly densities: Float32Array } | { readonly volumes: Float32Array } | Moved;
export type FromWorker = Asked | Level | Slowest | { readonly ready: true } | { readonly error: string };

let search: DesignSearch | null = null;

function answer(data: ToWorker): void {
  try {
    if ('placed' in data) {
      search = new DesignSearch(data.placed);
      self.postMessage({ ready: true } satisfies FromWorker);
      return;
    }
    if (!search) throw new Error('there is no part');
    const next = 'densities' in data ? search.first(data.densities) : 'volumes' in data ? search.finished(data.volumes) : search.next(data);
    self.postMessage(next, 'forces' in next ? next.forces.map(({ buffer }) => buffer) : 'slowest' in next ? [] : [next.byDensity.buffer, ...next.displacements.map(({ buffer }) => buffer)]);
  } catch (e) {
    self.postMessage({ error: e instanceof Error ? e.message : String(e) } satisfies FromWorker);
  }
}
self.onmessage = ({ data }: MessageEvent<ToWorker>) => {
  answer(data);
};
