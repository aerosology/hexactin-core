/// <reference lib="webworker" />
/** In a worker of its own, so that the one that asks can always answer the page. */
import type { DesignState } from '../../../interface/protocol';
import { Distribution, type Distributed, type Found, type Goal } from './distribution';

declare const self: DedicatedWorkerGlobalScope;

export type ToWorker = { readonly zones: Uint8Array; readonly goal: Goal; readonly from: Pick<DesignState, 'design' | 'asymptotes'> | undefined } | { readonly found: Found };
export type FromWorker = Float64Array<ArrayBuffer> | Distributed | { readonly error: string };

let distribution: Distribution | null = null;

function answer(data: ToWorker): void {
  try {
    if ('zones' in data) {
      distribution = new Distribution(data.zones, data.goal, data.from);
      const design = distribution.first();
      self.postMessage(design, [design.buffer]);
      return;
    }
    if (!distribution) throw new Error('there is no design');
    const next = distribution.next(data.found);
    self.postMessage(next, [next.design.buffer, ...(next.asymptotes ? [next.asymptotes.buffer] : [])]);
  } catch (e) {
    self.postMessage({ error: e instanceof Error ? e.message : String(e) } satisfies FromWorker);
  }
}
self.onmessage = ({ data }: MessageEvent<ToWorker>) => {
  answer(data);
};
