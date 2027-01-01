/// <reference lib="webworker" />
/** In a worker of its own, as `../load-cases/distribution.worker.ts`. */
import type { Moved } from './displace';
import { OnGrid, type Answer, type Placed, type Question } from './on-grid';

declare const self: DedicatedWorkerGlobalScope;

export type ToWorker = Placed | (Moved & { readonly atLeast: number });
export type FromWorker = Question | Answer | { readonly error: string };

let search: OnGrid | null = null;

function answer(data: ToWorker): void {
  try {
    let next: Question | Answer;
    if ('volumes' in data) {
      search = new OnGrid(data);
      next = search.first();
    } else {
      if (!search) throw new Error('there is no part');
      next = search.next(data);
    }
    self.postMessage(next, 'forces' in next ? next.forces.map(({ buffer }) => buffer) : next.vibrations.map(({ shape }) => shape.buffer));
  } catch (e) {
    self.postMessage({ error: e instanceof Error ? e.message : String(e) } satisfies FromWorker);
  }
}
self.onmessage = ({ data }: MessageEvent<ToWorker>) => {
  answer(data);
};
