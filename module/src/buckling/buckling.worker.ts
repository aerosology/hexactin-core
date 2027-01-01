/// <reference lib="webworker" />
/** In a worker of its own, as `../load-cases/distribution.worker.ts`. */
import type { Moved } from '../vibration/displace';
import { withLoaded, type Held } from './loaded';
import { OnGrid, type Answer, type Placed, type Question } from './on-grid';

declare const self: DedicatedWorkerGlobalScope;

/** First the density with the loads, then the part, then what its forces do. */
export type ToWorker = { readonly density: Float32Array; readonly level: number; readonly loads: readonly Float32Array[] } | Placed | (Moved & { readonly atLeast: number });
export type FromWorker = Held | Question | Answer;

let search: OnGrid | null = null;

const buffersOf = (answer: FromWorker): Transferable[] =>
  ('loads' in answer ? [...answer.loads, ...(answer.solid ? [answer.solid] : [])] : 'forces' in answer ? answer.forces : answer.done.flatMap(({ shape, strain }) => [shape, strain])).map(({ buffer }) => buffer);

function answerTo(data: ToWorker): FromWorker {
  if ('density' in data) return withLoaded(data.density, data.level, data.loads);
  if ('filled' in data) {
    search = new OnGrid(data);
    return search.first();
  }
  if (!search) throw new Error('there is no part');
  return search.next(data);
}

self.onmessage = ({ data }: MessageEvent<ToWorker>) => {
  try {
    const answer = answerTo(data);
    self.postMessage(answer, buffersOf(answer));
  } catch (e) {
    self.postMessage({ error: e instanceof Error ? e.message : String(e) });
  }
};
