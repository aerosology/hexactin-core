import { Distribution } from '../../src/load-cases/distribution';
import type { FromWorker, ToWorker } from '../../src/load-cases/distribution.worker';
import type { DistributionWorker } from '../../src/load-cases/optimizer';

/** As the browser runs it, but on this thread. */
export function createWorker(): DistributionWorker & { ended: boolean } {
  let distribution: Distribution | null = null;
  const worker: DistributionWorker & { ended: boolean } = {
    ended: false, onmessage: null, onerror: null,
    postMessage(sent: ToWorker, transfer) {
      const data = structuredClone(sent, { transfer });
      let answer: FromWorker;
      try {
        if ('zones' in data) answer = (distribution = new Distribution(data.zones, data.goal, data.from)).first();
        else answer = distribution?.next(data.found) ?? { error: 'there is no design' };
      } catch (e) {
        answer = { error: (e as Error).message };
      }
      queueMicrotask(() => worker.onmessage?.({ data: answer } as MessageEvent<FromWorker>));
    },
    terminate() { worker.ended = true; },
  };
  return worker;
}
