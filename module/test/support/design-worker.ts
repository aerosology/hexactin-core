import { DesignSearch } from '../../src/vibration/design';
import type { FromWorker, ToWorker } from '../../src/vibration/design.worker';

/** As the browser runs it, but on this thread. */
export function createDesignWorker(): Worker {
  let search: DesignSearch | null = null;
  const answerTo = (data: ToWorker): FromWorker => {
    if ('placed' in data) {
      search = new DesignSearch(data.placed);
      return { ready: true };
    }
    if (!search) return { error: 'there is no part' };
    return 'densities' in data ? search.first(data.densities) : 'volumes' in data ? search.finished(data.volumes) : search.next(data);
  };
  const worker = {
    onmessage: null as ((e: { data: FromWorker }) => void) | null, onerror: null,
    postMessage(sent: ToWorker, transfer: Transferable[]) {
      const data = structuredClone(sent, { transfer });
      queueMicrotask(() => worker.onmessage?.({ data: answerTo(data) }));
    },
    terminate() { /* nothing runs */ },
  };
  return worker as unknown as Worker;
}
