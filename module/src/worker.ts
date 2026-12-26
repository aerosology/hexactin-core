/** What a page loads. The core computes in a worker of its own, so that this one can always answer. */
import { serveRelay } from './relay';

serveRelay(new Worker(new URL('./core-worker.ts', import.meta.url), { type: 'module', name: 'topo-core' }));
