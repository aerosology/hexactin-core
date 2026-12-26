/** What the page loads, with the stand-in for the core. Its name is the milliseconds per step. */
import { serveRelay } from '../../src/relay';

serveRelay(new Worker(new URL('./stand-in-core-worker.ts', import.meta.url), { type: 'module', name: self.name }));
