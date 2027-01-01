/**
 * Stands between the page and the relay. Most messages only pass. Natural frequencies, buckling, and of several load cases the worst or a
 * limited stress in each are jobs that ask the core many times: their parts run here, one after the other, and the page sees one job.
 */
import type { EngineWorker } from '../../interface/client';
import { INTERFACE, type Capabilities, type FromEngine, type Issue, type JobId, type JobKind, type JobProgress, type JobResult, type JobSpec, type ToEngine } from '../../interface/protocol';
import { messageOf } from './issue';
import { buffersIn } from './relay';

/** What `conducted.ts` does, which is loaded with the first such job. */
export interface Conducted {
  run(spec: JobSpec, options: { readonly signal: AbortSignal; readonly onProgress: (progress: JobProgress) => void }): Promise<JobResult>;
  /** Whether `resume` goes on with a run of these jobs. */
  canResume(): boolean;
  stop(): void;
  /** The core gets another part or design, or loses its own. */
  forget(): void;
}

/** The ids of the page rise from 1; those of the parts lie above, as the core tells jobs apart by them. */
const OWN = 2 ** 31;

/** These replace what the core has of a run. */
const REPLACING: readonly JobKind[] = ['optimize', 'optimize-part', 'analyze-part', 'place-density'];

/** The core finds the mean of load cases by itself. */
const isConducted = (spec: JobSpec): boolean =>
  spec.kind === 'find-frequencies' || spec.kind === 'find-buckling' ||
  (spec.kind === 'optimize-part' && (spec.vibration !== undefined || (spec.cases !== undefined && (Boolean(spec.worst) || spec.parameters.maxStress !== undefined))));

export function createConductor(
  toPage: (message: FromEngine, moved?: Transferable[]) => void,
  toRelay: (message: ToEngine, moved?: Transferable[]) => void,
  load: (core: () => EngineWorker) => Promise<Conducted>,
) {
  let capabilities: Capabilities | null = null;
  let conducted: Conducted | null = null;
  let current: { readonly id: JobId; readonly abort: AbortController; isStopped: boolean } | null = null;
  /** The job of the page that the core has. */
  let passed: JobId = 0;
  /** Kept, since they may arrive before their job. */
  let [cancelId, stopId]: [JobId, JobId] = [0, 0];
  /** The job whose last density the page has not taken yet. */
  let unread: JobId = 0;
  let toParts: EngineWorker['onmessage'] = null;

  /** The core as the parts see it. It is there already, and the page starts a new one when it fails. */
  const core = (): EngineWorker => ({
    get onmessage() {
      return toParts;
    },
    set onmessage(listener) {
      toParts = listener;
    },
    onerror: null,
    postMessage: (message, moved = []) => {
      if (message.type === 'init') {
        if (capabilities) toParts?.({ data: { type: 'ready', interface: INTERFACE, capabilities } } as MessageEvent<FromEngine>);
      } else toRelay({ ...message, id: OWN + message.id }, moved);
    },
    terminate: () => undefined,
  });

  async function conduct(id: JobId, spec: JobSpec): Promise<void> {
    const job = { id, abort: new AbortController(), isStopped: stopId === id };
    current = job;
    if (cancelId === id) job.abort.abort();
    const start = performance.now();
    try {
      conducted ??= await load(core);
      const running = conducted.run(spec, {
        signal: job.abort.signal,
        onProgress: (progress) => {
          const density = 'density' in progress && progress.density && unread !== id ? copied(progress.density) : null;
          if (density) unread = id;
          toPage({ type: 'progress', id, progress: 'density' in progress ? { ...progress, density } : progress });
        },
      });
      if (job.isStopped) conducted.stop();
      const result = await running;
      current = null;
      // A run keeps its arrays, to go on with them.
      toPage({ type: 'done', id, result, ms: performance.now() - start }, conducted.canResume() ? [] : buffersIn(result));
    } catch (e) {
      current = null;
      toPage({ type: 'failed', id, issue: issueOf(e) });
    }
  }

  return {
    fromPage(message: ToEngine): void {
      switch (message.type) {
        case 'start': {
          const { id, spec } = message;
          if (current) {
            toPage({ type: 'failed', id, issue: { code: 'busy', message: 'another job is running' } });
            return;
          }
          if (isConducted(spec) && !capabilities) {
            toPage({ type: 'failed', id, issue: { code: 'unavailable', message: 'the engine is not ready' } });
            return;
          }
          if (!passed && (isConducted(spec) || (spec.kind === 'resume' && conducted?.canResume()))) {
            void conduct(id, spec);
            return;
          }
          if (!passed) {
            passed = id;
            if (REPLACING.includes(spec.kind)) conducted?.forget();
          }
          break;
        }
        case 'cancel':
          cancelId = message.id;
          if (current?.id === message.id) {
            current.abort.abort();
            return;
          }
          break;
        case 'stop':
          stopId = message.id;
          if (current?.id === message.id) {
            current.isStopped = true;
            conducted?.stop();
            return;
          }
          break;
        case 'density-read':
          if (message.id === unread) {
            unread = 0;
            return;
          }
      }
      toRelay(message);
    },

    fromRelay(message: FromEngine): void {
      if (message.type === 'ready') ({ capabilities } = message);
      if ('id' in message) {
        if (message.id > OWN) {
          toParts?.({ data: { ...message, id: message.id - OWN } } as MessageEvent<FromEngine>);
          return;
        }
        if (message.type !== 'progress' && message.id === passed) passed = 0;
      }
      toPage(message);
    },
  };
}

/** As the run goes on with its own. Null without memory for it: the page gets the next one. */
function copied(density: Float32Array): Float32Array | null {
  try {
    return density.slice();
  } catch {
    return null;
  }
}

function issueOf(e: unknown): Issue {
  // The browser has errors whose `code` is a number.
  return { code: e instanceof Error && 'code' in e && typeof e.code === 'string' ? (e.code as Issue['code']) : 'crashed', message: messageOf(e) };
}
