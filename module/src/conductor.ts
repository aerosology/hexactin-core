/**
 * Stands between the page and the relay. Most messages only pass. Natural frequencies and buckling of a finished part are jobs that ask the core many times:
 * their parts run here, one after the other, and the page sees one job.
 */
import type { EngineWorker } from '../../interface/client';
import { INTERFACE, type Capabilities, type FromEngine, type Issue, type JobId, type JobProgress, type JobResult, type JobSpec, type ToEngine } from '../../interface/protocol';
import { messageOf } from './issue';
import { buffersIn } from './relay';

/** What `conducted.ts` does, which is loaded with the first such job. */
export type Conducted = (spec: JobSpec, options: { readonly signal: AbortSignal; readonly onProgress: (progress: JobProgress) => void }) => Promise<JobResult>;

/** The ids of the page rise from 1; those of the parts lie above, as the core tells jobs apart by them. */
const OWN = 2 ** 31;

const isConducted = ({ kind }: JobSpec): boolean => kind === 'find-frequencies' || kind === 'find-buckling';

export function createConductor(
  toPage: (message: FromEngine, moved?: Transferable[]) => void,
  toRelay: (message: ToEngine, moved?: Transferable[]) => void,
  load: (core: () => EngineWorker) => Promise<Conducted>,
) {
  let capabilities: Capabilities | null = null;
  let conducted: Conducted | null = null;
  let current: { readonly id: JobId; readonly abort: AbortController } | null = null;
  /** The job of the page that the core has. */
  let passed: JobId = 0;
  /** Kept, since a cancel may arrive before its job. */
  let cancelId: JobId = 0;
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
    const job = { id, abort: new AbortController() };
    current = job;
    if (cancelId === id) job.abort.abort();
    const start = performance.now();
    try {
      conducted ??= await load(core);
      const result = await conducted(spec, {
        signal: job.abort.signal,
        onProgress: (progress) => {
          toPage({ type: 'progress', id, progress });
        },
      });
      current = null;
      toPage({ type: 'done', id, result, ms: performance.now() - start }, buffersIn(result));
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
          if (!passed && isConducted(spec)) {
            void conduct(id, spec);
            return;
          }
          passed ||= id;
          break;
        }
        case 'cancel':
          cancelId = message.id;
          if (current?.id === message.id) {
            current.abort.abort();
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

function issueOf(e: unknown): Issue {
  // The browser has errors whose `code` is a number.
  return { code: e instanceof Error && 'code' in e && typeof e.code === 'string' ? (e.code as Issue['code']) : 'crashed', message: messageOf(e) };
}
