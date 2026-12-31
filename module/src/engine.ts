import type { LoadedCore } from './core-load';
import { messageOf } from './issue';
import { createJobs, type RunningJob } from './jobs';
import type { Issue, IssueCode, JobId, JobSpec, ToEngine } from '../../interface/protocol';
import type { FromCore } from './relay';

type Options = Omit<Extract<ToEngine, { type: 'init' }>, 'type'>;

export interface EngineHost {
  readonly cores: number;
  post(message: FromCore): void;
  load(options: Options): Promise<{ core: LoadedCore; note?: string; graphicsError?: string }>;
  /** Lets waiting messages be handled. */
  pause(): Promise<void>;
}

/** Also the longest wait of a message in the `single` build. */
const REPORT_MS = 50;

const ABOUT = { name: 'Hexactine Core', license: 'GPL-3.0-or-later' };
const REPOSITORY = 'https://github.com/aerosology/hexactine-core';

/** These fail the job only; the core stays usable. */
const CORE_CODES: readonly string[] = ['cancelled', 'bad-input', 'out-of-memory', 'not-converged', 'unavailable'] satisfies IssueCode[];

function issueOf(e: unknown): Issue {
  const code = e instanceof Error && CORE_CODES.includes(e.name) ? (e.name as IssueCode) : 'crashed';
  return { code, message: messageOf(e) };
}

export function createEngine(host: EngineHost): (message: ToEngine) => void {
  let core: LoadedCore | null = null;
  let createJob: ReturnType<typeof createJobs>;
  let running = false;
  /** Kept, since a stop may arrive before its job. */
  let stopId: JobId = 0;
  /** The job whose density the relay is reading, and what waits for the end of that. */
  let readId: JobId = 0;
  let onRead: () => void = () => undefined;
  const densityRead = (): Promise<void> => (readId === 0 ? Promise.resolve() : new Promise((resolve) => (onRead = resolve)));

  async function init(options: Options): Promise<void> {
    try {
      const { core: loaded, note, graphicsError = 'the threads could not be started' } = await host.load(options);
      core = loaded;
      const version = loaded.api.version();
      createJob = createJobs(loaded);
      const graphics = options.graphics && { graphics: loaded.graphics ? { name: loaded.graphics.name } : { error: graphicsError } };
      host.post({
        type: 'ready',
        capabilities: { ...ABOUT, version, source: `${REPOSITORY}/tree/v${version.split('+')[0] ?? ''}`, build: loaded.build, threads: loaded.threads, cores: host.cores, ...(note !== undefined && { note }), ...graphics },
        cancelWord: loaded.cancelWord,
      });
    } catch (e) {
      host.post({ type: 'fatal', message: messageOf(e) });
    }
  }

  async function run({ api }: LoadedCore, id: JobId, spec: JobSpec): Promise<void> {
    const start = performance.now();
    let job: RunningJob | undefined;
    try {
      job = await createJob(id, spec);
      let reported = start;
      let stopped = false;
      while (!stopped && !job.step()) {
        if (performance.now() - reported >= REPORT_MS) {
          const progress = job.progress(readId === 0);
          if ('density' in progress && progress.density) readId = id;
          host.post({ type: 'progress', id, progress });
          await host.pause();
          reported = performance.now();
        }
        stopped = stopId === id && (job.canStop?.() ?? false);
      }
      const ms = performance.now() - start;
      await densityRead();
      host.post({ type: 'done', id, result: job.result(stopped), ms });
    } catch (e) {
      const issue = issueOf(e);
      if (issue.code === 'crashed') {
        // After a trap the state of the core is unknown.
        core = null;
        host.post({ type: 'fatal', message: api.last_panic() || messageOf(e) });
        return;
      }
      host.post({ type: 'failed', id, issue });
      await densityRead();
      job?.end(true);
      return;
    }
    job.end(false);
  }

  return (message) => {
    switch (message.type) {
      case 'init':
        void init(message);
        return;
      case 'cancel':
        core?.api.cancel(message.id);
        return;
      case 'stop':
        stopId = message.id;
        return;
      case 'density-read':
        if (message.id !== readId) return;
        readId = 0;
        onRead();
        return;
      case 'start': {
        const { id, spec } = message;
        if (!core || running) {
          const issue: Issue = core ? { code: 'busy', message: 'another job is running' } : { code: 'unavailable', message: 'the engine is not ready' };
          host.post({ type: 'failed', id, issue });
          return;
        }
        running = true;
        void run(core, id, spec).finally(() => {
          running = false;
        });
      }
    }
  };
}
