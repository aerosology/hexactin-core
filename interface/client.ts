/** The page's side of the interface: runs jobs on the worker of a core and replaces one that crashed or hangs. */
import { INTERFACE, type Capabilities, type FromEngine, type Issue, type IssueCode, type JobId, type JobKind, type JobProgress, type JobResult, type JobSpec, type ToEngine } from './protocol';

export const messageOf = (e: unknown): string => (e instanceof Error ? e.message : String(e));

export type EngineStatus =
  | { readonly state: 'starting' }
  | { readonly state: 'ready'; readonly capabilities: Capabilities }
  | { readonly state: 'failed'; readonly message: string };

export class EngineError extends Error implements Issue {
  constructor(
    readonly code: IssueCode,
    message: string,
  ) {
    super(message);
    this.name = 'EngineError';
  }
}

export interface EngineWorker {
  onmessage: ((e: MessageEvent<FromEngine>) => void) | null;
  onerror: ((e: ErrorEvent) => void) | null;
  postMessage(message: ToEngine, transfer?: Transferable[]): void;
  terminate(): void;
}

export interface EngineOptions {
  readonly build?: 'single';
  /** Without it an optimization finds out itself how many are fastest; everything else uses two thirds of the logical processors. */
  readonly threads?: number;
  /** Solves grids of cubes on the graphics card, if there is one: as exact, but not the same bit for bit. */
  readonly graphics?: boolean | 'software-too';
  /** Starts the worker with the first job. */
  readonly lazy?: boolean;
  /**
   * How long a cancelled job may take to stop before its engine is replaced (default 0.9 s), which loses the open part and the
   * last optimization.
   */
  readonly graceMs?: number;
}

export interface RunOptions<K extends JobKind = JobKind> {
  /** Aborting cancels the job: the promise rejects with `cancelled` unless the job was already done. */
  readonly signal?: AbortSignal;
  readonly onProgress?: (progress: JobProgress<K>) => void;
}

export interface Finished<K extends JobKind = JobKind> {
  readonly result: JobResult<K>;
  /** Computing time inside the engine. */
  readonly ms: number;
}

export interface Engine {
  readonly getStatus: () => EngineStatus;
  readonly subscribe: (listener: () => void) => () => void;
  run<K extends JobKind>(spec: JobSpec<K> & { readonly kind: K }, options?: RunOptions<K>): Promise<Finished<K>>;
  /** Ends a running optimization after the current iteration; its promise resolves with the design reached. */
  stop(): void;
  /**
   * Starts the core anew with or without the graphics card, which loses the open part and the last optimization. Throws `busy` while
   * a job runs.
   */
  setGraphics(graphics: NonNullable<EngineOptions['graphics']>): void;
  /** Starts the core anew with so many threads, or with a free choice, which loses the same. Throws `busy` while a job runs. */
  setThreads(threads: number | undefined): void;
  dispose(): void;
}

interface CurrentJob {
  readonly id: JobId;
  readonly onProgress: ((progress: JobProgress) => void) | undefined;
  settle(outcome: Finished | EngineError): void;
}

/** The arrays of a job that the page gives away. */
function movedWith(spec: JobSpec): ArrayBufferLike[] {
  if ('bytes' in spec) return [spec.bytes];
  if ('design' in spec) return [spec.design.buffer];
  if ('byDensity' in spec) return [spec.byDensity.buffer, ...spec.displacements.map(({ buffer }) => buffer)];
  return 'forces' in spec ? spec.forces.map(({ buffer }) => buffer) : [];
}

export class EngineClient implements Engine {
  private worker: EngineWorker | null = null;
  private current: CurrentJob | null = null;
  private disposed = false;
  private lastId: JobId = 0;
  private state: EngineStatus = { state: 'starting' };
  private readonly listeners = new Set<() => void>();
  private graphics: EngineOptions['graphics'];
  private threads: number | undefined;

  constructor(
    private readonly createWorker: () => EngineWorker,
    private readonly options: EngineOptions = {},
  ) {
    this.graphics = options.graphics;
    this.threads = options.threads;
    if (!options.lazy) this.start();
  }

  readonly getStatus = (): EngineStatus => this.state;

  readonly subscribe = (listener: () => void): (() => void) => {
    this.listeners.add(listener);
    return () => this.listeners.delete(listener);
  };

  run<K extends JobKind>(spec: JobSpec<K> & { readonly kind: K }, { signal, onProgress }: RunOptions<K> = {}): Promise<Finished<K>> {
    if (this.disposed) return Promise.reject(new EngineError('unavailable', 'the engine was closed'));
    if (this.current) return Promise.reject(new EngineError('busy', 'another job is running'));
    const id = ++this.lastId;
    const { promise, resolve, reject } = Promise.withResolvers<Finished<K>>();
    let grace: ReturnType<typeof setTimeout> | undefined;
    const cancel = () => {
      if (this.state.state !== 'ready') {
        job.settle(new EngineError('cancelled', 'cancelled'));
        return;
      }
      this.worker?.postMessage({ type: 'cancel', id });
      grace = setTimeout(() => {
        job.settle(new EngineError('cancelled', 'cancelled'));
        this.start();
      }, this.options.graceMs ?? 900);
    };
    const job: CurrentJob = {
      id,
      onProgress,
      settle: (outcome) => {
        if (this.current !== job) return;
        this.current = null;
        clearTimeout(grace);
        signal?.removeEventListener('abort', cancel);
        if (outcome instanceof EngineError) reject(outcome);
        else resolve(outcome as Finished<K>); // the engine answers a job with a result of its kind
      },
    };
    this.current = job;
    if (!this.worker && this.state.state === 'starting') this.start(); // lazy
    if (signal?.aborted) cancel();
    else signal?.addEventListener('abort', cancel);
    void this.whenStarted().then((status) => {
      if (this.current !== job) return;
      if (status.state !== 'ready') {
        job.settle(new EngineError('unavailable', status.message));
        return;
      }
      try {
        this.worker?.postMessage({ type: 'start', id, spec }, movedWith(spec));
      } catch (e) {
        // For example a file's bytes that were already moved to an engine.
        job.settle(new EngineError('bad-input', messageOf(e)));
      }
    });
    return promise;
  }

  stop(): void {
    if (this.current) this.worker?.postMessage({ type: 'stop', id: this.current.id });
  }

  setGraphics(graphics: NonNullable<EngineOptions['graphics']>): void {
    if (this.current) throw new EngineError('busy', 'another job is running');
    if (this.disposed || graphics === (this.graphics ?? false)) return;
    this.graphics = graphics;
    if (this.worker) this.start(); // a lazy one starts with it
  }

  setThreads(threads: number | undefined): void {
    if (this.current) throw new EngineError('busy', 'another job is running');
    if (this.disposed || threads === this.threads) return;
    this.threads = threads;
    if (this.worker) this.start();
  }

  dispose(): void {
    this.disposed = true;
    this.current?.settle(new EngineError('cancelled', 'the engine was closed'));
    this.stopWorker();
    this.listeners.clear();
  }

  private setStatus(status: EngineStatus): void {
    this.state = status;
    for (const listener of [...this.listeners]) listener();
  }

  private whenStarted(): Promise<Exclude<EngineStatus, { state: 'starting' }>> {
    return new Promise((resolve) => {
      const check = () => {
        if (this.state.state === 'starting') return;
        unsubscribe();
        resolve(this.state);
      };
      const unsubscribe = this.subscribe(check);
      check();
    });
  }

  private stopWorker(): void {
    if (!this.worker) return;
    this.worker.onmessage = null;
    this.worker.onerror = null;
    this.worker.terminate();
    this.worker = null;
  }

  private start(): void {
    this.stopWorker();
    this.setStatus({ state: 'starting' });
    const worker = this.createWorker();
    this.worker = worker;
    worker.onmessage = (e) => {
      this.receive(e.data);
    };
    worker.onerror = (e) => {
      this.crashed(e.message || 'the engine could not be loaded');
    };
    const { build } = this.options;
    const { graphics, threads } = this;
    worker.postMessage({ type: 'init', ...(build && { build }), ...(threads !== undefined && { threads }), ...(graphics && { graphics }) });
  }

  private crashed(message: string): void {
    if (this.state.state === 'starting') {
      // An engine that never ran would only fail again.
      this.stopWorker();
      this.setStatus({ state: 'failed', message });
      return;
    }
    this.current?.settle(new EngineError('crashed', message));
    this.start();
  }

  private receive(message: FromEngine): void {
    if (message.type === 'ready') {
      if (message.interface !== INTERFACE) {
        this.crashed(`the core speaks version ${String(message.interface)} of the interface, this page version ${String(INTERFACE)}`);
        return;
      }
      this.setStatus({ state: 'ready', capabilities: message.capabilities });
      return;
    }
    if (message.type === 'fatal') {
      this.crashed(message.message);
      return;
    }
    const job = this.current;
    if (job?.id !== message.id) return;
    if (message.type === 'progress') {
      const { progress } = message;
      if ('density' in progress && progress.density) this.worker?.postMessage({ type: 'density-read', id: job.id });
      job.onProgress?.(progress);
    } else if (message.type === 'done') job.settle({ result: message.result, ms: message.ms });
    else job.settle(new EngineError(message.issue.code, message.issue.message));
  }
}
