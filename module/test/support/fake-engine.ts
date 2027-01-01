/** Answers the jobs that an optimization for a natural frequency needs beside that itself: bars side by side, one for each cell, and at either end more of one of two loads. */
import { EngineError, type Engine, type EngineStatus, type Finished, type RunOptions } from '../../../interface/client';
import type { Effect, JobKind, JobResult, JobSpec } from '../../../interface/protocol';

const STATUS: EngineStatus = { state: 'ready', capabilities: { name: 'fake', version: 'fake', license: '', source: '', build: 'single', threads: 1, cores: 1 } };

export class FakeEngine implements Engine {
  private analyzed: JobSpec<'analyze-part'> | null = null;
  /** The last one evaluated, and how many have been. */
  design: Float64Array = new Float64Array();
  evaluated = 0;

  constructor(private readonly options: { readonly msPerIteration?: number } = {}) {}

  readonly getStatus = (): EngineStatus => STATUS;
  readonly subscribe = (): (() => void) => () => undefined;
  stop(): void { /* no job here can stop */ }
  setGraphics(): void { /* it has none */ }
  setThreads(): void { /* it has one */ }
  dispose(): void { this.analyzed = null; }

  async run<K extends JobKind>(spec: JobSpec<K> & { readonly kind: K }, { signal }: RunOptions<K> = {}): Promise<Finished<K>> {
    if (spec.kind === 'evaluate') await new Promise((resolve) => setTimeout(resolve, this.options.msPerIteration ?? 0));
    if (signal?.aborted) {
      this.analyzed = null;
      throw new EngineError('cancelled', 'cancelled');
    }
    return { result: this.answer(spec), ms: 1 };
  }

  private answer(spec: JobSpec): JobResult {
    if (spec.kind === 'analyze-part') {
      this.analyzed = spec;
      return { kind: 'analyze-part', zones: new Uint8Array(spec.grid.cells.reduce((count, n) => count * n, 1)) };
    }
    if (!this.analyzed) throw new EngineError('bad-input', 'there is no part that was placed for this');
    const { grid, conditions, loads = [[]] } = this.analyzed;
    const nodes = grid.cells.reduce((count, n) => count * (n + 1), 1);
    switch (spec.kind) {
      case 'evaluate': {
        const design = structuredClone(spec.design, { transfer: [spec.design.buffer] }); // like the real engine
        this.design = design;
        this.evaluated++;
        const count = design.length;
        const volume = design.reduce((sum, x) => sum + x, 0) / count;
        const needed = (n: number, i: number) => (n % 2 ? i + 1 : count - i) / count;
        return {
          kind: 'evaluate', volume, volumeDerivative: design.map(() => 1 / count), density: new Float32Array(nodes).fill(volume), solverIterations: 12,
          loads: loads.map((_, n) => ({ compliance: design.reduce((sum, x, i) => sum + needed(n, i) / x, 0), complianceDerivative: design.map((x, i) => -needed(n, i) / x / x) })),
        };
      }
      case 'deform':
        return {
          kind: 'deform',
          loads: loads.map((acting, n) => ({
            stress: new Float32Array(nodes).fill(n + 1), displacement: new Float32Array(3 * nodes),
            effects: conditions.map((c, i): Effect => (c.type === 'force' ? { type: 'moved', center: [0, 0, 0], displacement: [0, 0, 0], force: acting.includes(i) ? c.force : [0, 0, 0] } : { type: 'none' })),
          })),
        };
      default:
        throw new Error(`the fake engine does not know ${spec.kind}`);
    }
  }
}
