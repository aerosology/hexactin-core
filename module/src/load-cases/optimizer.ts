/** Optimizes a part for several load cases or for its natural frequency. The solver is asked what each force does to a design; which design comes next is decided here. */
import { EngineError, type Engine, type Finished, type RunOptions } from '../../../interface/client';
import { shownFrom } from '../../../interface/protocol';
import type { AnalyzePartSpec, DesignState, Iteration, OptimizePartSpec, OptimizeResult, ResumeSpec } from '../../../interface/protocol';
import { withOnePull } from '../vibration/components';
import { DesignFrequencies, type DesignFrequency } from '../vibration/of-design';
import type { Distributed, Goal, Limit } from './distribution';
import type { FromWorker, ToWorker } from './distribution.worker';
import { DOES_NOT_FIT } from './moving-asymptotes';
import { average, orbitsOf } from './symmetry';

/** One that needs this optimizer. */
export type CasesSpec = OptimizePartSpec & Required<Pick<OptimizePartSpec, 'cases'>>;
/** What it always returns. */
export type CasesResult = OptimizeResult & Required<Pick<OptimizeResult, 'deformations'>>;

/** The part of a `Worker` that is used here. */
export interface DistributionWorker {
  onmessage: ((e: MessageEvent<FromWorker>) => void) | null;
  onerror: ((e: ErrorEvent) => void) | null;
  postMessage(message: ToWorker, transfer: Transferable[]): void;
  terminate(): void;
}
const startWorker = (): DistributionWorker => new Worker(new URL('./distribution.worker.ts', import.meta.url), { type: 'module', name: 'load-cases' });

/** As often as the core reports an optimization of its own, in ms. */
const BETWEEN_REPORTS = 50;

interface Swinging {
  readonly frequencies: DesignFrequencies;
  readonly orbits: Uint32Array;
  /** The engine loses it where nothing of a finished part is left. */
  readonly analysis: AnalyzePartSpec;
  /** 1 / ω² that the finished part may have at most; null where the frequency is to become as high as possible. */
  readonly most: number | null;
  /** What is taken for 1 / ω² of the finished part as a share of the level of its design. */
  finished: number;
  /** Whether a finished part has held everything yet. */
  hasHeld: boolean;
}

interface Kept {
  readonly spec: CasesSpec;
  readonly worker: DistributionWorker;
  state: DesignState;
  /** Null where the frequency does not matter. */
  readonly swinging: Swinging | null;
  /** Null before the first iteration. */
  last: CasesResult | null;
}

/**
 * With a β below this a design has too much of a density between for a finished part that says anything. Above it the densities follow the design more and more
 * steeply, by about β / 2, and `STEP` is what one iteration may change them by: otherwise so much vanishes at once that the part falls apart.
 */
const SHARP = 8;
const STEP = 0.2;
/** The limit follows that by this factor at most each time. A strut that the finished part lacks and has again changes it more than the next designs can follow, and they would swing around it. */
const FOLLOWS = 1.1;
/** By this as long as no finished part has held everything: until then there is nothing to follow. */
const CATCHES = 1.3;
/** So many iterations follow the last one at most, until a finished part carries its loads or has the frequency asked for: a run may end just when a thin strut is missing. None after fewer than these. */
const MORE = 30;
/** Of 1 / ω², 1 % of the frequency. */
const CLOSE = 1.02;
/** So often, in iterations, a design is compared with its finished part. */
const COMPARED = 3;

const limitOf = ({ finished }: Swinging, { level, derivative }: DesignFrequency, most: number): Limit => {
  const share = finished / most;
  return { value: share * level, derivative: Float64Array.from(derivative, (x) => share * x) };
};

/**
 * Brings the limit closer to what the finished part is, and makes it stricter where that holds nothing. Not any further while the design has not reached the limit
 * as it is: it would run ahead and have to come back. Returns whether it has changed.
 */
function follow(swinging: Swinging, { level }: DesignFrequency, most: number, frequency: number | null): boolean {
  const { finished: before } = swinging;
  swinging.hasHeld ||= frequency !== null;
  const wanted = frequency === null ? Infinity : 1 / (2 * Math.PI * frequency) ** 2 / level;
  const reached = (before * level) / most;
  if (wanted > before ? reached > CLOSE : reached < 1 / CLOSE) return false;
  swinging.finished = Math.min(Math.max(wanted, before / FOLLOWS), before * (swinging.hasHeld ? FOLLOWS : CATCHES));
  return true;
}

/** Of a finished part, where a least frequency is asked for. */
const isTooSlow = ({ most }: Swinging, frequency: number | null | undefined): boolean => most !== null && !(1 / (2 * Math.PI * (frequency ?? 0)) ** 2 <= CLOSE * most);

const cancelled = () => new EngineError('cancelled', 'cancelled');

function ask(worker: DistributionWorker, question: ToWorker, signal: AbortSignal | undefined): Promise<FromWorker> {
  const { promise, resolve, reject } = Promise.withResolvers<FromWorker>();
  const abort = () => {
    reject(cancelled());
  };
  signal?.addEventListener('abort', abort);
  worker.onmessage = ({ data }) => {
    if ('error' in data) reject(new EngineError(data.error === DOES_NOT_FIT ? 'bad-input' : 'crashed', data.error));
    else resolve(data);
  };
  worker.onerror = (e) => {
    reject(new EngineError('unavailable', e.message || 'a part of the core could not be loaded'));
  };
  const moved = 'found' in question ? [question.found.volumeDerivative.buffer, ...question.found.loads.flatMap(({ complianceDerivative, stress }) => [complianceDerivative.buffer, ...(stress ? [stress.meanDerivative.buffer] : [])])] : [];
  worker.postMessage(question, moved);
  return promise.finally(() => signal?.removeEventListener('abort', abort));
}

export class CasesOptimizer {
  private kept: Kept | null = null;
  private stopping = false;

  constructor(private readonly engine: Engine, private readonly start: () => DistributionWorker = startWorker, private readonly startSwinging?: () => Worker) {}

  /** Like an optimization of the core. `resume` goes on with the last run as long as the engine has done nothing else than that. */
  async run(spec: CasesSpec | ResumeSpec, options: RunOptions<'optimize-part'> = {}): Promise<Finished<'optimize-part'> & { readonly result: CasesResult }> {
    this.stopping = false;
    const began = performance.now();
    try {
      const kept = 'cases' in spec ? await this.place(spec, options.signal) : this.kept;
      if (!kept) throw new EngineError('bad-input', 'there is no run to go on with');
      const result = await this.iterate(kept, 'cases' in spec ? spec.parameters.maxIterations : spec.maxIterations, options);
      return { result, ms: performance.now() - began };
    } catch (e) {
      this.forget();
      throw e;
    }
  }

  /** Ends the run after its iteration, at the earliest after the first one. */
  stop(): void {
    this.stopping = true;
  }

  /** Whether there is a run that `resume` goes on with. */
  canResume(): boolean {
    return this.kept?.last != null;
  }

  forget(): void {
    this.kept?.worker.terminate();
    this.kept?.swinging?.frequencies.dispose();
    this.kept = null;
  }

  private async place(spec: CasesSpec, signal: AbortSignal | undefined): Promise<Kept> {
    this.forget();
    const { cases, worst = false, from, parameters, vibration, ...part } = spec;
    const { penalty, epsilon, filterRadius, bendingModes, volumeFraction, moveLimit } = parameters;
    const { symmetry = [], ...whole } = part;
    const analyzed = { loads: cases.map(({ forces }) => forces), parameters: { penalty, epsilon, filterRadius, ...(bendingModes && { bendingModes }) } };
    const either = signal ?? new AbortController().signal;
    const swinging = vibration && { components: vibration.masses, density: vibration.massDensity };
    const frequencies = swinging ? await DesignFrequencies.of(this.engine, { ...whole, ...analyzed, ...swinging }, either, this.startSwinging) : null;
    const worker = this.start();
    // A symmetric part also swings in ways that are not, so all of it is computed.
    const orbits = symmetry.length ? orbitsOf(part.grid, symmetry) : new Uint32Array();
    const analysis: AnalyzePartSpec = { ...(swinging ? withOnePull({ ...whole, ...analyzed }, swinging.components) : { ...part, ...analyzed }), kind: 'analyze-part' };
    const least = vibration?.leastFrequency;
    const most = least === undefined ? null : 1 / (2 * Math.PI * least) ** 2;
    this.kept = { spec, worker, swinging: frequencies && { frequencies, orbits, analysis, most, finished: from?.finished ?? 1, hasHeld: false }, state: { design: new Float64Array(), iterations: from?.iterations ?? 0, beta: from?.beta ?? 1 }, last: null };
    const { result: { zones } } = await this.engine.run(analysis, { signal: either });
    const goal: Goal = {
      // An allowed stress holds in each of them alike.
      weights: swinging ? [1] : cases.map(({ weight }) => (parameters.maxStress === undefined ? weight : 1)), volumeFraction, moveLimit, weighs: swinging !== undefined || part.conditions.some(({ type }) => type === 'body-force'),
      aim: most !== null ? 'volume' : parameters.maxStress !== undefined ? 'product' : worst && !swinging ? 'worst' : 'mean', limits: parameters.maxStress !== undefined ? cases.length : most === null ? 0 : 1,
    };
    const design = (await ask(worker, { zones, goal, from }, signal)) as Float64Array<ArrayBuffer>;
    this.kept.state = { ...this.kept.state, design };
    return this.kept;
  }

  private async iterate(kept: Kept, limit: number, { signal, onProgress }: RunOptions<'optimize-part'>): Promise<CasesResult> {
    const { spec: { cases, parameters: { betaInterval, betaMax, tolerance, volumeFraction, moveLimit, maxStress } }, worker, swinging } = kept;
    if (kept.last && kept.state.iterations >= limit) return { ...kept.last, ended: 'max-iterations', iterations: [] };
    let iterations: Iteration[] = [];
    let reported = performance.now();
    const options = { ...(signal && { signal }) };
    const [began, sharp] = [kept.state.iterations, Math.min(SHARP, betaMax)];
    let isOther = false;
    let isFirst = true;
    for (;;) {
      if (signal?.aborted) throw cancelled();
      const number = kept.state.iterations + 1;
      const beta = number % betaInterval === 0 && kept.state.beta < betaMax ? 2 * kept.state.beta : kept.state.beta;
      const isSharper = beta !== kept.state.beta;
      const isSharp = beta >= sharp;
      const step = swinging?.most || maxStress !== undefined ? Math.min(moveLimit, (2 * STEP) / beta) : moveLimit;
      // The finished part takes a solution of its own for each load case. Between, its stress follows that of the design.
      const isLookedAt = isSharp && (isFirst || isSharper || number % COMPARED === 0 || number >= limit);
      isFirst = false;
      // A copy, as the engine takes it away and the page may have the state.
      const { result: found } = await this.engine.run({ kind: 'evaluate', design: kept.state.design.slice(), beta, ...(maxStress !== undefined && { stress: { finished: isLookedAt } }) }, options);
      const { volume, volumeDerivative, density, meshDensity, solverIterations, threads, graphics } = found;
      const swings = swinging && (await this.swingsOf(swinging, density, volumeDerivative, signal));
      const loads = swings ? [{ compliance: swings.level, complianceDerivative: swings.derivative }] : found.loads;
      const own = found.loads[0]?.compliance ?? 0;
      const { design, compliance, change, solid, stress, asymptotes } = (await ask(worker, { found: { loads, volume, volumeDerivative, sharper: isSharper || isOther, ...(maxStress !== undefined && { allowedStress: maxStress, moveLimit: step }), ...(swings && swinging.most !== null && { limits: [limitOf(swinging, swings, swinging.most)], moveLimit: step }) } }, signal)) as Distributed;
      if (number === 1 && solid > volumeFraction && !swinging?.most) {
        throw new EngineError('bad-input', 'the zones that stay solid need more material than allowed');
      }
      kept.state = { design, iterations: number, beta, ...(asymptotes && { asymptotes }), ...(swinging?.most && { finished: swinging.finished }) };
      iterations.push({ number, compliance: swings ? own : compliance, volume, change, beta, solverIterations, ...(stress !== undefined && { stress }), ...(swings && { frequency: swings.frequency }), ...(threads !== undefined && { threads }), ...(graphics && { graphics }) });
      // Before, the stress is only estimated, and a design that rests may still have far too much of it or too little.
      const isSettled = change * (moveLimit / step) < tolerance && (maxStress === undefined || (isLookedAt && stress !== undefined));
      const ended = isSettled ? 'converged' : number > limit && this.stopping ? 'stopped' : number >= limit ? 'max-iterations' : this.stopping ? 'stopped' : null;
      if (ended) {
        const { result: { loads: all } } = await this.engine.run({ kind: 'deform' }, options);
        // The last one belongs to the components.
        const deformations = swinging ? all.slice(0, cases.length) : all;
        const frequency = swinging && (await this.finished(swinging, density, signal));
        const isUnfit = maxStress !== undefined ? stress === undefined : swinging !== null && isSharp && isTooSlow(swinging, frequency);
        if (ended !== 'max-iterations' || number >= limit + MORE || limit - began < MORE || this.stopping || !isUnfit) {
          kept.last = {
            kind: 'optimize', ended, iterations, density, ...(meshDensity && { meshDensity }), deformation: deformations[0] ?? 'not-carried', deformations, state: kept.state, ...(swinging && { frequency }),
          };
          return kept.last;
        }
        isOther = swinging !== null && swings !== null && this.adapt(kept, swinging, swings, frequency);
      } else if (swings && swinging.most !== null && isSharp && (isSharper || number % COMPARED === 0)) {
        isOther = this.adapt(kept, swinging, swings, await this.finished(swinging, density, signal));
      }
      if (performance.now() - reported >= BETWEEN_REPORTS) {
        onProgress?.({ iterations, density });
        iterations = [];
        reported = performance.now();
      }
    }
  }

  /** For the next iteration, also of a run that goes on from the state. */
  private adapt(kept: Kept, swinging: Swinging, swings: DesignFrequency, frequency: number | null | undefined): boolean {
    const isOther = swinging.most !== null && follow(swinging, swings, swinging.most, frequency ?? null);
    kept.state = { ...kept.state, finished: swinging.finished };
    return isOther;
  }

  private async swingsOf({ frequencies, orbits }: Swinging, density: Float32Array, volumeDerivative: Float64Array, signal: AbortSignal | undefined): Promise<DesignFrequency> {
    const swings = await frequencies.of(density, signal ?? new AbortController().signal);
    if (orbits.length) for (const derivative of [swings.derivative, volumeDerivative]) average(derivative, orbits);
    return swings;
  }

  /** Null where the part no longer holds all that it has to. */
  private async finished({ frequencies, analysis }: Swinging, density: Float32Array, signal: AbortSignal | undefined): Promise<number | null> {
    try {
      return await frequencies.ofFinished(density, shownFrom(density), signal ?? new AbortController().signal);
    } catch (e) {
      if (!(e instanceof EngineError && (e.code === 'bad-input' || e.code === 'not-converged'))) throw e;
      await this.engine.run(analysis, { ...(signal && { signal }) });
      return null;
    }
  }
}
