/** The natural frequencies of the designs of an optimizer. Needs the engine after each `evaluate`, until it has answered. */
import type { Engine } from '../../../interface/client';
import type { CarriedMass } from '../../../interface/cases';
import type { AnalyzePartSpec } from '../../../interface/protocol';
import { ask, cancelled } from './ask';
import { areHeld, placeComponents, withOnePull } from './components';
import type { FromWorker, ToWorker } from './design.worker';
import { buffersOf, displace } from './displace';
import type { Component } from './masses';

/** In units that fit each other, as in `Swinging` of `interface/cases.ts`. */
export interface SwingingPart extends Omit<AnalyzePartSpec, 'kind' | 'mesh' | 'symmetry' | 'half'> {
  readonly components: readonly CarriedMass[];
  /** Mass per volume. */
  readonly density: number;
}

export interface DesignFrequency {
  /** Of the slowest vibration. */
  readonly frequency: number;
  /** 1 / ω², a little above that of the slowest one where others are nearly as slow. */
  readonly level: number;
  /** Of the level, with respect to each value of the design. */
  readonly derivative: Float64Array;
  /** How often the engine was asked for movements. */
  readonly rounds: number;
}

type Answer = Exclude<FromWorker, { error: string }>;

const frequencyOf = (value: number): number => 1 / (2 * Math.PI * Math.sqrt(value));

const startWorker = (): Worker => new Worker(new URL('./design.worker.ts', import.meta.url), { type: 'module', name: 'vibration' });

export class DesignFrequencies {
  private constructor(private readonly engine: Engine, private readonly worker: Worker, private readonly components: readonly Component[]) {}

  /** The engine has another part afterwards. */
  static async of(engine: Engine, { components, density, ...part }: SwingingPart, signal: AbortSignal, start = startWorker): Promise<DesignFrequencies> {
    const { grid } = part;
    await engine.run({ ...withOnePull(part, components), kind: 'analyze-part' }, { signal });
    const nodes = grid.cells.reduce((count, n) => count * (n + 1), 1);
    const { result: { volumes, filled } } = await engine.run({ kind: 'place-density', density: new Float32Array(nodes).fill(1), level: 0.5 }, { signal });
    const carried = await placeComponents(engine, part, components, { signal });
    if (signal.aborted) throw cancelled();
    const worker = start();
    const placed = { grid, volumes, filled, density, components: carried };
    try {
      await ask<Answer>(worker, { placed } satisfies ToWorker, [], signal);
    } catch (e) {
      worker.terminate();
      throw e;
    }
    return new DesignFrequencies(engine, worker, carried);
  }

  /** `densities`: those that `evaluate` returned for the design that the engine has. What bolts touch is as under its first load. */
  async of(densities: Float32Array, signal: AbortSignal): Promise<DesignFrequency> {
    const { answer, rounds } = await this.search({ densities }, signal);
    if (!('level' in answer)) throw new Error('no frequency was found');
    const { values, level, displacements, weights, byDensity } = answer;
    const { result: { derivative } } = await this.engine.run({ kind: 'differentiate', displacements, weights, byDensity }, { signal });
    return { frequency: frequencyOf(values[0] ?? NaN), level, derivative, rounds };
  }

  /**
   * Of the finished part that the newest design makes, solid where its density exceeds `level`; the engine has no design afterwards. Null
   * where a component is no longer joined to a support; an error of the core where nothing of the part is left that holds a load or a component.
   */
  async ofFinished(densities: Float32Array, level: number, signal: AbortSignal): Promise<number | null> {
    const { result: { volumes } } = await this.engine.run({ kind: 'place-density', density: densities, level }, { signal });
    if (!areHeld(this.components, volumes)) return null;
    const { answer } = await this.search({ volumes }, signal);
    if (!('slowest' in answer)) throw new Error('no frequency was found');
    return frequencyOf(answer.slowest);
  }

  private async search(question: Extract<ToWorker, { densities: unknown } | { volumes: unknown }>, signal: AbortSignal): Promise<{ readonly answer: Answer; readonly rounds: number }> {
    let answer = await ask<Answer>(this.worker, question satisfies ToWorker, [], signal);
    let rounds = 0;
    for (; 'forces' in answer; rounds++) {
      const moved = await displace(this.engine, answer.forces, 0, 'roughly', signal);
      answer = await ask<Answer>(this.worker, moved satisfies ToWorker, buffersOf(moved), signal);
    }
    return { answer, rounds };
  }

  dispose(): void {
    this.worker.terminate();
  }
}
