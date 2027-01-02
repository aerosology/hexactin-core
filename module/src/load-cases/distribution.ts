/**
 * Distributes the material of a part whose goal is its natural frequency. The sources are in `moving-asymptotes.ts`. For all other goals the
 * core has an optimizer of its own.
 */
import type { DesignState, EvaluateResult } from '../../../interface/protocol';
import { DOES_NOT_FIT, MovingAsymptotes, type Quantity } from './moving-asymptotes';

export interface Goal {
  /** The most, without effect on the aim `volume`. */
  readonly volumeFraction: number;
  /** The most a cell changes in one step. */
  readonly moveLimit: number;
  /** What is to become small: the value of the design, or the volume, from the full part on and with a limit in each step. */
  readonly aim: 'value' | 'volume';
}

export interface Distributed {
  /** For the next step. */
  readonly design: Float64Array<ArrayBuffer>;
  /** The largest change of a cell. */
  readonly change: number;
  /** About what the zones that stay solid take, as a share of the part. */
  readonly solid: number;
  /** For `DesignState`. */
  readonly asymptotes: Float64Array<ArrayBuffer>;
}

/** What may not rise above 1: a share of an allowed value, or the needed value as a share of one that has to be higher. */
export interface Limit {
  readonly value: number;
  /** With respect to each cell of the design. */
  readonly derivative: Float64Array<ArrayBuffer>;
}

/** What is known of a design, and what of the goal is another in this step. */
export interface Found extends Pick<EvaluateResult, 'volume' | 'volumeDerivative'>, Partial<Pick<Goal, 'moveLimit'>> {
  /** Above 0, for the aim `value`. */
  readonly value: number;
  /** With respect to each cell of the design. */
  readonly derivative: Float64Array;
  /** With another β than of the design before, so the two do not compare. */
  readonly sharper?: boolean;
  /** For the aim `volume`. */
  readonly limit?: Limit;
}

/** Of the volume, relative to the one wanted. */
const CLOSE = 1e-9;
const FREE = 0;

const falling = (value: number, derivative: Float64Array): Quantity => ({ value, gain: derivative.map((x) => -x) });

export class Distribution {
  private design: Float64Array<ArrayBuffer>;
  private readonly asymptotes: MovingAsymptotes;

  /** `zones` as from `analyze-part`; `from` the design of a run that goes on. */
  constructor(private readonly zones: Uint8Array, private readonly goal: Goal, from?: Pick<DesignState, 'design' | 'asymptotes'>) {
    if (from && from.design.length !== zones.length) throw new Error(DOES_NOT_FIT);
    const start = goal.aim === 'volume' ? 1 : goal.volumeFraction;
    this.design = from ? Float64Array.from(from.design) : Float64Array.from(zones, (zone) => (zone === FREE ? start : zone === 1 ? 1 : 0));
    this.asymptotes = new MovingAsymptotes(this.design, goal.aim === 'volume' ? 2 : 1, from?.asymptotes);
  }

  first(): Float64Array<ArrayBuffer> {
    return this.design.slice();
  }

  /** `found` is what is known of the last design. */
  next({ value, derivative, volume, volumeDerivative, sharper = false, limit, moveLimit = this.goal.moveLimit }: Found): Distributed {
    const { design, zones, goal: { aim, volumeFraction } } = this;
    const count = design.length;
    if ((aim === 'volume') !== (limit !== undefined)) throw new Error('the aim does not fit the limit');
    const wanted = aim === 'volume' ? falling(volume, volumeDerivative) : falling(value, derivative);
    const kept = limit ? [falling(limit.value, limit.derivative)] : [];

    let solid = volume;
    for (let i = 0; i < count; i++) if (zones[i] === FREE) solid -= (volumeDerivative[i] ?? NaN) * (design[i] ?? NaN);
    if (![wanted, ...kept].every(({ value, gain }) => Number.isFinite(value) && gain.every(Number.isFinite)) || !Number.isFinite(value)) throw new Error('the core returned no numbers for this design');

    const spare = aim === 'volume' ? null : volumeFraction - volume;
    const grown = this.asymptotes.next({ design, free: (i) => zones[i] === FREE, aims: [wanted], limits: kept, volumeDerivative, spare, close: CLOSE * volumeFraction, moveLimit, sharper });
    let change = 0;
    for (let i = 0; i < count; i++) change = Math.max(change, Math.abs((grown[i] ?? NaN) - (design[i] ?? NaN)));
    this.design = grown;
    return { design: grown.slice(), change, solid, asymptotes: this.asymptotes.memory() };
  }
}
