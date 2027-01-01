/**
 * Distributes the material of a part with several load cases. It becomes stiff with at most a given volume: the highest of the
 * compliances is to become small. Or it becomes light within limits that the caller finds for each design. The sources are in
 * `moving-asymptotes.ts`. For the mean of the compliances the core has an optimizer of its own.
 */
import type { DesignState, EvaluateResult } from '../../../interface/protocol';
import { DOES_NOT_FIT, MovingAsymptotes, type Quantity } from './moving-asymptotes';
import { stressLimits, type StressesBefore } from './stress-limits';

export interface Goal {
  /** Above zero, one for each load case. Only their ratios count. */
  readonly weights: readonly number[];
  /** The most, without effect on the aim `volume`. */
  readonly volumeFraction: number;
  /** The most a cell changes in one step. */
  readonly moveLimit: number;
  /**
   * What is to become small: the highest of the compliances, each times its weight; their product, in which a percent less is worth the same in
   * every case, with the weights as exponents; or the volume, from the full part on.
   */
  readonly aim: 'worst' | 'product' | 'volume';
  /** How many limits each `Found` has besides the volume. With an allowed stress one for each load case. */
  readonly limits: number;
}

export interface Distributed {
  /** For the next step. */
  readonly design: Float64Array<ArrayBuffer>;
  /** That of the worst case of the design before, without the weight; with the aims `product` and `volume` the highest. */
  readonly compliance: number;
  /** The largest change of a cell. */
  readonly change: number;
  /** About what the zones that stay solid take, as a share of the part. */
  readonly solid: number;
  /** With an allowed stress: the highest of the design before, over all load cases; left out where a finished part does not carry its load. */
  readonly stress?: number;
  /** For `DesignState`. */
  readonly asymptotes: Float64Array<ArrayBuffer>;
}

/** What may not rise above 1: a share of an allowed value, or the needed value as a share of one that has to be higher. */
export interface Limit {
  readonly value: number;
  /** With respect to each cell of the design. */
  readonly derivative: Float64Array<ArrayBuffer>;
}

/** What the core says of a design, and what of the goal is another in this step. `sharper`: with another β than of the design before, so the two do not compare. `allowedStress` takes the place of `limits` and `volumeFraction`. */
export type Found = Pick<EvaluateResult, 'loads' | 'volume' | 'volumeDerivative'> & { readonly sharper?: boolean; readonly limits?: readonly Limit[]; readonly allowedStress?: number } & Partial<Pick<Goal, 'volumeFraction' | 'moveLimit'>>;

/** Of the volume, relative to the one wanted. */
const CLOSE = 1e-9;
const FREE = 0;

export class Distribution {
  private readonly weights: readonly number[];
  private design: Float64Array<ArrayBuffer>;
  private readonly asymptotes: MovingAsymptotes;
  /** Of the design before, if its stress was limited. */
  private before: StressesBefore | undefined;

  /** `zones` as from `analyze-part`; `from` the design of a run that goes on. */
  constructor(private readonly zones: Uint8Array, private readonly goal: Goal, from?: Pick<DesignState, 'design' | 'asymptotes'>) {
    const all = goal.aim === 'worst' ? Math.max(...goal.weights) : goal.weights.reduce((sum, w) => sum + w, 0);
    this.weights = goal.weights.map((w) => w / all);
    if (from && from.design.length !== zones.length) throw new Error(DOES_NOT_FIT);
    const start = goal.aim === 'volume' ? 1 : goal.volumeFraction;
    this.design = from ? Float64Array.from(from.design) : Float64Array.from(zones, (zone) => (zone === FREE ? start : zone === 1 ? 1 : 0));
    const quantities = (goal.aim === 'worst' ? goal.weights.length : 1) + goal.limits;
    this.asymptotes = new MovingAsymptotes(this.design, quantities, from?.asymptotes);
  }

  first(): Float64Array<ArrayBuffer> {
    return this.design.slice();
  }

  /** `found` is what the core says of the last design. */
  next({ loads, volume, volumeDerivative, allowedStress, moveLimit = this.goal.moveLimit, ...found }: Found): Distributed {
    const { design, zones, weights, before } = this;
    const stressed = allowedStress === undefined ? null : stressLimits({ loads, volume }, allowedStress, before);
    const { limits = [], volumeFraction = this.goal.volumeFraction } = stressed ?? found;
    // A limit that changes between stress and stiffness does not compare with the one before either.
    const sharper = Boolean(found.sharper) || (stressed !== null && before !== undefined && stressed.peaks.some((peak, n) => (peak === null) !== (before.peaks[n] === null)));
    this.before = stressed ? { peaks: stressed.peaks, volume } : undefined;
    const { aim } = this.goal;
    const count = design.length;
    if (limits.length !== this.goal.limits) throw new Error('a limit is missing');
    const weighted = loads.map((load, n) => ({ ...load, weight: weights[n] ?? NaN }));
    const product = (): Quantity => ({
      value: 1, gain: design.map((_, i) => weighted.reduce((sum, { compliance: c, complianceDerivative, weight }) => sum - (c > 0 ? (weight * (complianceDerivative[i] ?? NaN)) / c : 0), 0)),
    });
    const compliances = weighted.map(({ compliance: c, complianceDerivative, weight }): Quantity => ({ value: weight * c, gain: complianceDerivative.map((x) => -weight * x) }));
    const values = aim === 'volume' || aim === 'product' ? loads.map((load) => load.compliance) : compliances.map(({ value }) => value);
    const compliance = loads[values.indexOf(Math.max(...values))]?.compliance ?? NaN;
    const falling = (derivative: Float64Array) => derivative.map((x) => -x);
    const aims = aim === 'volume' ? [{ value: volume, gain: falling(volumeDerivative) }] : aim === 'product' ? [product()] : compliances;
    const quantities = [...aims, ...limits.map(({ value, derivative }): Quantity => ({ value, gain: falling(derivative) }))];

    let solid = volume;
    for (let i = 0; i < count; i++) if (zones[i] === FREE) solid -= (volumeDerivative[i] ?? NaN) * (design[i] ?? NaN);
    if (!quantities.every(({ value, gain }) => Number.isFinite(value) && gain.every(Number.isFinite)) || !Number.isFinite(compliance)) throw new Error('the core returned no numbers for this design');

    const spare = aim === 'volume' ? null : volumeFraction - volume;
    const grown = this.asymptotes.next({ design, free: (i) => zones[i] === FREE, aims, limits: quantities.slice(aims.length), volumeDerivative, spare, close: CLOSE * volumeFraction, moveLimit, sharper });
    let change = 0;
    for (let i = 0; i < count; i++) change = Math.max(change, Math.abs((grown[i] ?? NaN) - (design[i] ?? NaN)));
    this.design = grown;
    return { design: grown.slice(), compliance, change, solid, ...(stressed?.stress !== undefined && { stress: stressed.stress }), asymptotes: this.asymptotes.memory() };
  }
}
