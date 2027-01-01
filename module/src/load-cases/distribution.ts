/**
 * Distributes the material of a part with several load cases. It becomes stiff with at most a given volume: the weighted mean of the
 * compliances, or the highest of them, is to become small. Or it becomes light within limits that the caller finds for each design.
 *
 * Written from publications:
 * - the sum over load cases, the optimality criteria with a move limit and the bisection: E. Andreassen et al., "Efficient topology
 *   optimization in MATLAB using 88 lines of code", Struct. Multidiscip. Optim. 43 (2011), 1-16 (equation 20 for several loads)
 * - weights for the load cases, in the compliance and its change: X. S. Zhang, E. de Sturler, G. H. Paulino, "Stochastic sampling for
 *   structural topology optimization with many load cases", arXiv:1609.03099 (equations 1 and 2)
 * - for a part with weight, for the worst load case and for limits: `moving-asymptotes.ts`
 */
import type { DesignState, EvaluateResult } from '../../../interface/protocol';
import { MovingAsymptotes, type Quantity } from './moving-asymptotes';
import { stressLimits, type StressesBefore } from './stress-limits';

export interface Goal {
  /** Above zero, one for each load case. Only their ratios count. */
  readonly weights: readonly number[];
  /** The most, without effect on the aim `volume`. */
  readonly volumeFraction: number;
  /** The most a cell changes in one step. */
  readonly moveLimit: number;
  /** Whether the material itself is a load. More of it can then make the part less stiff, and the volume need not be used up. */
  readonly weighs: boolean;
  /**
   * What is to become small: the mean of the compliances or the highest of them, each times its weight; their product, in which a percent less
   * is worth the same in every case, with the weights as exponents; or the volume, from the full part on.
   */
  readonly aim: 'mean' | 'worst' | 'product' | 'volume';
  /** How many limits each `Found` has besides the volume. With an allowed stress one for each load case. */
  readonly limits: number;
}

export interface Distributed {
  /** For the next step. */
  readonly design: Float64Array<ArrayBuffer>;
  /** The weighted mean of the design before, or that of its worst case, without the weight; with the aims `product` and `volume` the highest. */
  readonly compliance: number;
  /** The largest change of a cell. */
  readonly change: number;
  /** About what the zones that stay solid take, as a share of the part. */
  readonly solid: number;
  /** With an allowed stress: the highest of the design before, over all load cases; left out where a finished part does not carry its load. */
  readonly stress?: number;
  /** For `DesignState`, unless the mean is to become small without limits and without weight. */
  readonly asymptotes?: Float64Array<ArrayBuffer>;
}

/** What may not rise above 1: a share of an allowed value, or the needed value as a share of one that has to be higher. */
export interface Limit {
  readonly value: number;
  /** With respect to each cell of the design. */
  readonly derivative: Float64Array<ArrayBuffer>;
}

/** What the core says of a design, and what of the goal is another in this step. `sharper`: with another β than of the design before, so the two do not compare. `allowedStress` takes the place of `limits` and `volumeFraction`. */
export type Found = Pick<EvaluateResult, 'loads' | 'volume' | 'volumeDerivative'> & { readonly sharper?: boolean; readonly limits?: readonly Limit[]; readonly allowedStress?: number } & Partial<Pick<Goal, 'volumeFraction' | 'moveLimit'>>;

/** A cell without material grows as if it had so much, or it would stay empty forever. */
const SEED = 1e-3;
/** Of the volume, relative to the one wanted. */
const CLOSE = 1e-9;
const MOST_HALVINGS = 60;
const FREE = 0;

export class Distribution {
  private readonly weights: readonly number[];
  private design: Float64Array<ArrayBuffer>;
  private readonly asymptotes: MovingAsymptotes | null;
  /** Of the design before, if its stress was limited. */
  private before: StressesBefore | undefined;

  /** `zones` as from `analyze-part`; `from` the design of a run that goes on. */
  constructor(private readonly zones: Uint8Array, private readonly goal: Goal, from?: Pick<DesignState, 'design' | 'asymptotes'>) {
    const all = goal.aim === 'worst' ? Math.max(...goal.weights) : goal.weights.reduce((sum, w) => sum + w, 0);
    this.weights = goal.weights.map((w) => w / all);
    if (from && from.design.length !== zones.length) throw new Error('the saved design does not fit this problem');
    const start = goal.aim === 'volume' ? 1 : goal.volumeFraction;
    this.design = from ? Float64Array.from(from.design) : Float64Array.from(zones, (zone) => (zone === FREE ? start : zone === 1 ? 1 : 0));
    const quantities = (goal.aim === 'worst' ? goal.weights.length : 1) + goal.limits;
    this.asymptotes = goal.weighs || goal.aim !== 'mean' || goal.limits ? new MovingAsymptotes(this.design, quantities, from?.asymptotes) : null;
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
    const compliances = (aim === 'mean' ? [weighted] : weighted.map((load) => [load])).map((together): Quantity => {
      // What the whole part gains if a cell grows
      const gain = new Float64Array(count);
      let compliance = 0;
      for (const { compliance: c, complianceDerivative, weight } of together) {
        compliance += weight * c;
        for (let i = 0; i < count; i++) gain[i] = (gain[i] ?? 0) - weight * (complianceDerivative[i] ?? NaN);
      }
      return { value: compliance, gain };
    });
    const values = aim === 'volume' || aim === 'product' ? loads.map((load) => load.compliance) : compliances.map(({ value }) => value);
    const highest = Math.max(...values);
    const compliance = aim === 'mean' ? highest : (loads[values.indexOf(highest)]?.compliance ?? NaN);
    const falling = (derivative: Float64Array) => derivative.map((x) => -x);
    const aims = aim === 'volume' ? [{ value: volume, gain: falling(volumeDerivative) }] : aim === 'product' ? [product()] : compliances;
    const quantities = [...aims, ...limits.map(({ value, derivative }): Quantity => ({ value, gain: falling(derivative) }))];

    let solid = volume;
    for (let i = 0; i < count; i++) if (zones[i] === FREE) solid -= (volumeDerivative[i] ?? NaN) * (design[i] ?? NaN);
    if (!quantities.every(({ value, gain }) => Number.isFinite(value) && gain.every(Number.isFinite)) || !Number.isFinite(compliance)) throw new Error('the core returned no numbers for this design');

    const spare = aim === 'volume' ? null : volumeFraction - volume;
    const grown = this.asymptotes?.next({ design, free: (i) => zones[i] === FREE, aims, limits: quantities.slice(aims.length), volumeDerivative, spare, close: CLOSE * volumeFraction, moveLimit, sharper }) ?? this.byCriteria(aims[0]?.gain ?? new Float64Array(count), volume, volumeDerivative);
    let change = 0;
    for (let i = 0; i < count; i++) change = Math.max(change, Math.abs((grown[i] ?? NaN) - (design[i] ?? NaN)));
    this.design = grown;
    return { design: grown.slice(), compliance, change, solid, ...(stressed?.stress !== undefined && { stress: stressed.stress }), ...(this.asymptotes && { asymptotes: this.asymptotes.memory() }) };
  }

  /** The next design where more material never harms. */
  private byCriteria(gain: Float64Array, volume: number, volumeDerivative: Float64Array): Float64Array<ArrayBuffer> {
    const { design, zones } = this;
    const { volumeFraction, moveLimit } = this.goal;
    const count = design.length;
    // Where the gain per volume is λ = 1 / scale², a cell stays; elsewhere it grows by the root of their ratio.
    const wanted = new Float64Array(count);
    let most = 0;
    for (let i = 0; i < count; i++) {
      if (zones[i] !== FREE) continue;
      const [g, v] = [Math.max(gain[i] ?? NaN, 0), volumeDerivative[i] ?? NaN];
      const w = v > 0 ? Math.max(design[i] ?? NaN, SEED) * Math.sqrt(g / v) : 0;
      wanted[i] = w;
      if (w > most) most = w;
    }

    const grown = new Float64Array(count);
    const grow = (scale: number): number => {
      let sum = volume;
      for (let i = 0; i < count; i++) {
        const x = design[i] ?? NaN;
        if (zones[i] !== FREE) {
          grown[i] = x;
          continue;
        }
        const [low, high] = [Math.max(x - moveLimit, 0), Math.min(x + moveLimit, 1)];
        const w = scale * (wanted[i] ?? NaN);
        const y = w < low ? low : w > high ? high : w;
        grown[i] = y;
        sum += (volumeDerivative[i] ?? NaN) * (y - x);
      }
      return sum - volumeFraction;
    };
    // More scale is more volume. From where every cell with a gain is as full as it may be, nothing changes any more.
    let [low, high] = [0, most > 0 ? 1 / most : 0];
    let over = grow(high);
    for (let n = 0; n < MOST_HALVINGS && over < 0; n++) {
      low = high;
      high *= 2;
      over = grow(high);
    }
    for (let n = 0; n < MOST_HALVINGS && Math.abs(over) > CLOSE * volumeFraction; n++) {
      const middle = (low + high) / 2;
      over = grow(middle);
      if (over > 0) high = middle;
      else low = middle;
    }
    return grown;
  }
}
