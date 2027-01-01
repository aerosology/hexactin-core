/**
 * The next design where optimality criteria do not do: of a part whose material is a load as well, so that a cell may harm by growing and the
 * volume is a limit that need not be reached; of a part that is to be good in the worst of its load cases; and of one with other limits than
 * that of its volume.
 *
 * Written from publications:
 * - the approximation and its asymptotes, with all constants: K. Svanberg, "MMA and GCMMA - two methods for nonlinear optimization",
 *   KTH Stockholm 2007 (section 3), after his "The method of moving asymptotes", Int. J. Numer. Methods Eng. 24 (1987), 359-373
 * - why weight needs more than that, and the approximation through the derivatives of two designs: M. Bruyneel, P. Duysinx, "Note on
 *   topology optimization of continuum structures including self-weight", Struct. Multidiscip. Optim. 29 (2005), 245-256 (equation 9)
 * - for several aims and limits: `multipliers.ts`
 */
import { sharesOf, type Approximation, type Valued } from './multipliers';

/** Distance of the asymptotes from the density: at the start, the least and the most. */
const [START, LEAST, MOST] = [0.5, 0.01, 10];
/** How that changes for a density that goes on in its direction, and for one that turns back. */
const [ONWARD, BACK] = [1.2, 0.7];
/** Share of that distance that a density keeps from its asymptotes. */
const APART = 0.1;
/** Curves the approximation on the side of the density where it would be flat. */
const CURVED = 1e-3;
/** The same where a cell changes nothing: as a share of the aim or limit if it were the whole part, so that neither units nor the mesh count. */
const CURVED_ALWAYS = 1e-5;
const MOST_HALVINGS = 60;

/** What depends on the design. `gain`: how much it falls if a cell grows, below 0 where it rises. */
export interface Quantity {
  readonly value: number;
  readonly gain: Float64Array;
}

export interface Step {
  readonly design: Float64Array;
  readonly free: (i: number) => boolean;
  /** The highest of these is to become small. None is below 0. */
  readonly aims: readonly Quantity[];
  /** Each a share of its allowed value, so none may be above 1. Where that cannot be reached in this step, they come as close as they can. */
  readonly limits: readonly Quantity[];
  readonly volumeDerivative: Float64Array;
  /** How much the volume may grow; below 0 it has to shrink. Null where it has no limit. */
  readonly spare: number | null;
  /** How exactly the volume keeps to its limit. */
  readonly close: number;
  readonly moveLimit: number;
  /** Whether the gain at the design before is that of another problem. */
  readonly sharper: boolean;
}

/** What a run is told that goes on from the design of another problem. */
export const DOES_NOT_FIT = 'the saved design does not fit this problem';

export class MovingAsymptotes {
  /** The two designs before the current one. */
  private last: Float64Array;
  private before: Float64Array;
  /** Of both asymptotes of a cell from its density in `last`. */
  private readonly distance: Float64Array;
  /** The gain of each aim and then of each limit at `last`. */
  private lastGains: readonly Float64Array[];

  /** `memory` is that of a run that goes on. For the mean of load cases the core keeps as many numbers of another meaning, or none. */
  constructor(design: Float64Array, quantities: number, memory?: Float64Array) {
    const count = design.length;
    const part = (n: number) => (memory?.length ? memory.slice(n * count, (n + 1) * count) : undefined);
    if (memory?.length && (memory.length !== (3 + quantities) * count || !part(2)?.every((distance) => distance > 0))) throw new Error(DOES_NOT_FIT);
    this.last = part(0) ?? design.slice();
    this.before = part(1) ?? design.slice();
    this.distance = part(2) ?? new Float64Array(count).fill(START);
    this.lastGains = Array.from({ length: quantities }, (_, n) => part(3 + n) ?? new Float64Array(count));
  }

  memory(): Float64Array<ArrayBuffer> {
    const count = this.last.length;
    const memory = new Float64Array((3 + this.lastGains.length) * count);
    [this.last, this.before, this.distance, ...this.lastGains].forEach((part, n) => { memory.set(part, n * count); });
    return memory;
  }

  next({ design, free, aims, limits, volumeDerivative, spare, close, moveLimit, sharper }: Step): Float64Array<ArrayBuffer> {
    this.follow(design);
    const { distance, last, lastGains } = this;
    const count = design.length;
    // What a growing cell adds is taken as p / (x + d - y) + q / (y - x + d), with the distance d of the asymptotes, its volume as a share of the first term.
    const each = [...aims, ...limits].map(({ gain, value }, n): Valued => {
      const p = new Float64Array(count);
      const q = new Float64Array(count);
      for (let i = 0; i < count; i++) {
        const [g, d] = [gain[i] ?? NaN, distance[i] ?? NaN];
        const fitted = sharper ? null : through(g, lastGains[n]?.[i] ?? NaN, ((last[i] ?? NaN) - (design[i] ?? NaN)) / d);
        const always = CURVED * Math.abs(g) + CURVED_ALWAYS * value * (volumeDerivative[i] ?? NaN);
        p[i] = d * d * (fitted ?? Math.max(-g, 0) + always);
        q[i] = d * d * (fitted === null ? Math.max(g, 0) + always : fitted + g);
      }
      return { value, p, q };
    });
    const least = design.map((x, i) => Math.max(0, x - moveLimit, x - (1 - APART) * (distance[i] ?? NaN)));
    const most = design.map((x, i) => Math.min(1, x + moveLimit, x + (1 - APART) * (distance[i] ?? NaN)));
    const { p, q } = together(each, aims.length, () => sharesOf({ aims: each.slice(0, aims.length), limits: each.slice(aims.length), design, free, distance, least, most, volumeDerivative, spare }));

    const grown = new Float64Array(count);
    /** `price` is what a unit of volume has to gain. Returns how far the volume, taken as linear, is above its limit. */
    const grow = (price: number): number => {
      let over = -(spare ?? Infinity);
      for (let i = 0; i < count; i++) {
        const x = design[i] ?? NaN;
        const v = volumeDerivative[i] ?? NaN;
        const d = distance[i] ?? NaN;
        const down = Math.sqrt((p[i] ?? NaN) + price * v * d * d);
        const up = Math.sqrt(q[i] ?? NaN);
        if (!free(i) || down + up === 0) {
          grown[i] = x;
          continue;
        }
        const y = Math.min(Math.max(x + (d * (up - down)) / (up + down), least[i] ?? NaN), most[i] ?? NaN);
        grown[i] = y;
        over += v * (y - x);
      }
      return over;
    };
    let over = grow(0);
    if (over > close) {
      // A higher price is less volume. From where every cell is as empty as it may be, nothing changes any more.
      let [cheap, dear] = [0, Math.max(...aims.map(({ value }) => value)) || 1];
      over = grow(dear);
      for (let n = 0; n < MOST_HALVINGS && over > 0; n++) {
        cheap = dear;
        dear *= 2;
        over = grow(dear);
      }
      for (let n = 0; n < MOST_HALVINGS && Math.abs(over) > close; n++) {
        const middle = (cheap + dear) / 2;
        over = grow(middle);
        if (over > 0) cheap = middle;
        else dear = middle;
      }
    }
    this.before = this.last;
    this.last = design.slice();
    this.lastGains = [...aims, ...limits].map(({ gain }) => gain.slice());
    return grown;
  }

  /** Moves the asymptotes along with the design, closer to a density that swings. */
  private follow(design: Float64Array): void {
    const { last, before, distance } = this;
    for (let i = 0; i < design.length; i++) {
      const turn = ((design[i] ?? NaN) - (last[i] ?? NaN)) * ((last[i] ?? NaN) - (before[i] ?? NaN));
      const factor = turn > 0 ? ONWARD : turn < 0 ? BACK : 1;
      distance[i] = Math.min(Math.max(factor * (distance[i] ?? NaN), LEAST), MOST);
    }
  }
}

/** The approximation of the only aim, or the sum of all `aims` and the limits after them by their shares. */
function together(each: readonly Valued[], aims: number, shares: () => readonly number[]): Approximation {
  const [only, ...others] = each;
  if (only && !others.length) return only;
  const highest = Math.max(...each.slice(0, aims).map(({ value }) => value));
  const found = shares().map((share, n) => (n < aims ? share : share * highest));
  const sum = (key: keyof Approximation) => {
    const all = new Float64Array(only?.p.length ?? 0);
    each.forEach((one, n) => {
      for (let i = 0; i < all.length; i++) all[i] = (all[i] ?? NaN) + (found[n] ?? NaN) * (one[key][i] ?? NaN);
    });
    return all;
  };
  return { p: sum('p'), q: sum('q') };
}

/**
 * The approximation P / (1 - t)² - Q / (1 + t)² of the loss of a growing cell that is right at the design, t = 0, and at the one before, at
 * `t`. Returns P, and Q is P + gain; or null where there is none, or none with a minimum.
 */
function through(gain: number, lastGain: number, t: number): number | null {
  if (t === 0 || Math.abs(t) >= 1) return null;
  const [high, low] = [1 / (1 - t) ** 2, 1 / (1 + t) ** 2];
  const p = (gain * low - lastGain) / (high - low);
  return p > 0 && p + gain > 0 && Number.isFinite(p) ? p : null;
}
