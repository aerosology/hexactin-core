/**
 * How much each aim and each limit counts in the next design, so that the highest of the aims becomes as low as possible: the multipliers
 * of "minimize z, where no aim is above z and every limit is kept". An aim is the compliance of a load case, or the volume.
 *
 * Written from publications: the problem with z is in K. Svanberg, "MMA and
 * GCMMA - two methods for nonlinear optimization", KTH Stockholm 2007 (section 1), also how a limit that cannot be kept yet gives way at a
 * price, which bounds its multiplier; its dual, which has only one unknown for each aim and limit, in his "The method of moving asymptotes", Int. J. Numer. Methods Eng. 24 (1987), 359-373, the barrier and Newton's method
 * on it in S. Boyd, L. Vandenberghe, "Convex Optimization", Cambridge 2004 (sections 10.2 and 11.3).
 */

/** Of what an aim or a limit has more if a cell grows: p / (d - s) + q / (d + s), with its change s and the distance d of the asymptotes. */
export interface Approximation {
  readonly p: Float64Array;
  readonly q: Float64Array;
}

export type Valued = Approximation & { readonly value: number };

export interface Balance {
  readonly aims: readonly Valued[];
  /** The value of each is a share of the allowed one. */
  readonly limits: readonly Valued[];
  readonly design: Float64Array;
  readonly free: (i: number) => boolean;
  readonly distance: Float64Array;
  /** Of each density in the next design. */
  readonly least: Float64Array;
  readonly most: Float64Array;
  readonly volumeDerivative: Float64Array;
  /** How much the volume may grow; below 0 it has to shrink. Null where it has no limit. */
  readonly spare: number | null;
}

/** What a limit counts at most, beside the aims with 1: an excess of a hundredth is as bad as an aim ten times as high. */
const DEAREST = 1000;
/** The barrier as a share of the highest aim: at the start, where it ends, and the factor between. */
const [BARRIER, LAST_BARRIER, SMALLER] = [1e-1, 1e-8, 0.1];
/** Share of the way to zero, or to `DEAREST`, that a multiplier goes at most in one step. */
const TOWARDS_ZERO = 0.9;
/** Where the volume cannot reach its limit, its multiplier would grow forever, and what the aims count makes no difference. */
const MOST_STEPS = 100;
const MOST_HALVINGS = 30;

/** Above 0, in the order of the aims, 1 in total, and then of the limits without that of the volume, for aims as shares of the highest. */
export function sharesOf({ aims, limits, design, free, distance, least, most, volumeDerivative, spare }: Balance): number[] {
  const count = distance.length;
  const highest = Math.max(...aims.map(({ value }) => value));
  if (!(highest > 0)) return [...aims.map(() => 1 / aims.length), ...limits.map(() => 0)];

  // Of the approximations as shares of the highest aim and of the distance, and of the volume, which only grows.
  const scaled = (values: Float64Array, whole: number) => values.map((x, i) => x / whole / (distance[i] ?? NaN));
  const down = [...aims.map(({ p }) => scaled(p, highest)), ...limits.map(({ p }) => scaled(p, 1)), ...(spare === null ? [] : [volumeDerivative.map((x, i) => x * (distance[i] ?? NaN))])];
  const up = [...aims.map(({ q }) => scaled(q, highest)), ...limits.map(({ q }) => scaled(q, 1)), ...(spare === null ? [] : [new Float64Array(count)])];
  const present = [...aims.map(({ value }) => value / highest), ...limits.map(({ value }) => value - 1), ...(spare === null ? [] : [-spare])];
  const size = present.length;
  const isBounded = (j: number) => j >= aims.length && j < aims.length + limits.length;
  const slopes = new Float64Array(size);
  /** What each aim has in the design that is best for these multipliers, and how far each limit is exceeded; and how all react to them. */
  const answer = (multipliers: readonly number[]): { readonly values: number[]; readonly reaction: number[][] } => {
    const values = new Float64Array(size);
    const reaction = new Float64Array(size * size);
    for (let i = 0; i < count; i++) {
      if (!free(i)) continue;
      let [falls, rises] = [0, 0];
      for (let j = 0; j < size; j++) {
        falls += (multipliers[j] ?? NaN) * (down[j]?.[i] ?? NaN);
        rises += (multipliers[j] ?? NaN) * (up[j]?.[i] ?? NaN);
      }
      if (falls + rises === 0) continue;
      const [x, d] = [design[i] ?? NaN, distance[i] ?? NaN];
      const [rootDown, rootUp] = [Math.sqrt(falls), Math.sqrt(rises)];
      // The change as a share of the distance.
      const best = (rootUp - rootDown) / (rootUp + rootDown);
      const s = Math.min(Math.max(best, ((least[i] ?? NaN) - x) / d), ((most[i] ?? NaN) - x) / d);
      const [nearer, farther] = [1 / (1 - s), 1 / (1 + s)];
      const reacts = s === best ? 1 / (2 * (falls * nearer * nearer * nearer + rises * farther * farther * farther)) : 0;
      for (let j = 0; j < size; j++) {
        const [p, q] = [(down[j]?.[i] ?? NaN) * nearer, (up[j]?.[i] ?? NaN) * farther];
        values[j] = (values[j] ?? NaN) + s * (p - q);
        const slope = p * nearer - q * farther;
        slopes[j] = slope;
        for (let k = 0; k <= j; k++) reaction[j * size + k] = (reaction[j * size + k] ?? NaN) + slope * (slopes[k] ?? NaN) * reacts;
      }
    }
    return {
      values: Array.from(values, (x, j) => x + (present[j] ?? NaN)),
      reaction: Array.from(values, (_, j) => Array.from(values, (_, k) => reaction[Math.max(j, k) * size + Math.min(j, k)] ?? NaN)),
    };
  };

  let multipliers = present.map((_, j) => (j < aims.length ? 1 / aims.length : 1));
  let now = answer(multipliers);
  let barrier = BARRIER;
  for (let step = 0; step < MOST_STEPS; step++) {
    const uphill = (at: readonly number[], values: readonly number[]) => values.map((value, j) => value + barrier / (at[j] ?? NaN) - (isBounded(j) ? barrier / (DEAREST - (at[j] ?? NaN)) : 0));
    const slope = uphill(multipliers, now.values);
    const matrix = now.reaction.map((row, j) => row.map((x, k) => (j === k ? x + barrier / (multipliers[j] ?? NaN) ** 2 + (isBounded(j) ? barrier / (DEAREST - (multipliers[j] ?? NaN)) ** 2 : 0) : x)));
    // The aims keep their total.
    const total = multipliers.map((_, j) => (j < aims.length ? 1 : 0));
    const [alone, along] = [solved(matrix, slope), solved(matrix, total)];
    const level = dot(total, alone) / dot(total, along);
    const change = alone.map((x, j) => x - level * (along[j] ?? NaN));
    const gain = dot(slope, change);
    if (!Number.isFinite(gain)) break;
    if (gain <= barrier) {
      if (barrier <= LAST_BARRIER) break;
      barrier *= SMALLER;
      continue;
    }
    let length = Math.min(1, ...change.map((x, j) => (x < 0 ? (-TOWARDS_ZERO * (multipliers[j] ?? NaN)) / x : isBounded(j) && x > 0 ? (TOWARDS_ZERO * (DEAREST - (multipliers[j] ?? NaN))) / x : 1)));
    for (let n = 0; ; n++) {
      const next = multipliers.map((x, j) => x + length * (change[j] ?? NaN));
      const there = answer(next);
      // Still uphill, or not far beyond the top.
      if (n === MOST_HALVINGS || dot(uphill(next, there.values), change) >= -gain / 2) {
        [multipliers, now] = [next, there];
        break;
      }
      length /= 2;
    }
  }
  const shares = multipliers.slice(0, aims.length + limits.length);
  const all = shares.slice(0, aims.length).reduce((sum, x) => sum + x, 0);
  return shares.map((x, j) => (j < aims.length ? x / all : x));
}

const dot = (a: readonly number[], b: readonly number[]): number => a.reduce((sum, x, i) => sum + x * (b[i] ?? NaN), 0);

/** Of a symmetric positive definite matrix, by elimination. */
function solved(matrix: readonly (readonly number[])[], right: readonly number[]): number[] {
  const rows = matrix.map((row, j) => [...row, right[j] ?? NaN]);
  rows.forEach((pivot, j) => {
    for (const row of rows.slice(j + 1)) {
      const factor = (row[j] ?? NaN) / (pivot[j] ?? NaN);
      for (let k = j; k < row.length; k++) row[k] = (row[k] ?? NaN) - factor * (pivot[k] ?? NaN);
    }
  });
  const x = new Array<number>(right.length).fill(0);
  for (let j = right.length - 1; j >= 0; j--) {
    const row = rows[j] ?? [];
    let rest = row[right.length] ?? NaN;
    for (let k = j + 1; k < right.length; k++) rest -= (row[k] ?? NaN) * (x[k] ?? NaN);
    x[j] = rest / (row[j] ?? NaN);
  }
  return x;
}
