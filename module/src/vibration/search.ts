/**
 * The largest values of a part and the movements that belong to them, from what forces do to it: G u = value · (K - D) u, with the stiffness K.
 * - Buckling: G u are the forces of the stress under the load on the part moved by u, D u those that the cells need too much, and 1 / value
 *   is the factor for the load. Values below 0 are of the opposite load.
 * - Vibrations: G are the masses, there is no D, and 1 / value is ω².
 *
 * Written from Y. Saad, "Numerical Methods for Large Eigenvalue Problems", 2nd ed., SIAM 2011: the
 * method of Davidson (algorithm 8.1), here with K⁻¹ in front of what is still wrong, several vectors at a time and in the inner product of K.
 * Without D and with exact solutions it finds what the method of Lanczos does. It needs none: what the solver has when it stops early is
 * the exact movement under the forces without those left over, so K u is known all the same, and nothing wrong gets into the values. Only the
 * way to them could be longer; with a tenth of the movement missing it is not.
 *
 * What is kept has the precision of `Float64Array`: a movement without its share of all others is small, and with less precision its forces no longer
 * belong to it. On slender struts that put values up to 20 % off.
 */
import type { Moved } from './displace';
import { eigen } from './eigen';
import { smoothMovements } from './smooth';

/** Vectors that are asked for together. Two struts that are alike, or vibrations of the same frequency, as of a square rod, need as many. */
export const BLOCK = 3;
/** So many vectors are kept, each with its forces; then the best of them are, and the search goes on. */
const MOST = 48;
const KEPT = 12;
const MOST_ROUNDS = 40;
/** So many go on after the second beginning, for what stands behind those found and may come before them once it is exact. */
const MORE_ROUNDS = 4;
/** What is still wrong with a movement, relative to its value: that is off by less, by about the square of this without close neighbors. */
export const EXACT = 0.01;
/**
 * On slender struts the forces of a small movement are known only roughly, as the engine returns both rounded: what is wrong with one found stops falling, and more
 * rounds only add what rounding leaves. It is taken as it is once that, if no more than `SETTLED`, has not halved in a round and its value has stayed the same but for `SAME`.
 */
const SETTLED = 0.05;
const SAME = 1e-5;
/** One this close below the least that is wanted may be that one, but for rounding. */
const ALIKE = 0.999;
const NOTHING = 1e-6;

export interface Part {
  /** G u */
  on(u: Float32Array): Float32Array<ArrayBuffer>;
  /** D u; without, there is none. */
  excessOn?(u: Float32Array): Float32Array<ArrayBuffer>;
  /** A value below this is none. */
  readonly least: number;
}

export interface Found {
  /** The largest first, not below `least`. */
  readonly value: number;
  readonly shape: Float32Array<ArrayBuffer>;
}
interface Movement extends Found {
  /** Of each vector. */
  readonly shares: readonly number[];
}

export type Next =
  /** `values`: the largest so far, each at most as large as the exact one. */
  | { readonly forces: Float32Array<ArrayBuffer>[]; readonly found: number; readonly values: readonly number[] }
  /** `open`: the search was given up before the next one was exact, whose value is about this or larger. */
  | { readonly done: Found[]; readonly open: number | null };

type Values = Float32Array | Float64Array;
const dot = (a: Values, b: Values): number => {
  let sum = 0;
  for (let i = 0; i < a.length; i++) sum += (a[i] ?? 0) * (b[i] ?? 0);
  return sum;
};
const subtract = (from: Values, share: number, other: Values): void => {
  for (let i = 0; i < from.length; i++) from[i] = (from[i] ?? 0) - share * (other[i] ?? 0);
};

/** Values, the largest first, and vectors of G y = value · (1 - D) y. */
function solved(stress: readonly (readonly number[])[], excess: readonly (readonly number[])[]): ReturnType<typeof eigen> {
  const n = stress.length;
  const at = (m: readonly (readonly number[])[], i: number, j: number) => ((m[i]?.[j] ?? 0) + (m[j]?.[i] ?? 0)) / 2;
  // 1 - D = Q B Qᵀ, whose values are above 0: cells keep a share of their energy.
  const soft = eigen(stress.map((_, i) => stress.map((_, j) => (i === j ? 1 : 0) - at(excess, i, j))));
  const root = soft.vectors.map((q, k) => q.map((x) => x / Math.sqrt(Math.max(NOTHING, soft.values[k] ?? 0))));
  const times = root.map((q) => stress.map((_, i) => q.reduce((sum, x, j) => sum + x * at(stress, i, j), 0)));
  const { values, vectors } = eigen(times.map((g) => root.map((q) => q.reduce((sum, x, i) => sum + x * (g[i] ?? 0), 0))));
  return { values, vectors: vectors.map((y) => Array.from({ length: n }, (_, i) => y.reduce((sum, x, k) => sum + x * (root[k]?.[i] ?? 0), 0))) };
}

export class Search {
  /** `vectors[i]` · `held[j]` is 1 for i = j, otherwise 0. */
  private vectors: Float64Array[] = [];
  /** K times each. */
  private held: Float64Array[] = [];
  /** `vectors[i]` · G `vectors[j]` and `vectors[i]` · D `vectors[j]` for j ≤ i, otherwise the same mirrored. */
  private stress: number[][] = [];
  private excess: number[][] = [];
  private asked: Float32Array<ArrayBuffer>[] = [];
  /** What the forces asked for before are to make exact; null for new movements. */
  private wrong: { readonly best: readonly Movement[]; readonly from: number } | null = null;
  /** Of each of the best ones, its value and what was wrong with it a round before. */
  private before: { readonly value: number; readonly off: number }[] = [];
  private rounds = 0;
  /** The round in which the search began once more, with movements that have nothing to do with those found. */
  private again: number | null = null;

  /**
   * `places`: x, y, z of each node. `exact`: what may still be wrong with a movement, relative to its value; after the last round `EXACT` will do.
   * `weight`: how much a movement counts whose value is this share of the largest, at most 1; what may be wrong with it grows as this falls.
   * `from`: movements to begin with beside those without symmetry, those of a part that is nearly the same. They alone would never lead to one of a symmetry that none of them has; `alone`: for once without the others. `twice`: looks once more after all are found, from other movements, as very many may be nearly equal and the largest among them hidden.
   */
  constructor(private readonly part: Part, private readonly places: Float32Array, private readonly wanted: number, private readonly how: { readonly exact: number; readonly twice: boolean; readonly from?: readonly Float32Array[]; readonly alone?: boolean; readonly weight?: (share: number) => number }) {}

  first(): Next {
    return this.ask([...(this.how.from ?? []), ...(this.how.alone ? [] : smoothMovements(this.places, BLOCK))].map((u) => this.part.on(u)), 0, []);
  }

  /**
   * `moved`: what the forces asked for before do to the part. `atLeast`: no value below this is wanted any more. The search still goes on until its largest
   * one is exact: before that a larger one may not have been seen.
   */
  next({ moved, left }: Moved, atLeast = 0): Next {
    this.rounds++;
    const { wrong } = this;
    const least = Math.max(this.part.least, ALIKE * atLeast);
    const settled = new Set<number>();
    let found = 0;
    if (wrong) {
      const enough = this.rounds < MOST_ROUNDS ? this.how.exact : EXACT;
      const isExact = moved.map((u, i) => {
        const [off, value] = [Math.sqrt(Math.max(0, dot(u, this.asked[i] ?? u))), wrong.best[wrong.from + i]?.value ?? 0];
        const before = this.before[wrong.from + i];
        this.before[wrong.from + i] = { value, off };
        if (before && off <= SETTLED * value && off > before.off / 2 && Math.abs(value - before.value) <= SAME * value) {
          settled.add(i);
          return true;
        }
        // As if its value were as large as what is wrong with it allows.
        const weight = this.how.weight?.(Math.min(1, (value + off) / (wrong.best[0]?.value ?? NaN))) ?? 1;
        return off * weight <= enough * Math.abs(value) || value + 2 * off < this.part.least;
      });
      const first = isExact.indexOf(false);
      found = wrong.from + (first < 0 ? isExact.length : first);
      const isDone = found >= Math.min(this.wanted, wrong.best.length) || (wrong.best[found - 1]?.value ?? Infinity) < least;
      if (this.rounds >= MOST_ROUNDS || (isDone && (!this.how.twice || (this.again !== null && this.rounds > this.again + MORE_ROUNDS)))) return this.end(wrong.best, found, isDone, least);
      if (isDone && this.again === null) {
        this.again = this.rounds;
        this.wrong = null;
        return this.ask(this.unlike(), found, wrong.best);
      }
    }
    if (this.vectors.length + moved.length > MOST) this.restart();
    moved.forEach((u, i) => {
      if (settled.has(i)) return;
      const forces = Float64Array.from(this.asked[i] ?? u);
      const over = left[i];
      if (over) subtract(forces, 1, over);
      this.add(Float64Array.from(u), forces);
    });
    if (!this.vectors.length) return { done: [], open: null };
    const best = this.best(this.wanted + BLOCK);
    // One that was not seen before may stand in front of those that were exact.
    if (best.slice(0, found).some(({ value }, i) => value > (1 + EXACT) * (wrong?.best[i]?.value ?? 0))) found = 0;
    const from = Math.min(found, this.wanted);
    if (from >= best.length) return this.end(best, from, true, least);
    this.wrong = { best, from };
    return this.ask(best.slice(from, from + BLOCK).map((movement) => this.left(movement)), from, best);
  }

  private end(best: readonly Movement[], found: number, isDone: boolean, least: number): Next {
    const isReal = ({ value }: Found) => value >= least;
    const open = isDone ? undefined : best[found];
    return { done: best.slice(0, Math.min(found, this.wanted)).filter(isReal).map(({ value, shape }) => ({ value, shape })), open: open && isReal(open) ? open.value : null };
  }

  private ask(forces: Float32Array<ArrayBuffer>[], found: number, best: readonly Movement[]): Next {
    this.asked = forces;
    // They are moved away.
    return { found, forces: forces.map((f) => f.slice()), values: best.slice(0, this.wanted).map(({ value }) => value) };
  }

  /** The stress on movements of single nodes, in which every strut has its share. */
  private unlike(): Float32Array<ArrayBuffer>[] {
    let state = 1;
    return Array.from({ length: BLOCK }, () => this.part.on(this.places.map(() => {
      state = (state * 48_271) % 2_147_483_647;
      return state / 2_147_483_647 - 0.5;
    })));
  }

  /** G u - value (K - D) u */
  private left({ value, shape, shares }: Movement): Float32Array<ArrayBuffer> {
    const forces = Float64Array.from(this.part.on(shape));
    shares.forEach((share, i) => { subtract(forces, value * share, this.held[i] ?? forces); });
    if (this.part.excessOn) subtract(forces, -value, this.part.excessOn(shape));
    // Nothing of it acts along the vectors but what rounding leaves. On soft springs that moves the part
    // farther than all that is wrong: the search did not come to an end.
    this.vectors.forEach((vector, i) => { subtract(forces, dot(vector, forces), this.held[i] ?? forces); });
    return Float32Array.from(forces);
  }

  /** The largest values that movements made of the vectors have. */
  private best(count: number): Movement[] {
    const { values, vectors } = solved(this.stress, this.excess);
    return vectors.slice(0, count).map((shares, k) => ({ value: values[k] ?? 0, shares, shape: Float32Array.from(made(this.vectors, shares)) }));
  }

  private restart(): void {
    const { vectors } = solved(this.stress, this.excess);
    const [before, held] = [this.vectors, this.held];
    [this.vectors, this.held, this.stress, this.excess] = [[], [], [], []];
    for (const y of vectors.slice(0, KEPT)) this.add(made(before, y), made(held, y));
  }

  /** Takes the other vectors out of this one, whose forces K u are these, and keeps what is left, if anything. */
  private add(vector: Float64Array, forces: Float64Array): void {
    const length = () => Math.sqrt(Math.max(0, dot(vector, forces)));
    const before = length();
    // Twice, as rounding leaves something of them the first time.
    for (let round = 0; round < 2; round++) {
      for (const [i, other] of this.vectors.entries()) {
        const held = this.held[i];
        if (!held) continue;
        const share = dot(vector, held);
        subtract(vector, share, other);
        subtract(forces, share, held);
      }
    }
    const left = length();
    if (!(left > NOTHING * before)) return;
    const [own, ownForces] = [vector.map((x) => x / left), forces.map((x) => x / left)];
    const moved = Float32Array.from(own);
    this.vectors.push(own);
    this.held.push(ownForces);
    for (const [matrix, image] of [[this.stress, this.part.on(moved)], [this.excess, this.part.excessOn?.(moved)]] as const) {
      const row = this.vectors.map((other) => (image ? dot(other, image) : 0));
      matrix.forEach((other, i) => other.push(row[i] ?? 0));
      matrix.push(row);
    }
  }
}

/** The sum of the vectors with these shares. */
function made(vectors: readonly Float64Array[], shares: readonly number[]): Float64Array {
  const sum = new Float64Array(vectors[0]?.length ?? 0);
  vectors.forEach((vector, i) => { subtract(sum, -(shares[i] ?? 0), vector); });
  return sum;
}
