/**
 * The slowest natural vibrations of a part, from what forces do to it: with the stiffness K and the masses M, K u = ω² M u. The largest
 * values 1 / ω², which `Search` finds first, belong to the slowest ones.
 */
import type { Moved } from './displace';
import type { Masses } from './masses';
import { farthestBy1 } from './nodes';
import { Search, type Next as Step } from './search';

/** Of values that are 0 but for rounding, relative to the first, nothing moves. */
const NOTHING = 1e-6;
/** Of many frequencies within a few percent of each other `Search` could take a mixture for one of them with less. */
const EXACT = 0.003;

export interface Vibration {
  /** ω² = 1 / `value`. */
  readonly value: number;
  /** x, y, z of each mass, the farthest of which moves by 1. */
  readonly shape: Float32Array<ArrayBuffer>;
  /** Of all the mass, the share that swings along when the supports are shaken along x, y and z (0 to 1; over all vibrations at most 1). */
  readonly moving: readonly [number, number, number];
}

export type Next = Extract<Step, { forces: unknown }> | { readonly vibrations: Vibration[] };

export class Vibrations {
  private readonly search: Search;

  /** `masses`: also of the nodes without any, as they move as well. `places`: x, y, z of each. */
  constructor(private readonly masses: Masses, places: Float32Array, private readonly wanted: number) {
    this.search = new Search({ on: (u) => masses.on(u), least: 0 }, places, wanted, { exact: EXACT, twice: false });
  }

  first(): Next {
    return this.from(this.search.first());
  }

  /** `atLeast` as in `Search`. */
  next(moved: Moved, atLeast = 0): Next {
    return this.from(this.search.next(moved, atLeast));
  }

  private from(step: Step): Next {
    if ('forces' in step) return step;
    const { done, open } = step;
    if (open !== null) throw new Error(`only ${String(done.length)} of ${String(this.wanted)} vibrations were found`);
    return { vibrations: done.filter(({ value }) => value > NOTHING * (done[0]?.value ?? 0)).map(({ value, shape }) => ({ value, shape: farthestBy1(shape), moving: this.moving(shape) })) };
  }

  /** (φ · M e)² / (φ · M φ) of the whole mass, with e a movement of everything by 1 along one axis. */
  private moving(shape: Float32Array): [number, number, number] {
    const forces = this.masses.on(shape);
    const all = this.masses.total * shape.reduce((sum, u, i) => sum + u * (forces[i] ?? 0), 0);
    const along = (c: number) => (all ? forces.reduce((sum, f, i) => (i % 3 === c ? sum + f : sum), 0) ** 2 / all : 0);
    return [along(0), along(1), along(2)];
  }
}
