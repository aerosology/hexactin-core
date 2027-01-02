/**
 * Runs for load cases that were saved by version 1.6.1 or before, with `maxStress` by 1.10.0 or before, and with `vibration` by 1.13.0 or before. These
 * had an optimizer of its own for them.
 */
import type { DesignState } from '../../../interface/protocol';

/** The core multiplies densities, so an empty cell would stay empty. It has none itself, except for those that `nearMaterial` leaves out. */
const LEAST = 1e-3;

/**
 * As the core goes on with it, also if it has been a run for another goal. `derivatives`: of how many functions that optimizer kept them, for the worst case and for `maxStress` one of each
 * load case, in the latter also one of the goal, for `leastFrequency` two; otherwise 1. `remembers`: also for the mean, as with a body force or `vibration`.
 */
export function fromEarlier({ asymptotes, ...rest }: DesignState, derivatives: number, remembers: boolean): DesignState {
  const { design } = rest;
  // For the mean alone the core keeps none.
  if (!(remembers || derivatives > 1) || !asymptotes?.length) return { ...rest, design: design.map((x) => x || LEAST) };
  // Now there is one value more per cell.
  const count = design.length;
  if (asymptotes.length !== (3 + derivatives) * count || isOfCore(asymptotes, count)) return { ...rest, asymptotes };
  // The last design, the one before, the distance of both asymptotes from the last one, and derivatives that are not needed.
  const converted = new Float64Array(4 * count);
  converted.set(asymptotes.subarray(0, 2 * count));
  for (let i = 0; i < count; i++) {
    const [last, distance] = [asymptotes[i] ?? NaN, asymptotes[2 * count + i] ?? NaN];
    converted[2 * count + i] = last - distance;
    converted[3 * count + i] = last + distance;
  }
  return { ...rest, asymptotes: converted };
}

/** Whether the third and fourth value of each cell, its asymptotes, are on both sides of its last design. The same length can be that of another goal. */
const isOfCore = (asymptotes: Float64Array, count: number): boolean =>
  asymptotes.subarray(0, count).every((last, i) => (asymptotes[2 * count + i] ?? NaN) < last && last < (asymptotes[3 * count + i] ?? NaN));
