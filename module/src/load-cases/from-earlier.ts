/** Runs for several load cases that were saved by version 1.6.1 or before, with `maxStress` by 1.10.0 or before. These had an optimizer of its own for them. */
import type { DesignState } from '../../../interface/protocol';

/** The core multiplies densities, so an empty cell would stay empty. It has none itself. */
const LEAST = 1e-3;

/**
 * As the core goes on with it, also if it has been a run for another goal. `derivatives`: of how many functions that optimizer kept them, for the worst case and for `maxStress` one of each
 * load case, in the latter also one of the goal; 1 for the mean. `weighs`: whether the part has a body force.
 */
export function fromEarlier({ asymptotes, finished, ...others }: DesignState, derivatives: number, weighs: boolean): DesignState {
  // That of one load says nothing about several.
  const rest = { ...others, ...((derivatives < 3 || typeof finished === 'object') && { finished }) };
  const { design } = rest;
  // For the mean without a body force the core keeps none.
  if (!(weighs || derivatives > 1) || !asymptotes?.length) return { ...rest, design: design.map((x) => x || LEAST) };
  // Now there is one value more per cell.
  const count = design.length;
  if (asymptotes.length !== (3 + derivatives) * count) return { ...rest, asymptotes };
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
