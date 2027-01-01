/** Runs for several load cases that were saved by version 1.6.0 or before, which had an optimizer of its own for them. */
import type { DesignState } from '../../../interface/protocol';

/** The core multiplies densities, so an empty cell would stay empty. It has none itself. */
const LEAST = 1e-3;

/** As the core goes on with it. `goals`: of how many load cases the worst counts, 1 for their mean. `weighs`: whether the part has a body force. */
export function fromEarlier({ asymptotes, ...rest }: DesignState, goals: number, weighs: boolean): DesignState {
  const { design } = rest;
  // For the mean without a body force the core keeps none.
  if (!(weighs || goals > 1) || !asymptotes?.length) return { ...rest, design: design.map((x) => x || LEAST) };
  // Now there is one value more per cell.
  const count = design.length;
  if (asymptotes.length !== (3 + goals) * count) return { ...rest, asymptotes };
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
