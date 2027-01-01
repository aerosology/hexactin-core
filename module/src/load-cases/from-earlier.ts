/** Runs for the mean of several load cases that were saved by version 1.5.0 or before, which had an optimizer of its own for them. */
import type { DesignState } from '../../../interface/protocol';

/** The core multiplies densities, so an empty cell would stay empty. It has none itself. */
const LEAST = 1e-3;

/** As the core goes on with it. `weighs`: whether the part has a body force. Without one the core keeps no `asymptotes`; a run for the worst case does. */
export function fromEarlier({ asymptotes, ...rest }: DesignState, weighs: boolean): DesignState {
  const { design } = rest;
  if (!weighs || !asymptotes?.length) return { ...rest, design: design.map((x) => x || LEAST) };
  // Now there are five values per cell.
  const count = design.length;
  if (asymptotes.length !== 4 * count) return { ...rest, asymptotes };
  // The last design, the one before, the distance of both asymptotes from the last one, and a derivative that is not needed.
  const converted = asymptotes.slice();
  for (let i = 0; i < count; i++) {
    const [last, distance] = [asymptotes[i] ?? NaN, asymptotes[2 * count + i] ?? NaN];
    converted[2 * count + i] = last - distance;
    converted[3 * count + i] = last + distance;
  }
  return { ...rest, asymptotes: converted };
}
