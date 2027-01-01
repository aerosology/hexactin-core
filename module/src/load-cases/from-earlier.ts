/** Runs for the mean of several load cases that were saved by version 1.5.0 or before, which had an optimizer of its own for them. */
import type { DesignState } from '../../../interface/protocol';

/** The core multiplies densities, so an empty cell would stay empty. It has none itself. */
const LEAST = 1e-3;

/** As the core goes on with it. */
export function fromEarlier(state: DesignState): DesignState {
  const { design, asymptotes } = state;
  if (!asymptotes?.length) return { ...state, design: design.map((x) => x || LEAST) };
  // Now there are five values per cell.
  const count = design.length;
  if (asymptotes.length !== 4 * count) return state;
  // The last design, the one before, the distance of both asymptotes from the last one, and a derivative that is not needed.
  const converted = asymptotes.slice();
  for (let i = 0; i < count; i++) {
    const [last, distance] = [asymptotes[i] ?? NaN, asymptotes[2 * count + i] ?? NaN];
    converted[2 * count + i] = last - distance;
    converted[3 * count + i] = last + distance;
  }
  return { ...state, asymptotes: converted };
}
