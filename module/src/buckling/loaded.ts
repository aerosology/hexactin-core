/** A force below this share of the largest is left over from rounding. */
const ROUNDING = 1e-6;

export interface Held {
  /** The part made solid where a load acts, about half a cell deep, as when its stress is computed; null if it is solid there. */
  readonly solid: Float32Array | null;
  /** As they came. */
  readonly loads: readonly Float32Array[];
}

export function withLoaded(density: Float32Array, level: number, loads: readonly Float32Array[]): Held {
  const solid = density.slice();
  let changed = false;
  for (const load of loads) {
    const least = ROUNDING * load.reduce((most, f) => Math.max(most, Math.abs(f)), 0);
    for (let i = 0; i < load.length; i++) {
      const node = Math.floor(i / 3);
      if (Math.abs(load[i] ?? 0) > least && (solid[node] ?? 0) <= level) {
        solid[node] = 1;
        changed = true;
      }
    }
  }
  return { solid: changed ? solid : null, loads };
}
