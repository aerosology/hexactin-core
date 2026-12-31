import type { Effect } from '../../interface/protocol';

/** As `packed` in core/topo-wasm/src/optimize.rs writes them. */
export function effectsOf(packed: Float64Array): Effect[] {
  return Array.from({ length: packed.length / 10 }, (_, condition) => {
    const [kind = 0, ax = 0, ay = 0, az = 0, bx = 0, by = 0, bz = 0, cx = 0, cy = 0, cz = 0] = packed.subarray(10 * condition);
    if (kind === 0) return { type: 'none' };
    if (kind === 1) return { type: 'moved', center: [ax, ay, az], displacement: [bx, by, bz], force: [cx, cy, cz] };
    return { type: 'holds', center: [ax, ay, az], force: [bx, by, bz], moment: [cx, cy, cz] };
  });
}
