/** Numbers without a pattern, the same for every part and mesh. */
function* numbers(): Generator<number, never> {
  let state = 1;
  for (;;) {
    state = (state * 48_271) % 2_147_483_647;
    yield (2 * state) / 2_147_483_647 - 1;
  }
}

/**
 * Smooth movements of the whole part that share no symmetry, so that nothing that is looked for is missing in them. They depend
 * on the place only, not on the mesh. `places`: x, y, z of each node.
 */
export function smoothMovements(places: Float32Array, count: number): Float32Array<ArrayBuffer>[] {
  const [low, high] = [[Infinity, Infinity, Infinity], [-Infinity, -Infinity, -Infinity]];
  for (let i = 0; i < places.length; i++) {
    const [x, d] = [places[i] ?? 0, i % 3];
    if (x < (low[d] ?? 0)) low[d] = x;
    if (x > (high[d] ?? 0)) high[d] = x;
  }
  const half = Math.max(...high.map((h, d) => h - (low[d] ?? 0))) / 2 || 1;
  const middle = high.map((h, d) => (h + (low[d] ?? 0)) / 2);
  const random = numbers();
  return Array.from({ length: count }, () => {
    const vector = new Float32Array(places.length);
    for (let c = 0; c < 3; c++) {
      const w = Array.from({ length: 10 }, () => random.next().value);
      const [one = 0, ax = 0, ay = 0, az = 0, xx = 0, yy = 0, zz = 0, xy = 0, yz = 0, zx = 0] = w;
      for (let i = 0; i < places.length; i += 3) {
        const x = ((places[i] ?? 0) - (middle[0] ?? 0)) / half;
        const y = ((places[i + 1] ?? 0) - (middle[1] ?? 0)) / half;
        const z = ((places[i + 2] ?? 0) - (middle[2] ?? 0)) / half;
        vector[i + c] = one + ax * x + ay * y + az * z + xx * x * x + yy * y * y + zz * z * z + xy * x * y + yz * y * z + zx * z * x;
      }
    }
    return vector;
  });
}
