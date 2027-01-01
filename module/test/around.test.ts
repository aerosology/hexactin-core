import { expect, it } from 'vitest';
import { aroundPart } from '../src/vibration/around';

it('what lies around a part moves along with its nearest side, however far away', () => {
  const [nx, ny, nz] = [12, 5, 4];
  const count = (nx + 1) * (ny + 1) * (nz + 1);
  // Its two ends, of which one moves by (1, 2, 3) and the other one the opposite way
  const nodes = Uint32Array.from([...Array(count).keys()].filter((n) => n % (nx + 1) === 0 || n % (nx + 1) === nx));
  const all = new Float32Array(3 * count);
  for (const n of nodes) all.set(n % (nx + 1) === 0 ? [1, 2, 3] : [-1, -2, -3], 3 * n);
  aroundPart(all, nodes, [nx, ny, nz]);
  for (let n = 0; n < count; n++) {
    const side = Math.sign(nx / 2 - (n % (nx + 1))); // in the middle both alike
    expect([...all.subarray(3 * n, 3 * n + 3)].map((x) => x + 0)).toEqual([side, 2 * side, 3 * side].map((x) => x + 0));
  }
});
