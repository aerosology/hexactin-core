import { describe, expect, it } from 'vitest';
import { StressForces } from '../src/buckling/forces';
import { EXACT, Search } from '../src/vibration/search';

const SIZE = [1, 2, 0.5] as const;
const grid = { cells: [2, 2, 2], size: SIZE, origin: [0, 0, 0] } as const;
const YOUNG = 1000;
type Point = readonly [number, number, number];

/** x, y, z of each node of the grid, moved by `of`. */
const moved = (of: (at: Point) => Point) => Float32Array.from(Array.from({ length: 27 }, (_, n) => of([SIZE[0] * (n % 3), SIZE[1] * (Math.floor(n / 3) % 3), SIZE[2] * Math.floor(n / 9)])).flat());
const dot = (a: Float32Array, b: Float32Array) => a.reduce((sum, x, i) => sum + x * (b[i] ?? NaN), 0);
/** Under pressure along x, that shortens by 1 %. */
const pressed = (filled: Float32Array, poisson = 0) => new StressForces(filled, moved(([x]) => [-0.01 * x, 0, 0]), grid, { young: YOUNG, poisson });
const all = (share: number) => new Float32Array(8 * 8).fill(share);

describe('the forces of the stress', () => {
  it('push aside what is under pressure, by the stress and the volume of material', () => {
    const tilted = moved(([x]) => [0, 0.1 * x, 0]);
    // σ = 10 over a volume of 8, times the square of the slope
    for (const share of [1, 0.25]) expect(dot(tilted, pressed(all(share)).on(tilted))).toBeCloseTo(0.8 * share, 5);
    // Across the pressure nothing is pushed.
    const sheared = moved(([, y]) => [0, 0, 0.1 * y]);
    expect(dot(sheared, pressed(all(1)).on(sheared))).toBeCloseTo(0, 6);
  });

  it('are none in cells without material', () => {
    const filled = all(1);
    filled.fill(0, 0, 32);
    const part = pressed(filled);
    expect([...part.nodes]).toEqual(Array.from({ length: 18 }, (_, i) => 9 + i));
    const tilted = new Float32Array(moved(([x]) => [0, 0.1 * x, 0]).subarray(27));
    expect(dot(tilted, part.on(tilted))).toBeCloseTo(0.4, 5);
  });
});

it('the strain is that of a stretched bar, and nothing where it only turns', () => {
  const part = pressed(all(1));
  // Along x without the sides moving: 2/3 of the strain
  for (const strain of part.strainAt(moved(([x]) => [0.03 * x, 0, 0]))) expect(strain).toBeCloseTo(0.02, 6);
  for (const strain of part.strainAt(moved(([x, y]) => [-0.1 * y, 0.1 * x, 0]))) expect(strain).toBeCloseTo(0, 6);
});

describe('what cells are too stiff by', () => {
  const uneven = Float32Array.from({ length: 64 }, (_, i) => [1, 0, 0.3, 0.7, 0, 1, 1, 0.2][(i + Math.floor(i / 8)) % 8] ?? NaN);

  it('is nothing where the strain is constant, also in cells that are partly filled', () => {
    const stretched = moved(([x, y, z]) => [0.1 * x + 0.2 * y, 0.3 * z - 0.1 * y, 0.05 * x + 0.1 * z]);
    for (const filled of [all(1), uneven]) expect(Math.abs(dot(stretched, pressed(filled, 0.3).excessOn(stretched)))).toBeLessThan(1e-6);
  });

  it('is the energy of the shear when they bend', () => {
    // u = xz, w = -x²/2 at the nodes: a rod bends with ∂u/∂x = z, but between straight sides the shear is not 0.
    const bent = moved(([x, , z]) => [(x - 1) * (z - 0.5), 0, 0]);
    const own = moved(([x, , z]) => [(x - 1) * (z - 0.5), 0, -((x - 1) ** 2) / 2]);
    const part = pressed(all(1));
    const [free, exact] = [bent, own].map((u) => dot(u, part.excessOn(u))) as [number, number];
    // Without the way to the side the shear is x - 1, of which each cell can only take what varies in it: G (1/12) for each of 8 cells of volume 1.
    expect(free).toBeCloseTo((YOUNG / 2) * 8 * (1 / 12), 2);
    expect(exact).toBeCloseTo(free, 2);
  });

  it('is never more than their whole energy', () => {
    const mu = YOUNG / 2.6;
    const lambda = (YOUNG * 0.3) / (1.3 * 0.4);
    let state = 1;
    const random = Float32Array.from({ length: 81 }, () => { state = (state * 48_271) % 2_147_483_647; return state / 2_147_483_647 - 0.5; });
    // An upper bound of the energy from the derivatives, by brute force over the Gauss points
    const energy = (filled: Float32Array) => {
      const g = 1 / Math.sqrt(3);
      let sum = 0;
      for (let cell = 0; cell < 8; cell++) for (let q = 0; q < 8; q++) {
        const d = Array.from({ length: 9 }, () => 0);
        for (let a = 0; a < 8; a++) {
          const bit = (n: number, axis: number) => (n >> axis) & 1;
          const node = bit(cell, 0) + bit(a, 0) + 3 * (bit(cell, 1) + bit(a, 1)) + 9 * (bit(cell, 2) + bit(a, 2));
          for (let k = 0; k < 3; k++) {
            const slope = [0, 1, 2].reduce((p, axis) => p * (axis === k ? (bit(a, axis) ? 1 : -1) / (SIZE[axis] ?? NaN) : (1 + (bit(a, axis) === bit(q, axis) ? g : -g)) / 2), 1);
            for (let c = 0; c < 3; c++) d[3 * c + k] = (d[3 * c + k] ?? NaN) + slope * (random[3 * node + c] ?? NaN);
          }
        }
        const at = (i: number, j: number) => d[3 * i + j] ?? NaN;
        const trace = at(0, 0) + at(1, 1) + at(2, 2);
        let density = lambda * trace * trace;
        for (let i = 0; i < 3; i++) for (let j = 0; j < 3; j++) density += (mu / 2) * (at(i, j) + at(j, i)) ** 2;
        sum += (1 / 8) * (filled[8 * cell + q] ?? NaN) * density;
      }
      return sum;
    };
    for (const filled of [all(1), uneven]) {
      const excess = dot(random, pressed(filled, 0.3).excessOn(random));
      expect(excess).toBeGreaterThanOrEqual(0);
      expect(excess).toBeLessThan(energy(filled));
    }
  });
});

describe('the search', () => {
  /** Nodes on springs of their own, on which the stress acts with `values` times the stiffness along x, y and z. `soft`: the share that is too much of each. `rough`: that of the forces that is left over. `atLeast` as in `Search`. */
  function search(count: number, of: (i: number) => number, wanted: number, soft: (i: number) => number = () => 0, rough = 0, atLeast = 0) {
    const stiffness = Float32Array.from({ length: 3 * count }, (_, i) => 1 + (i % 7));
    const times = (share: (i: number) => number) => (u: Float32Array) => Float32Array.from(u, (x, i) => share(i) * (stiffness[i] ?? NaN) * x);
    const found = new Search({ on: times(of), excessOn: times(soft), least: 1e-3 }, Float32Array.from({ length: 3 * count }, (_, i) => Math.sin(i * i)), wanted, { exact: EXACT, twice: true });
    let [next, rounds] = [found.first(), 0];
    for (; 'forces' in next; rounds++) {
      const left = next.forces.map((f) => f.map((x, i) => rough * Math.SQRT2 * Math.sin(i * i) * x));
      next = found.next({ moved: next.forces.map((f, k) => f.map((x, i) => (x - (left[k]?.[i] ?? NaN)) / (stiffness[i] ?? NaN))), left: rough ? left : left.map(() => null) }, atLeast);
    }
    return { values: next.done.map(({ value }) => value), open: next.open, rounds };
  }
  const close = (found: readonly number[], known: readonly number[], by = 1e-3) => {
    expect(found).toHaveLength(known.length);
    known.forEach((value, i) => { expect(Math.abs((found[i] ?? NaN) / value - 1)).toBeLessThan(by); });
  };

  it('finds the largest values, also two that are equal, whatever lies below 0', () => {
    const { values, open } = search(100, (i) => (i < 2 ? 0.5 : i === 2 ? 0.4 : i === 3 ? -3 : 0.2 * Math.sin(i)), 3);
    close(values, [0.5, 0.5, 0.4]);
    expect(open).toBeNull();
  });

  it('puts first what buckles first because its cells bend, also behind many that are thick', () => {
    // 20 with 0.25 and one that has 0.22, or 0.33 without what is too much
    const { values } = search(100, (i) => (i < 20 ? 0.25 - i / 1e4 : i === 20 ? 0.22 : 0.1 * Math.sin(i)), 3, (i) => (i === 20 ? 1 / 3 : 0.02));
    close(values, [0.33, 0.25 / 0.98, 0.2499 / 0.98], 0.01);
  });

  it('finds the same with a tenth of the forces left over', () => {
    const { values } = search(100, (i) => (i < 20 ? 0.25 - i / 1e4 : i === 20 ? 0.22 : 0.1 * Math.sin(i)), 3, (i) => (i === 20 ? 1 / 3 : 0.02), 0.1);
    close(values, [0.33, 0.25 / 0.98, 0.2499 / 0.98], 0.01);
    close(search(100, (i) => (i < 2 ? 0.5 : i === 2 ? 0.4 : i === 3 ? -3 : 0.2 * Math.sin(i)), 3, () => 0, 0.1).values, [0.5, 0.5, 0.4]);
  });

  it('finds the largest among very many that are nearly equal', () => {
    for (const place of [7, 100, 250]) close(search(100, (i) => (i === place ? 0.35 : 0.33 - i / 1e5), 3).values, [0.35, 0.33, 0.33], 0.01);
  });

  it('comes to an end where very many are nearly equal', () => {
    const { values } = search(100, (i) => 0.3 - (i / 300) * 0.015, 3);
    expect(values[0]).toBeGreaterThan(0.297);
  });

  it('finds none where all are below 0, and few where there are few', () => {
    expect(search(100, (i) => -1 - Math.sin(i), 3)).toMatchObject({ values: [], open: null });
    const { values, open } = search(100, (i) => (i === 5 ? 2 : i % 3 ? 0 : -1), 3);
    close(values, [2]);
    expect(open).toBeNull();
  });

  it('ends earlier with what is still wanted, but only once its largest is exact', () => {
    const of = (i: number) => (i < 20 ? 0.25 - i / 1e4 : i === 20 ? 0.22 : 0.1 * Math.sin(i));
    const soft = (i: number) => (i === 20 ? 1 / 3 : 0.02);
    const all = search(100, of, 12, soft);
    const some = search(100, of, 12, soft, 0, 0.3);
    close(some.values, [0.33], 0.01);
    expect(some.rounds).toBeLessThan(all.rounds);
    expect(search(100, of, 3, soft, 0, 0.4)).toMatchObject({ values: [], open: null });
    // As large as the least that is wanted, but for rounding
    close(search(100, of, 3, soft, 0, 0.33 * 1.0001).values, [0.33], 0.01);
  });

  it('is content with a part on which nothing acts', () => {
    expect(search(10, () => 0, 3)).toMatchObject({ values: [], open: null });
  });
});
