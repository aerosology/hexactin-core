import { describe, expect, it } from 'vitest';
import { eigen } from '../src/vibration/eigen';
import { Masses } from '../src/vibration/masses';
import { Vibrations } from '../src/vibration/modes';

/** Masses in a row between springs, each free along x, y and z: the first spring is fixed, the other end free. */
function chain(count: number, stiffness: readonly [number, number, number], mass = 1) {
  const masses = new Float64Array(count).fill(mass);
  const places = Float32Array.from({ length: 3 * count }, (_, i) => (i % 3 === 0 ? i / 3 : 0));
  /** Each spring carries the forces of all masses behind it. */
  const moved = (force: Float32Array) => {
    const u = new Float32Array(3 * count);
    for (let c = 0; c < 3; c++) {
      let carried = 0;
      for (let n = 0; n < count; n++) carried += force[3 * n + c] ?? 0;
      let way = 0;
      for (let n = 0; n < count; n++) {
        way += carried / (stiffness[c] ?? 1);
        u[3 * n + c] = way;
        carried -= force[3 * n + c] ?? 0;
      }
    }
    return u;
  };
  /** ω² = 4 k/m sin²((2j - 1) π / (4n + 2)) */
  const exact = stiffness.flatMap((k) => Array.from({ length: count }, (_, j) => ((4 * k) / mass) * Math.sin(((2 * j + 1) * Math.PI) / (4 * count + 2)) ** 2)).sort((a, b) => a - b);
  return { masses, places, moved, exact };
}

/** `rough`: so large a share of each force is left over. */
function find({ masses, places, moved }: ReturnType<typeof chain>, wanted: number, rough = 0) {
  const search = new Vibrations(new Masses(masses, places), places, wanted);
  let next = search.first();
  let asked = 0;
  while ('forces' in next) {
    asked += next.forces.length;
    const left = next.forces.map((f) => f.map((x, i) => rough * Math.SQRT2 * Math.sin(i * i) * x));
    next = search.next({ moved: next.forces.map((f, k) => moved(f.map((x, i) => x - (left[k]?.[i] ?? NaN)))), left: rough ? left : left.map(() => null) });
  }
  return { vibrations: next.vibrations, asked };
}

const close = (found: readonly number[], exact: readonly number[], by: number) => {
  expect(found).toHaveLength(exact.length);
  found.forEach((x, i) => {
    expect(Math.abs(x / (exact[i] ?? NaN) - 1)).toBeLessThan(by);
  });
};

describe('the vibrations of a chain', () => {
  it('are those of the formula, also where two or three have the same frequency', () => {
    for (const stiffness of [[1, 2.3, 5.1], [1, 1, 7], [1, 1, 1]] as const) {
      const one = chain(400, stiffness);
      const { vibrations, asked } = find(one, 6);
      // ω²: the frequency is half as far off. What is still wrong with a movement, at most 0.01, counts squared.
      close(vibrations.map(({ value }) => 1 / value), one.exact.slice(0, 6), 2e-4);
      expect(asked).toBeLessThan(45);
    }
  });

  it('are the same from movements under forces of which a tenth is left over', () => {
    const one = chain(400, [1, 1, 5.1]);
    const { vibrations, asked } = find(one, 6, 0.1);
    close(vibrations.map(({ value }) => 1 / value), one.exact.slice(0, 6), 1e-4);
    expect(asked).toBeLessThan(60);
  });

  it('are told apart where eight are within a percent of each other', () => {
    let state = 1;
    const random = () => (state = (state * 48_271) % 2_147_483_647) / 2_147_483_647;
    const errors = Array.from({ length: 10 }, () => {
      const [value, places] = [Float32Array.from({ length: 600 }, () => 0.7 * random() ** 2), Float32Array.from({ length: 600 }, random)];
      for (let i = 0; i < 8; i++) value[Math.floor(600 * random())] = 1 - 0.02 * random();
      const moved = (force: Float32Array) => Float32Array.from(force, (f, i) => f * (value[i] ?? NaN));
      const { vibrations } = find({ masses: new Float64Array(200).fill(1), places, moved, exact: [] }, 6, 0.1);
      const exact = value.toSorted().reverse();
      return Math.max(...vibrations.map((found, i) => Math.abs(found.value / (exact[i] ?? NaN) - 1)));
    }).sort((a, b) => a - b);
    // A mixture of two is off by up to 0.01, and a few are left.
    expect(errors[5]).toBeLessThan(1e-3);
    expect(errors[9]).toBeLessThan(6e-3);
  });

  it('are independent of each other and move the farthest mass by 1', () => {
    const { vibrations } = find(chain(300, [1, 1, 3]), 6);
    for (const [i, { shape }] of vibrations.entries()) {
      const lengths = Array.from({ length: 300 }, (_, n) => Math.hypot(...shape.subarray(3 * n, 3 * n + 3)));
      expect(Math.max(...lengths)).toBeCloseTo(1, 5);
      for (const { shape: other } of vibrations.slice(0, i)) expect(Math.abs(shape.reduce((s, x, k) => s + x * (other[k] ?? 0), 0))).toBeLessThan(1e-2);
    }
  });

  it('take the known share of the mass along, each only its own way', () => {
    const count = 300;
    const { vibrations } = find(chain(count, [1, 2.3, 5.1]), 6);
    // Shape sin(n θ): Σ sin(n θ) = cot(θ/2) / 2 for the angles of this chain, Σ sin² = (2 count + 1) / 4
    const share = (j: number) => 1 / (Math.tan(((2 * j + 1) * Math.PI) / (4 * count + 2)) ** 2 * (2 * count + 1) * count);
    const way = [0, 0, 0];
    for (const { moving } of vibrations) {
      const axis = moving.indexOf(Math.max(...moving));
      const nth = way[axis] ?? NaN;
      close([moving[axis] ?? NaN], [share(nth)], 1e-3);
      way[axis] = nth + 1;
      expect(moving.reduce((sum, x) => sum + x, 0) - (moving[axis] ?? NaN)).toBeLessThan(1e-6);
    }
    expect(way).toEqual([3, 2, 1]);
  });

  it('only scale with the unit of the mass', () => {
    const [one, other] = [1, 1e-12].map((mass) => find(chain(200, [1, 2, 3], mass), 6).vibrations);
    close(one?.map(({ value }) => value * 1e-12) ?? [], other?.map(({ value }) => value) ?? [], 1e-6);
  });

  it('are fewer where there are not as many', () => {
    const few = chain(1, [1, 2, 4]);
    close(find(few, 6).vibrations.map(({ value }) => 1 / value), [1, 2, 4], 1e-6);
    // Nothing moves along z, as in a plane problem.
    const flat = chain(2, [1, 2, Infinity]);
    close(find(flat, 6).vibrations.map(({ value }) => 1 / value), flat.exact.slice(0, 4), 1e-6);
  });
});

it('values and vectors of a matrix are found', () => {
  const { values, vectors } = eigen([[2, 1, 0], [1, 2, 0], [0, 0, 5]]);
  close(values, [5, 3, 1], 1e-14);
  expect(Math.abs((vectors[1]?.[0] ?? 0) * Math.SQRT2)).toBeCloseTo(1, 12);
  expect(vectors[1]?.[0]).toBeCloseTo(vectors[1]?.[1] ?? NaN, 12);
});
