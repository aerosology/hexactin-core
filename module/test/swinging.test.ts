/** What a part swings with besides its own material, designs that are kept symmetric, and the search for the slowest vibrations. */
import { describe, expect, it } from 'vitest';
import type { AnalyzePartSpec, Symmetry } from '../../interface/protocol';
import { average, orbitsOf } from '../src/load-cases/symmetry';
import { areHeld, withOnePull } from '../src/vibration/components';
import { massAt } from '../src/vibration/design';
import { Masses } from '../src/vibration/masses';
import { Search } from '../src/vibration/search';

/** Four nodes at the corners of a square of 2 x 2 in the plane x = 0, and one that the component does not know. */
const PLACES = Float32Array.of(0, -1, -1, 0, 1, -1, 0, -1, 1, 0, 1, 1, 5, 0, 0);
const SHARES = Float32Array.of(3, 3, 3, 3, 0);
const carrying = (at: [number, number, number], mass = 2) => new Masses(new Float64Array(5), PLACES, [{ mass, at, shares: SHARES }]);
const dot = (a: Float32Array, b: Float32Array) => a.reduce((sum, x, i) => sum + x * (b[i] ?? NaN), 0);
/** Each node as a rigid body moves it that goes along `way` and turns by `turn` about the origin. */
const rigid = ([x, y, z]: number[], [a, b, c]: number[]) => Float32Array.from({ length: 15 }, (_, i) => {
  const [px, py, pz] = [0, 1, 2].map((d) => PLACES[3 * Math.floor(i / 3) + d] ?? NaN) as [number, number, number];
  return [(x ?? 0) + (b ?? 0) * pz - (c ?? 0) * py, (y ?? 0) + (c ?? 0) * px - (a ?? 0) * pz, (z ?? 0) + (a ?? 0) * py - (b ?? 0) * px][i % 3] ?? NaN;
});

describe('a component', () => {
  it('moves with its faces as a rigid body does, also beside them', () => {
    const masses = carrying([3, 0, 1]);
    // Twice the kinetic energy over ω²: m |way + turn x at|².
    for (const [way, turn, square] of [[[1, 2, 3], [0, 0, 0], 14], [[0, 0, 0], [0, 0, 1], 9], [[0, 0, 0], [0, 1, 0], 10], [[0, 0, 0], [1, 0, 0], 1]] as const) {
      const u = rigid([...way], [...turn]);
      expect(dot(u, masses.on(u))).toBeCloseTo(2 * square, 5);
    }
  });

  it('pushes back with the same force and moment, and only at its own nodes', () => {
    const masses = carrying([3, 0, 1]);
    const u = Float32Array.from({ length: 15 }, (_, i) => Math.sin(7 * i * i));
    const v = Float32Array.from({ length: 15 }, (_, i) => Math.cos(3 * i * i));
    expect(dot(u, masses.on(v))).toBeCloseTo(dot(v, masses.on(u)), 5);
    expect([...masses.on(u).slice(12)]).toEqual([0, 0, 0]);
  });

  it('counts in the mass of all, and refuses faces that no node is at', () => {
    const masses = carrying([0, 0, 0], 5);
    masses.set(Float64Array.of(1, 1, 1, 1, 1));
    expect(masses.total).toBe(10);
    expect(() => new Masses(new Float64Array(5), PLACES, [{ mass: 1, at: [0, 0, 0], shares: new Float32Array(5) }])).toThrow('no node');
  });
});

it('a faint place has less mass than stiffness would allow, without a jump where that begins', () => {
  expect(massAt(1)).toEqual([1, 1]);
  const [below, above] = [massAt(0.1 - 1e-9), massAt(0.1)];
  expect(below[0]).toBeCloseTo(above[0], 8);
  expect(below[1]).toBeCloseTo(above[1], 6);
  expect(massAt(0.01)[0]).toBeLessThan(0.01 ** 3);
  for (const rho of [0.03, 0.06, 0.09]) expect(massAt(rho)[1]).toBeCloseTo((massAt(rho + 1e-6)[0] - massAt(rho - 1e-6)[0]) / 2e-6, 5);
});

describe('a design that is kept symmetric', () => {
  const grid = (cells: [number, number, number]) => ({ cells, size: [1, 1, 1] as const, origin: [0, 0, 0] as const });
  const counted = (cells: [number, number, number], ...symmetry: Symmetry[]) => new Set(orbitsOf(grid(cells), symmetry)).size;

  it('has alike cells where the symmetry says so', () => {
    expect([...orbitsOf(grid([4, 1, 1]), ['x'])]).toEqual([0, 1, 1, 0]);
    expect([...orbitsOf(grid([2, 2, 1]), ['x=y'])]).toEqual([0, 1, 1, 3]);
    expect([...orbitsOf(grid([2, 2, 1]), ['x=-y'])]).toEqual([0, 1, 2, 0]);
    expect(counted([4, 4, 1], 'turn-z')).toBe(4);
    expect(counted([4, 4, 1], 'x', 'y')).toBe(4);
    expect(counted([4, 4, 1], 'x', 'x=y')).toBe(3);
    expect(counted([4, 2, 6], 'x', 'y', 'z')).toBe(6);
  });

  it('gives alike cells their mean', () => {
    const values = Float64Array.of(1, 2, 4, 7);
    average(values, orbitsOf(grid([4, 1, 1]), ['x']));
    expect([...values]).toEqual([4, 3, 3, 4]);
  });
});

describe('what the engine is told of components', () => {
  const component = { mass: 1, at: [0, 0, 0] as const, triangles: Uint32Array.of(7) };
  const weight = { type: 'body-force', force: [0, 0, -1] } as const;

  it('is one load after those of the part, of which the weight alone is one as well', () => {
    const loadsOf = (part: Pick<AnalyzePartSpec, 'conditions' | 'loads'>, ...components: (typeof component)[]) => withOnePull(part, components).loads;
    expect(loadsOf({ conditions: [] }, component, component)).toEqual([[0, 1]]);
    expect(loadsOf({ conditions: [weight] }, component)).toEqual([[], [1]]);
    expect(loadsOf({ conditions: [weight], loads: [[], []] }, component)).toEqual([[], [], [1]]);
    expect(withOnePull({ conditions: [weight] }, [])).toEqual({ conditions: [weight] });
  });

  it('holds only with material at the nodes of each', () => {
    const at = (...shares: number[]) => ({ mass: 1, at: [0, 0, 0] as const, shares: Float32Array.from(shares) });
    expect(areHeld([at(1, 1, 0), at(0, 1, 1)], Float32Array.of(0, 2, 0))).toBe(true);
    expect(areHeld([at(1, 1, 0), at(0, 0, 1)], Float32Array.of(0, 2, 0))).toBe(false);
  });
});

it('the search is as exact as before for what counts, and asks for less where little counts', () => {
  const size = 300;
  // Of a stiffness of 1: two are nearly alike, the others far from them.
  const values = Float32Array.from({ length: size }, (_, i) => [1, 0.97, 0.5, 0.45][i] ?? 0.4 / (1 + i / 20));
  const places = Float32Array.from({ length: size }, (_, i) => Math.sin(i * i));
  const find = (weight?: (share: number) => number) => {
    const search = new Search({ on: (u) => u.map((x, i) => x * (values[i] ?? NaN)), least: 0 }, places, 4, { exact: 0.01, twice: false, ...(weight && { weight }) });
    let [next, forces] = [search.first(), 0];
    while ('forces' in next) {
      forces += next.forces.length;
      next = search.next({ moved: next.forces, left: next.forces.map(() => null) });
    }
    return { found: next.done.map(({ value }) => value), forces };
  };
  const [all, some] = [find(), find((share) => share ** 8)];
  expect(some.forces).toBeLessThan(all.forces);
  for (const { found } of [all, some]) {
    expect(Math.abs((found[0] ?? NaN) - 1)).toBeLessThan(1e-3);
    expect(Math.abs((found[1] ?? NaN) - 0.97)).toBeLessThan(1e-3);
  }
  expect(some.found).toHaveLength(4);
  // Even one that hardly counts must be close enough that it is known to hardly count.
  expect(Math.abs((some.found[2] ?? NaN) - 0.5)).toBeLessThan(0.05);
});
