/** What a part swings with besides its own material. */
import { describe, expect, it } from 'vitest';
import type { AnalyzePartSpec } from '../../interface/protocol';
import { areHeld, withOnePull } from '../src/vibration/components';
import { Masses } from '../src/vibration/masses';

/** Four nodes at the corners of a square of 2 x 2 in the plane x = 0, and one that the component does not know. */
const PLACES = Float32Array.of(0, -1, -1, 0, 1, -1, 0, -1, 1, 0, 1, 1, 5, 0, 0);
const SHARES = Float32Array.of(3, 3, 3, 3, 0);
const carrying = (at: [number, number, number], mass = 2, own = 0) => new Masses(new Float64Array(5).fill(own), PLACES, [{ mass, at, shares: SHARES }]);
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
    expect(carrying([0, 0, 0], 5, 1).total).toBe(10);
    expect(() => new Masses(new Float64Array(5), PLACES, [{ mass: 1, at: [0, 0, 0], shares: new Float32Array(5) }])).toThrow('no node');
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
