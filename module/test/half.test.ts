import { describe, expect, it } from 'vitest';
import { EngineError, type Engine } from '../../interface/client';
import type { FaceCondition, FoundSymmetry, GridSpec, HalfPart } from '../../interface/protocol';
import { Half, halvesOf } from '../src/vibration/half';
import { largestOf, sideBySide } from '../src/vibration/side-by-side';

const GRID: GridSpec = { cells: [4, 6, 3], size: [1, 2, 3], origin: [10, 20, 30] };
const count = GRID.cells.reduce((product, n) => product * (n + 1), 1);
/** From the middle of the part, in cells. */
const placeOf = (node: number): [number, number, number] => [(node % 5) - 2, (Math.floor(node / 5) % 7) - 3, Math.floor(node / 35)];

describe('half of a grid', () => {
  // kept beyond x: x is odd in x, y and z are even; reversed beyond y: x and z are odd in y, y is even
  const movementAt = ([x, y, z]: readonly [number, number, number]) => [x * y * (1 + z), 3 + x * x + y * y, y * (2 + x * x + z)];
  const half = new Half(GRID, ['kept', 'reversed', null]);

  it('has the lower side of each plane, and unfolds to the whole', () => {
    expect(half.grid).toEqual({ ...GRID, cells: [2, 3, 3] });
    const whole = Float32Array.from({ length: 3 * count }, (_, i) => movementAt(placeOf(Math.floor(i / 3)))[i % 3] ?? NaN);
    const [x, y, z] = [0, 1, 2].map((c) => half.own(Float32Array.from({ length: count }, (_, n) => whole[3 * n + c] ?? NaN)));
    expect(x).toHaveLength(3 * 4 * 4);
    expect(half.movement(Float32Array.from({ length: 3 * 3 * 4 * 4 }, (_, i) => [x, y, z][i % 3]?.[Math.floor(i / 3)] ?? NaN)).map((u) => u + 0)).toEqual(whole.map((u) => u + 0));
  });

  it('names the nodes of the whole in rising order, those on a plane once', () => {
    // On the plane of x, one beside that of y, on the lowest layer
    expect([...half.nodes(Uint32Array.of(2 + 3 * 2))]).toEqual([2 + 5 * 2, 2 + 5 * 4]);
    expect([...half.nodes(Uint32Array.of(0))]).toEqual([0, 4, 30, 34]);
  });

  it('turns the eighths of each cell around', () => {
    // The distance of an eighth from both planes, and its height
    const shares = (cells: readonly number[]) => Float32Array.from({ length: 8 * (cells[0] ?? 0) * (cells[1] ?? 0) * 3 }, (_, i) => {
      const [cell, q] = [Math.floor(i / 8), i % 8];
      const [nx = 0, ny = 0] = cells;
      const at = [2 * (cell % nx) + (q & 1), 2 * (Math.floor(cell / nx) % ny) + ((q >> 1) & 1), 2 * Math.floor(cell / (nx * ny)) + (q >> 2)];
      return Math.abs((at[0] ?? 0) + 0.5 - 4) + 10 * Math.abs((at[1] ?? 0) + 0.5 - 6) + 100 * (at[2] ?? 0);
    });
    expect(half.eighths(shares(half.grid.cells))).toEqual(shares(GRID.cells));
  });

  it('tells along which axes both sides move together', () => {
    const together = (beyond: HalfPart) => [0, 1, 2].map((axis) => new Half(GRID, beyond).isTogether(axis));
    expect(together([null, null, null])).toEqual([true, true, true]);
    expect(together(['kept', null, null])).toEqual([false, true, true]);
    expect(together(['reversed', null, null])).toEqual([true, false, false]);
    expect(together(['reversed', 'reversed', null])).toEqual([false, false, false]);
    expect(together(['reversed', 'kept', null])).toEqual([true, false, false]);
  });
});

describe('the halves of a part', () => {
  const density = Float32Array.from({ length: count }, (_, n) => { const [x, y, z] = placeOf(n); return Math.abs(x) / 9 + Math.abs(y) / 7 + z / 10; });
  const of = (found: readonly FoundSymmetry[], change: { density?: Float32Array; conditions?: FaceCondition[]; grid?: GridSpec } = {}, loadsAre: 'any' | 'kept' = 'any') => {
    const engine = { run: () => Promise.resolve({ result: { kind: 'find-symmetry', found } }) } as unknown as Engine;
    return halvesOf(engine, { surface: { points: new Float64Array(0), triangles: new Uint32Array(0) }, grid: GRID, conditions: [], density, ...change }, loadsAre, new AbortController().signal);
  };
  const whole = [[null, null, null]];
  const both: readonly FoundSymmetry[] = [{ symmetry: 'x', loaded: true }, { symmetry: 'y', loaded: true, reversed: true }, { symmetry: 'z', loaded: true }];

  it('are all that a movement is the sum of, the one that is kept everywhere first', async () => {
    // z has an uneven number of cells
    expect(await of(both)).toEqual([['kept', 'kept', null], ['reversed', 'kept', null], ['kept', 'reversed', null], ['reversed', 'reversed', null]]);
    expect(await of(both, {}, 'kept')).toEqual([['kept', null, null], ['reversed', null, null]]);
  });

  it('are the whole where density, supports or a bolt are not the same on both sides', async () => {
    expect(await of([{ symmetry: 'x', loaded: false }])).toEqual(whole);
    expect(await of(both, { conditions: [{ type: 'bolt' } as FaceCondition] })).toEqual(whole);
    const uneven = density.slice();
    uneven[4 + 5 * 6] = (uneven[4 + 5 * 6] ?? NaN) + 1e-3;
    expect(await of(both, { density: uneven })).toEqual(whole);
  });
});

describe('halves side by side', () => {
  const engines = () => {
    const disposed: string[] = [];
    const engine = (name: string) => ({ name, dispose: () => { disposed.push(name); } }) as unknown as Engine;
    return { main: engine('main'), second: () => engine('second'), disposed };
  };
  const nameOf = (engine: Engine) => (engine as unknown as { name: string }).name;
  const FOUR: HalfPart[] = [['kept', 'kept', null], ['reversed', 'kept', null], ['kept', 'reversed', null], ['reversed', 'reversed', null]];
  const never = new AbortController().signal;

  it('go to two engines, the first to the own one, and share what is still wanted', async () => {
    const { main, second, disposed } = engines();
    const least: number[] = [];
    const fractions: number[] = [];
    const answers = await sideBySide(main, FOUR, 2, never, (x) => fractions.push(x), async ({ engine, half, atLeast, onProgress }) => {
      least.push(atLeast([1 + FOUR.indexOf(half)]));
      await Promise.resolve();
      onProgress(1);
      return `${nameOf(engine)} ${half.join(' ')}`;
    }, second);
    expect(answers.map((answer) => answer.split(' ').slice(1).join(' '))).toEqual(FOUR.map((half) => half.join(' ')));
    expect(answers[0]).toMatch(/^main/);
    expect(answers[1]).toMatch(/^second/);
    expect(least).toEqual([0, 1, 2, 3]);
    expect(fractions).toEqual([0.25, 0.5, 0.75, 1]);
    expect(disposed).toEqual(['second']);
  });

  it('need no second engine for the whole', async () => {
    const { main } = engines();
    expect(await sideBySide(main, [[null, null, null]], 2, never, () => undefined, ({ engine }) => Promise.resolve(nameOf(engine)), () => { throw new Error('not needed'); })).toEqual(['main']);
  });

  it('all end when one fails, with its reason', async () => {
    const { main, second, disposed } = engines();
    let ended = false;
    const all = sideBySide(main, FOUR, 2, never, () => undefined, ({ engine, signal }) => (nameOf(engine) === 'second' ? Promise.reject(new Error('too large')) : new Promise((_, reject) => {
      signal.addEventListener('abort', () => { ended = true; reject(new Error('cancelled')); });
    })), second);
    await expect(all).rejects.toThrow('too large');
    expect(ended).toBe(true);
    expect(disposed).toEqual(['second']);
  });

  it('are all done by the own engine where the second one cannot start', async () => {
    const { main, second } = engines();
    const all = await sideBySide(main, FOUR, 2, never, () => undefined, ({ engine, half }) => (nameOf(engine) === 'second' ? Promise.reject(new EngineError('unavailable', 'no core')) : Promise.resolve(half)), second);
    expect(all).toEqual(FOUR);
    // Also when it fails after all others are done
    const late = await sideBySide(main, FOUR.slice(0, 2), 2, never, () => undefined, async ({ engine, half }) => {
      if (nameOf(engine) !== 'second') return half;
      await new Promise((done) => { setTimeout(done, 5); });
      throw new EngineError('out-of-memory', 'full');
    }, second);
    expect(late).toEqual(FOUR.slice(0, 2));
  });

  it('give their largest, and none behind one that is still open', () => {
    const of = (...values: number[]) => values.map((value) => ({ value }));
    expect(largestOf([{ done: of(5, 2), open: null }, { done: of(4, 3), open: null }], 3)).toEqual({ done: of(5, 4, 3), open: null });
    expect(largestOf([{ done: of(5, 2), open: null }, { done: of(4), open: 3 }], 3)).toEqual({ done: of(5, 4), open: 3 });
    expect(largestOf([{ done: of(5, 2), open: null }, { done: of(4), open: 3 }], 2)).toEqual({ done: of(5, 4), open: null });
  });
});
