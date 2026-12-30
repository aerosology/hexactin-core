import { describe, expect, it } from 'vitest';
import { ThreadChoice } from '../src/thread-choice';

/** Iterations of a computer that needs `cost(threads)` ms per unit of work. Returns the numbers in use. */
function run(choice: ThreadChoice, iterations: number, cost: (threads: number) => number, workOf: (i: number) => number = () => 100): number[] {
  return Array.from({ length: iterations }, (_, i) => {
    const { inUse } = choice;
    choice.took(workOf(i) * cost(inUse), workOf(i));
    return inUse;
  });
}
const none = () => undefined;
/** Two fast and eight slow cores that share a memory: more than `best` threads wait for it. */
const upTo = (best: number) => (threads: number) => 40 / Math.min(threads, best) + 2 * Math.max(0, threads - best);

describe('the choice of the number of threads', () => {
  it.each([[1, 1], [2, 2], [4, 4], [6, 6], [8, 8], [12, 12]])('finds that %i are fastest', (best, expected) => {
    const choice = new ThreadChoice(8, 12, none);
    run(choice, 60, upTo(best));
    expect(choice.threads).toBe(expected);
  });

  it('takes the smaller number where more threads bring nothing', () => {
    const choice = new ThreadChoice(8, 12, none);
    run(choice, 60, (threads) => 40 / Math.min(threads, 4));
    expect(choice.threads).toBe(4);
  });

  it('is not misled by iterations that become harder and a computer that slows down', () => {
    const choice = new ThreadChoice(8, 12, none);
    let slower = 1;
    run(choice, 60, (threads) => upTo(8)(threads) * (slower *= 1.01), (i) => 100 + 5 * i);
    expect(choice.threads).toBe(8);
  });

  it('follows a computer that wants another number later', () => {
    const choice = new ThreadChoice(8, 12, none);
    run(choice, 60, upTo(8));
    run(choice, 150, upTo(4));
    expect(choice.threads).toBe(4);
  });

  it('spends little time on slower numbers', () => {
    const used = run(new ThreadChoice(8, 12, none), 400, upTo(8));
    expect(used.filter((n) => n !== 8).length).toBeLessThan(0.12 * used.length);
    expect(used.slice(3).every((n) => n >= 6 && n <= 10)).toBe(true);
  });

  it('looks first whether half as many are as fast, and stays there for four turns', () => {
    // A processor whose memory is busy with 8 threads: 21 of 32 were a third slower.
    expect(run(new ThreadChoice(21, 32, none), 9, upTo(8))).toEqual([21, 21, 10, 4, 10, 10, 10, 10, 10]);
    expect(run(new ThreadChoice(8, 12, none), 7, upTo(8))).toEqual([8, 8, 4, 8, 8, 8, 8]);
  });

  it('does not compare the first iteration, which also prepares the solver', () => {
    const choice = new ThreadChoice(8, 12, none);
    choice.took(100_000, 100);
    expect(run(choice, 3, upTo(8))).toEqual([8, 4, 8]);
  });

  it('collects short iterations until they can be compared', () => {
    const used: number[] = [];
    const choice = new ThreadChoice(2, 4, (n) => used.push(n));
    run(choice, 25, upTo(4), () => 0.1);
    expect(used).toEqual([]);
    // The look takes 50 ms, each of the turns after it 200.
    expect(run(new ThreadChoice(1, 4, none), 30, upTo(4), () => 1)).toEqual([...Array<number>(28).fill(1), 2, 2]);
  });

  it('stays within what the computer has', () => {
    for (const most of [1, 2, 3, 5, 64, 100]) {
      const used = run(new ThreadChoice(Math.ceil(most / 2), most, none), 200, (threads) => 100 / threads);
      expect(Math.max(...used)).toBe(most);
      expect(Math.min(...used)).toBeGreaterThan(0);
    }
  });
});
