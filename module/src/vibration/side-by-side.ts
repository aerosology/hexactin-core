/** The halves of a part searched on two cores at a time, each for the largest values of its own. */
import { startCore } from '../start-core';
import { EngineClient, EngineError, type Engine } from '../../../interface/client';
import type { HalfPart } from '../../../interface/protocol';
import type { Found, Next } from './search';

export interface Side {
  readonly engine: Engine;
  readonly half: HalfPart;
  readonly signal: AbortSignal;
  /** Takes the values that the half has so far, the largest first, and returns the least that is still wanted: so many of all halves are larger. */
  readonly atLeast: (values: readonly number[]) => number;
  readonly onProgress: (fraction: number) => void;
}

/** On half as many threads: two solve side by side faster than one after the other on all of them. None beside one with a single thread. */
const second = (engine: Engine): Engine | null => {
  const status = engine.getStatus();
  const threads = status.state === 'ready' ? status.capabilities.threads : 1;
  return threads > 1 ? new EngineClient(startCore, { threads: Math.ceil(threads / 2) }) : null;
};

/** What may be the fault of the second engine alone. */
const isItsOwn = (e: unknown) => e instanceof EngineError && (e.code === 'unavailable' || e.code === 'out-of-memory' || e.code === 'crashed');

/** The answers in the order of the `halves`, of which `engine` searches the first, and all that the second engine fails to. Ends all of them when one fails otherwise. */
export async function sideBySide<Answer>(
  engine: Engine, halves: readonly HalfPart[], wanted: number, signal: AbortSignal, onProgress: (fraction: number) => void, search: (side: Side) => Promise<Answer>, createSecond = second,
): Promise<Answer[]> {
  const values: (readonly number[])[] = halves.map(() => []);
  const fractions = halves.map(() => 0);
  const answers: Answer[] = [];
  const failed = new AbortController();
  const either = AbortSignal.any([signal, failed.signal]);
  const open = [...halves.keys()];
  const one = async (own: Engine, n: number) => {
    answers[n] = await search({
      engine: own, half: halves[n] ?? [null, null, null], signal: either,
      atLeast: (found) => {
        values[n] = found;
        return values.flat().sort((a, b) => b - a)[wanted - 1] ?? 0;
      },
      onProgress: (fraction) => {
        // One that begins again does not take it back.
        fractions[n] = Math.max(fractions[n] ?? 0, fraction);
        onProgress(fractions.reduce((sum, x) => sum + x, 0) / halves.length);
      },
    });
  };
  const work = async (own: Engine) => {
    for (let n = open.shift(); n !== undefined; n = open.shift()) await one(own, n);
  };
  const other = halves.length > 1 ? createSecond(engine) : null;
  let problem: unknown = null;
  const guarded = async (work: () => Promise<void>) => {
    try {
      await work();
    } catch (e) {
      problem ??= e;
      failed.abort();
    }
  };
  /** Ends with the first one that it cannot do, and leaves it open. */
  const help = async (own: Engine) => {
    for (let n = open.shift(); n !== undefined; n = open.shift()) {
      try {
        await one(own, n);
      } catch (e) {
        if (either.aborted || !isItsOwn(e)) throw e;
        open.push(n);
        own.dispose();
        return;
      }
    }
  };
  try {
    // Both have to end, as the engine is free for others afterwards.
    await Promise.all([guarded(() => work(engine)), ...(other ? [guarded(() => help(other))] : [])]);
    if (!failed.signal.aborted) await guarded(() => work(engine));
  } finally {
    other?.dispose();
  }
  if (failed.signal.aborted) throw problem;
  return answers;
}

/** The largest of all halves. `open` as in `Next`: what is below it is left out, as another one may come before. */
export function largestOf<Value extends Pick<Found, 'value'>>(halves: readonly { readonly done: readonly Value[]; readonly open: number | null }[], wanted: number): { done: Value[]; open: Extract<Next, { done: unknown }>['open'] } {
  const open = Math.max(...halves.map((half) => half.open ?? 0));
  const done = halves.flatMap((half) => half.done).filter(({ value }) => value >= open).sort((a, b) => b.value - a.value).slice(0, wanted);
  return { done, open: open > 0 && done.length < wanted ? open : null };
}
