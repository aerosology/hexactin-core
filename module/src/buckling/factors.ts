/**
 * How many times its load a finished part carries before its slender struts buckle, and how it moves then. The solver is asked what is
 * solid and what forces do to it.
 */
import type { Engine } from '../../../interface/client';
import type { FindBucklingResult, FindBucklingSpec } from '../../../interface/cases';
import type { HalfPart, PlaceDensityResult } from '../../../interface/protocol';
import { ask, cancelled } from '../vibration/ask';
import { buffersOf, displace } from '../vibration/displace';
import { Half, halvesOf } from '../vibration/half';
import { largestOf, sideBySide, type Side } from '../vibration/side-by-side';
import type { ToWorker } from './buckling.worker';
import type { Held } from './loaded';
import type { Answer, Placed, Question } from './on-grid';

const WANTED = 3;
/** Usual, for the progress. */
const ROUNDS = 15;

const startWorker = () => new Worker(new URL('./buckling.worker.ts', import.meta.url), { type: 'module', name: 'buckling' });

/** Needs the engine for itself until it ends. */
export async function findBuckling(engine: Engine, spec: FindBucklingSpec, signal: AbortSignal, onProgress: (fraction: number) => void): Promise<FindBucklingResult> {
  const halves = await halvesOf(engine, spec, 'kept', signal);
  const loaded = await underLoad(engine, spec, halves[0] ?? [null, null, null], signal);
  const found = await sideBySide(engine, halves, WANTED, signal, onProgress, async (side) => {
    // The first one is in the engine already.
    const filled = side.half === halves[0] ? loaded.filled : (await place(side.engine, spec, side.half, loaded.density, side.signal)).filled;
    return weakest(spec, { filled, displacement: loaded.displacement }, halves.length === 1, side);
  });
  const { done, open } = largestOf(found, WANTED);
  return { kind: 'find-buckling', bucklings: done.map(({ value, ...shape }) => ({ factor: 1 / value, ...shape })), atMost: open === null ? null : 1 / open };
}

/** Takes half of the part, with the density of its own nodes. */
async function place(engine: Engine, { level, surface, grid, material, conditions, loads }: FindBucklingSpec, half: HalfPart, density: Float32Array, signal: AbortSignal): Promise<PlaceDensityResult> {
  // The parameters are for designs; a finished part needs none of them.
  await engine.run({ kind: 'analyze-part', surface, grid, material, conditions, ...(loads && { loads }), half, parameters: { penalty: 3, epsilon: 1e-6, filterRadius: 1.5 * grid.size[0] } }, { signal });
  return (await engine.run({ kind: 'place-density', density, level }, { signal })).result;
}

/** The half that is kept, solid where the load acts, and how the load moves it. */
async function underLoad(engine: Engine, spec: FindBucklingSpec, kept: HalfPart, signal: AbortSignal): Promise<Pick<Placed, 'filled' | 'displacement'> & { readonly density: Float32Array }> {
  const { level, load = 0 } = spec;
  let density: Float32Array = new Half(spec.grid, kept).own(spec.density);
  let { filled, loads } = await place(engine, spec, kept, density, signal);
  const worker = startWorker();
  try {
    if (signal.aborted) throw cancelled();
    const held = await ask<Held>(worker, { density, level, loads } satisfies ToWorker, loads.map(({ buffer }) => buffer), signal);
    ({ loads } = held);
    if (held.solid) {
      density = held.solid;
      ({ result: { filled, loads } } = await engine.run({ kind: 'place-density', density, level }, { signal }));
    }
  } finally {
    worker.terminate();
  }
  const { moved: [displacement] } = await displace(engine, loads.slice(load, load + 1), load, 'exactly', signal);
  if (!displacement) throw new Error(`there is no load ${String(load)}`);
  return { filled, displacement, density };
}

/** Of the half that the engine has. `isLast`: nobody needs the displacement afterwards, which takes a while to copy. */
async function weakest({ grid, material, load = 0 }: FindBucklingSpec, placed: Pick<Placed, 'filled' | 'displacement'>, isLast: boolean, { engine, half, signal, atLeast, onProgress }: Side): Promise<Answer> {
  const worker = startWorker();
  const tell = (question: ToWorker, moved: Transferable[]) => ask<Question | Answer>(worker, question, moved, signal);
  try {
    if (signal.aborted) throw cancelled();
    let answer = await tell({ ...placed, grid, half, material, wanted: WANTED }, [placed.filled.buffer, ...(isLast ? [placed.displacement.buffer] : [])]);
    for (let round = 1; 'forces' in answer; round++) {
      const moved = await displace(engine, answer.forces, load, 'roughly', signal);
      answer = await tell({ ...moved, atLeast: atLeast(answer.values) }, buffersOf(moved));
      onProgress(Math.max(round / (round + ROUNDS / 2), 'forces' in answer ? 0 : 1));
    }
    return answer;
  } finally {
    worker.terminate();
  }
}
