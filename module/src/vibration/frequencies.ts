/** The natural frequencies of a finished part and how it moves with each. The solver is asked what forces do to the part, and which volume belongs to each node. */
import { EngineError, type Engine } from '../../../interface/client';
import type { FindFrequenciesSpec, Vibration as Found } from '../../../interface/cases';
import { ask, cancelled } from './ask';
import { areHeld, placeComponents, withOnePull } from './components';
import { buffersOf, displace, type Moved } from './displace';
import { Half, halvesOf } from './half';
import type { Vibration } from './modes';
import type { FromWorker, ToWorker } from './modes.worker';
import { largestOf, sideBySide, type Side } from './side-by-side';

type FromSearch = Exclude<FromWorker, { error: string }>;

export const WANTED = 6;
/** Usual, for the progress. */
const ROUNDS = 10;

/** The lowest ones, in their order. Needs the engine for itself until it ends. */
export async function findFrequencies(engine: Engine, spec: FindFrequenciesSpec, signal: AbortSignal, onProgress: (fraction: number) => void): Promise<Found[]> {
  // A component may lie beside the plane between two halves.
  const halves = spec.masses.length ? [[null, null, null] as const] : await halvesOf(engine, spec, 'any', signal);
  const found = await sideBySide(engine, halves, WANTED, signal, onProgress, (side) => slowest(spec, side));
  return largestOf(found.map((done) => ({ done, open: null })), WANTED).done.map(({ value, shape, moving }) => ({ frequency: 1 / (2 * Math.PI * Math.sqrt(value)), shape, moving }));
}

/** Of one half alone. */
async function slowest({ density, level, load = 0, massDensity, masses: components, surface, grid, material, conditions, loads }: FindFrequenciesSpec, { engine, half, signal, atLeast, onProgress }: Side): Promise<readonly Vibration[]> {
  const options = { signal };
  const part = { surface, grid, material, conditions, ...(loads && { loads }) };
  // The parameters are for designs; a finished part needs none of them.
  const parameters = { penalty: 3, epsilon: 1e-6, filterRadius: 1.5 * grid.size[0] };
  const carried = await placeComponents(engine, { ...part, parameters }, components, options);
  await engine.run({ ...withOnePull(part, components), half, kind: 'analyze-part', parameters }, options);
  const { result: { volumes, filled } } = await engine.run({ kind: 'place-density', density: new Half(grid, half).own(density), level }, options);
  if (!areHeld(carried, volumes)) throw new EngineError('bad-input', 'a mass is not joined to a support');
  const worker = new Worker(new URL('./modes.worker.ts', import.meta.url), { type: 'module', name: 'vibration' });
  /** The first forces push every piece of the part every way, so they tell whether it is held; the others need not. */
  const firstMoved = async ([first, ...others]: readonly Float32Array[]): Promise<Moved> => {
    const all = [await displace(engine, first ? [first] : [], load, 'exactly', signal), await displace(engine, others, load, 'roughly', signal)];
    return { moved: all.flatMap(({ moved }) => moved), left: all.flatMap(({ left }) => left) };
  };
  try {
    if (signal.aborted) throw cancelled();
    let next = await ask<FromSearch>(worker, { volumes, filled, grid, half, density: massDensity, components: carried, wanted: WANTED } satisfies ToWorker, [volumes.buffer, filled.buffer], signal);
    for (let round = 1; 'forces' in next; round++) {
      const answer = round === 1 ? await firstMoved(next.forces) : await displace(engine, next.forces, load, 'roughly', signal);
      next = await ask<FromSearch>(worker, { ...answer, atLeast: atLeast(next.values) } satisfies ToWorker, buffersOf(answer), signal);
      onProgress(Math.max(round / (round + ROUNDS / 2), 'forces' in next ? next.found / WANTED : 1));
    }
    return next.vibrations;
  } finally {
    worker.terminate();
  }
}
