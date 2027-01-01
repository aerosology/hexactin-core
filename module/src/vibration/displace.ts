import { EngineError, type Engine } from '../../../interface/client';

/** About so large a share of a movement is missing when the solver stops: a search improves on it anyway, and takes no more rounds than with 1e-8. */
const TOLERANCE = 0.1;

export interface Moved {
  readonly moved: Float32Array<ArrayBuffer>[];
  /** Each is the movement under the forces that were asked for without these; null where it is exact. */
  readonly left: (Float32Array<ArrayBuffer> | null)[];
}

/** What forces do to the finished part that the engine has. Only `exactly` it is found out whether the supports hold the part. */
export async function displace(engine: Engine, forces: readonly Float32Array[], load: number, how: 'exactly' | 'roughly', signal: AbortSignal): Promise<Moved> {
  const { result } = await engine.run({ kind: 'displace', forces, load, ...(how === 'roughly' && { tolerance: TOLERANCE }) }, { signal });
  const moved = result.displacements.filter((u) => u !== 'not-carried');
  if (moved.length < forces.length) {
    throw new EngineError('bad-input', 'no solution was found: the part can still move on its supports, hangs together too loosely or is too thin for its cells');
  }
  return { moved, left: forces.map((_, i) => result.left?.[i] ?? null) } as Moved;
}

export const buffersOf = ({ moved, left }: Moved): Transferable[] => [...moved, ...left.filter((f) => f !== null)].map(({ buffer }) => buffer);
