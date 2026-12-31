/// <reference lib="webworker" />
/** Lets the core, which cannot wait for promises, use the graphics card of a worker of its own. */
import type { GraphicsCall, GraphicsStart, GraphicsState } from './graphics-worker';

export interface Graphics {
  readonly name: string;
  /** For `OptimizationJob.accelerate`. */
  readonly set: (numbers: Float64Array) => Float64Array | undefined;
  readonly solve: (numbers: Float64Array) => Float64Array | undefined;
  /** Since the last call: milliseconds spent waiting, and the systems that the card began and left to the processor. */
  readonly takeWaited: () => { set: number; solve: number; givenUp: number };
}

/** A card that is silent for this long is given up. */
const PATIENCE_MS = 30_000;

export async function startGraphics(memory: WebAssembly.Memory, softwareToo: boolean): Promise<Graphics> {
  const answer = new SharedArrayBuffer(24);
  const worker = new Worker(new URL('./graphics-worker.ts', import.meta.url), { type: 'module', name: 'topo-graphics' });
  const state = await new Promise<GraphicsState>((resolve) => {
    worker.onmessage = (e: MessageEvent<GraphicsState>) => { resolve(e.data); };
    worker.onerror = (e) => { resolve({ error: e.message || 'the worker of the graphics card could not be loaded' }); };
    worker.postMessage({ memory, answer } satisfies GraphicsStart);
  });
  if ('error' in state) {
    worker.terminate();
    throw new Error(state.error);
  }
  if (state.software && !softwareToo) {
    worker.terminate();
    throw new Error(`the browser only imitates a graphics card on the processor (${state.name}), which would be slower`);
  }
  const word = new Int32Array(answer, 0, 1);
  const waited = { set: 0, solve: 0, givenUp: 0 };
  /** The card has begun a system and reached no goal yet. */
  let open = false;
  let silent = false;
  const call = (message: GraphicsCall): Float64Array | undefined => {
    if (silent) return undefined;
    const start = performance.now();
    Atomics.store(word, 0, 0);
    worker.postMessage(message);
    silent = Atomics.wait(word, 0, 0, PATIENCE_MS) === 'timed-out';
    waited['set' in message ? 'set' : 'solve'] += performance.now() - start;
    if (silent) worker.terminate();
    return Atomics.load(word, 0) === 1 ? Float64Array.from(new Float64Array(answer, 8, 2)) : undefined;
  };
  return {
    name: state.name,
    set: (set) => call({ set }),
    solve: (solve) => {
      const answer = call({ solve });
      const [, , , , , , goal = 0] = solve;
      // The core begins every system with a question without a goal.
      if (goal === Infinity) {
        if (open) waited.givenUp++;
        open = true;
      } else if (answer && (answer[0] ?? Infinity) <= goal) open = false;
      return answer;
    },
    takeWaited: () => {
      const taken = { ...waited, givenUp: waited.givenUp + Number(open) };
      waited.set = waited.solve = waited.givenUp = 0;
      open = false;
      return taken;
    },
  };
}
