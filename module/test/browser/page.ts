import bracketUrl from '../../../fixtures/geometry/bracket.stl?url';
import tubeUrl from '../../../fixtures/geometry/tube.stl?url';
import meshUrl from '../../../core/topo-geom/tests/files/bracket.msh?url';
import { EngineClient, type EngineError, type EngineOptions } from '../../../interface/client';
import { shownFrom, type FromEngine, type HalfPart, type JobSpec } from '../../../interface/protocol';
import type { FindBucklingSpec, FindFrequenciesSpec } from '../../../interface/cases';
import { findBuckling } from '../../src/buckling/factors';
import { findFrequencies } from '../../src/vibration/frequencies';
import { DesignFrequencies, type SwingingPart } from '../../src/vibration/of-design';
import { bracketPart } from '../support/bracket';

/** A binary STL file of a box from the origin on. */
function box(size: readonly [number, number, number]): ArrayBuffer {
  const file = new DataView(new ArrayBuffer(84 + 12 * 50));
  file.setUint32(80, 12, true);
  let at = 84;
  for (let axis = 0; axis < 3; axis++) {
    for (const end of [0, 1]) {
      const corner = (u: number, v: number) => [0, 1, 2].map((d) => (size[d] ?? NaN) * (d === axis ? end : d === (axis + 1) % 3 ? u : v));
      const [a, b, c, d] = [corner(0, 0), corner(1, 0), corner(1, 1), corner(0, 1)] as [number[], number[], number[], number[]];
      for (const triangle of end ? [[a, b, c], [a, c, d]] : [[a, c, b], [a, d, c]]) {
        triangle.flat().forEach((x, i) => { file.setFloat32(at + 12 + 4 * i, x, true); });
        at += 50;
      }
    }
  }
  return file.buffer;
}

/** Lets the engine find no symmetry, so that all is computed on the whole. */
function whole(engine: EngineClient): EngineClient {
  const run = engine.run.bind(engine) as (spec: JobSpec, options?: object) => Promise<unknown>;
  return Object.assign(engine, { run: (spec: JobSpec, options?: object) => (spec.kind === 'find-symmetry' ? Promise.resolve({ result: { found: [] } }) : run(spec, options)) });
}

/** The halves that the engine is given from now on. */
function halvesIn(engine: EngineClient): (HalfPart | undefined)[] {
  const run = engine.run.bind(engine) as (spec: JobSpec, options?: object) => Promise<unknown>;
  const halves: (HalfPart | undefined)[] = [];
  Object.assign(engine, { run: (spec: JobSpec, options?: object) => { if (spec.kind === 'analyze-part') halves.push(spec.half); return run(spec, options); } });
  return halves;
}

/** By its address, as a page of another project loads it. */
const coreWorker = () => new Worker('/worker.js', { type: 'module' });
const standInWorker = (stepMs: number) => new Worker(new URL('./stand-in-worker.ts', import.meta.url), { type: 'module', name: String(stepMs) });

const beam: JobSpec<'optimize'> = {
  kind: 'optimize',
  grid: { cells: [60, 20, 1], size: [1, 1, 1], origin: [0, 0, 0] },
  material: { young: 100, poisson: 0.25 },
  conditions: [
    { type: 'fixed', blocks: [{ min: [0, 0, 0], max: [0, 20, 1] }], components: [true, true, true] },
    { type: 'fixed', blocks: [{ min: [0, 0, 0], max: [60, 20, 1] }], components: [false, false, true] },
    { type: 'load', blocks: [{ min: [60, 8, 0], max: [60, 12, 1] }], traction: [0, -0.2, 0] },
  ],
  parameters: {
    volumeFraction: 0.5, penalty: 3, epsilon: 1e-6, filterRadius: 1.2, moveLimit: 0.02, betaInterval: 10, betaMax: 128, maxIterations: 30, tolerance: 1e-5,
  },
};

/** A part of one triangle for the stand-in. */
const part: JobSpec<'optimize-part'> = {
  kind: 'optimize-part',
  surface: { points: new Float64Array([0, 0, 0, 1, 0, 0, 0, 1, 0]), triangles: new Uint32Array([0, 1, 2]) },
  grid: beam.grid,
  material: beam.material,
  conditions: [{ type: 'force', triangles: new Uint32Array([0]), force: [0, -1, 0], per: 'total' }],
  parameters: beam.parameters,
};

const tools = {
  box,
  whole,
  halvesIn,
  shownFrom,
  /** On any client, unlike the jobs. */
  frequencies: (engine: EngineClient, spec: FindFrequenciesSpec) => findFrequencies(engine, spec, new AbortController().signal, () => undefined),
  buckling: (engine: EngineClient, spec: FindBucklingSpec) => findBuckling(engine, spec, new AbortController().signal, () => undefined),
  designFrequencies: (engine: EngineClient, spec: SwingingPart) => DesignFrequencies.of(engine, spec, new AbortController().signal),
  beam,
  part,
  bracketPart,
  client: ({ stepMs, ...options }: EngineOptions & { stepMs?: number } = {}) => new EngineClient(() => (stepMs === undefined ? coreWorker() : standInWorker(stepMs)), options),
  /** `onMessage` sees every message of the stand-in before the client does. */
  watched: (stepMs: number, onMessage: (message: FromEngine) => void) =>
    new EngineClient(() => {
      const worker = standInWorker(stepMs);
      worker.addEventListener('message', (e: MessageEvent<FromEngine>) => {
        onMessage(e.data);
      });
      return worker;
    }),
  file: (...bytes: number[]): JobSpec<'open-file'> => ({ kind: 'open-file', name: 'a.stl', bytes: new Uint8Array(bytes).buffer, angle: 30 }),
  bracket: async (format: 'stl' | 'msh' = 'stl'): Promise<JobSpec<'open-file'>> => ({
    kind: 'open-file', name: `bracket.${format}`, bytes: await (await fetch(format === 'stl' ? bracketUrl : meshUrl)).arrayBuffer(), angle: 30,
  }),
  tube: async (): Promise<JobSpec<'open-file'>> => ({ kind: 'open-file', name: 'tube.stl', bytes: await (await fetch(tubeUrl)).arrayBuffer(), angle: 30 }),
  /** The code of the error a job ends with, or `done`. */
  ending: (run: Promise<unknown>): Promise<string> => run.then(() => 'done', (e: unknown) => (e as EngineError).code),
  wait: (ms: number) => new Promise<void>((resolve) => setTimeout(resolve, ms)),
};
export type Tools = typeof tools;
Object.assign(window, { topo: tools });
document.title = 'ready';
