import { beforeEach, describe, expect, it, vi } from 'vitest';
import { buffersIn, type FromCore } from '../src/relay';
import type { Iteration, JobKind, JobResult, JobSpec, OptimizeProgress } from '../../interface/protocol';
import { createStandIn, POISON, type StandIn, type StandInOptions } from './support/stand-in-core';
import { startEngine } from './support/start-engine';

const beam = (maxIterations: number): JobSpec<'optimize'> => ({
  kind: 'optimize',
  grid: { cells: [6, 2, 1], size: [1, 1, 1], origin: [0, 0, 0] },
  material: { young: 100, poisson: 0.25 },
  conditions: [
    { type: 'fixed', blocks: [{ min: [0, 0, 0], max: [0, 2, 1] }], components: [true, true, true] },
    { type: 'load', blocks: [{ min: [6, 0, 0], max: [6, 2, 1] }], traction: [0, -0.2, 0] },
    { type: 'void', blocks: [{ min: [2, 0, 0], max: [3, 1, 1] }] },
  ],
  parameters: {
    volumeFraction: 0.5, penalty: 3, epsilon: 1e-6, filterRadius: 1.2, moveLimit: 0.02, betaInterval: 10, betaMax: 128, maxIterations, tolerance: 1e-5,
  },
});
const part = (maxIterations: number): JobSpec<'optimize-part'> => {
  const { grid, material, parameters } = beam(maxIterations);
  const triangles = new Uint32Array([0]);
  return {
    kind: 'optimize-part',
    surface: { points: new Float64Array([0, 0, 0, 1, 0, 0, 0, 1, 0]), triangles: new Uint32Array([0, 1, 2]) },
    grid,
    material,
    conditions: [
      { type: 'fixed', triangles, components: [true, true, true] },
      { type: 'force', triangles, force: [0, -1, 0], per: 'total' },
    ],
    parameters,
  };
};
const NODES = 7 * 3 * 2;
const file = (...bytes: number[]): JobSpec<'open-file'> => ({ kind: 'open-file', name: 'a.stl', bytes: new Uint8Array(bytes).buffer, angle: 30 });

let standIn: StandIn;
let engine: Awaited<ReturnType<typeof startEngine>>;
const start = async (options: StandInOptions) => {
  standIn = createStandIn(options);
  engine = await startEngine(standIn.core);
};
const run = (id: number, spec: JobSpec) => engine.finish(id, { type: 'start', id, spec });
const resultOf = <K extends JobKind>(kind: K, message: FromCore | undefined): JobResult<K> => {
  if (message?.type !== 'done' || message.result.kind !== kind) throw new Error(JSON.stringify(message));
  return message.result;
};
const reports = (): OptimizeProgress[] => engine.messages.flatMap((m) => (m.type === 'progress' ? [m.progress as OptimizeProgress] : []));
/** While a part is placed the reports have no iteration. */
const iterating = () => reports().filter((p) => p.iterations.length > 0);
/** Calls `f` in every pause after a report with an iteration. */
const whileIterating = (f: () => void) => {
  engine.whilePausing(() => {
    if (reports().at(-1)?.iterations.length) f();
  });
};
/** What the relay does: it reads a density as soon as it arrives. */
const readAtOnce = (id: number) => {
  let seen = 0;
  engine.whilePausing(() => {
    const all = reports();
    if (all.slice(seen).some((p) => p.density)) engine.send({ type: 'density-read', id });
    seen = all.length;
  });
};

describe.each([
  ['optimize', true], ['optimize', false], ['optimize-part', true], ['optimize-part', false],
] as const)('%s with shared memory: %s', (kind, shared) => {
  const job = kind === 'optimize' ? beam : part;
  // Placing takes so long that a report comes before the first iteration, as on a busy computer.
  beforeEach(() => start({ shared, stepMs: 20, placeMs: 60 }));

  it('reports every iteration once and ends with the design', async () => {
    readAtOnce(1);
    const result = resultOf('optimize', await run(1, job(12)));
    const rows: Iteration[] = [...reports().flatMap((p) => p.iterations), ...result.iterations];
    expect(rows.map((i) => i.number)).toEqual(Array.from({ length: 12 }, (_, i) => i + 1));
    expect(reports().length).toBeGreaterThan(1);
    expect(result).toMatchObject({ ended: 'max-iterations', state: { iterations: 12, beta: 2 } });
    expect(result.density).toEqual(new Float32Array(NODES).fill(12));
    expect(result.density.buffer).toBeInstanceOf(ArrayBuffer);
    const effects = [
      { type: 'none' },
      { type: 'moved', center: [1, 2, 3], displacement: [4, 5, 6], force: [7, 8, 9] },
      { type: 'holds', center: [1, 2, 3], force: [4, 5, 6], moment: [7, 8, 9] },
    ];
    expect(result.deformation).toEqual({
      stress: new Float32Array(NODES).fill(12), displacement: new Float32Array(3 * NODES).fill(-0.5), ...(kind === 'optimize-part' && { effects }),
    });
    expect(standIn.alive()).toEqual(['OptimizationJob']);
  });

  it('sends the density of the last iteration, in place where the memory is shared', async () => {
    const shown: (number | undefined)[] = [];
    whileIterating(() => {
      const { iterations, density } = iterating().at(-1) ?? { iterations: [], density: null };
      expect(density).toHaveLength(NODES);
      expect(density?.buffer === standIn.core.memory.buffer).toBe(shared);
      expect(density?.buffer.byteLength).toBe(shared ? standIn.core.memory.buffer.byteLength : 4 * NODES);
      shown.push(density?.[0]);
      expect(density?.[0]).toBe(iterations.at(-1)?.number);
      engine.send({ type: 'density-read', id: 1 });
    });
    await run(1, job(12));
    expect(shown.length).toBeGreaterThan(1);
  });

  it('neither writes nor frees a density before it is read, and then shows the newest', async () => {
    let pauses = 0;
    whileIterating(() => {
      pauses++;
      const [first, ...later] = iterating();
      if (pauses < 4) expect(first?.density?.[0]).toBe(first?.iterations.at(-1)?.number);
      if (pauses < 4) expect(later.every((p) => p.density === null && p.iterations.length > 0)).toBe(true);
      if (pauses === 3) engine.send({ type: 'density-read', id: 1 });
      if (pauses === 4) {
        const newest = iterating().at(-1);
        expect(newest?.density?.[0]).toBe(newest?.iterations.at(-1)?.number);
        engine.send({ type: 'cancel', id: 1 });
      }
    });
    expect(await run(1, job(1000))).toMatchObject({ issue: { code: 'cancelled' } });
    expect(pauses).toBe(4);
    const last = iterating().at(-1)?.density;
    expect(standIn.alive()).toEqual(['OptimizationJob']);
    expect(last?.[0]).toBeGreaterThan(0);
    engine.send({ type: 'density-read', id: 1 });
    await expect.poll(standIn.alive).toEqual([]);
    if (shared) expect(last?.[0]).toBe(POISON);
  });

  it('waits with the result until the density is read', async () => {
    const end = run(1, job(4));
    await expect.poll(() => iterating().length).toBeGreaterThan(0);
    await new Promise((resolve) => setTimeout(resolve, 100));
    expect(engine.messages.some((m) => m.type === 'done')).toBe(false);
    expect(iterating()[0]?.density?.[0]).toBe(iterating()[0]?.iterations.at(-1)?.number);
    engine.send({ type: 'density-read', id: 1 });
    expect(resultOf('optimize', await end).density[0]).toBe(4);
  });

  it('that is stopped and resumed equals the uninterrupted run bit for bit', async () => {
    readAtOnce(1);
    const whole = resultOf('optimize', await run(1, job(15)));
    let stopAt = 0;
    whileIterating(() => {
      engine.send({ type: 'density-read', id: 2 });
      engine.send({ type: 'stop', id: 2 });
      stopAt ||= iterating().at(-1)?.iterations.at(-1)?.number ?? 0;
    });
    const half = resultOf('optimize', await run(2, job(15)));
    expect(half).toMatchObject({ ended: 'stopped', iterations: [], state: { iterations: stopAt } });
    expect(stopAt).toBeLessThan(15);
    readAtOnce(3);
    const rest = resultOf('optimize', await run(3, { kind: 'resume', maxIterations: 15 }));
    expect(rest).toEqual({ ...whole, iterations: rest.iterations });
    // Going on from the saved state alone would not pass.
    readAtOnce(4);
    const saved = resultOf('optimize', await run(4, { ...job(15), from: half.state }));
    expect(saved.state.iterations).toBe(15);
    expect(saved.state.design).not.toEqual(whole.state.design);
  });

  it('takes a stop that arrives before it, after one iteration', async () => {
    await start({ shared }); // so fast that nothing is reported before the end
    engine.send({ type: 'stop', id: 7 });
    const result = resultOf('optimize', await run(7, job(15)));
    expect(result).toMatchObject({ ended: 'stopped', state: { iterations: 1 }, iterations: [{ number: 1 }] });
    expect(result.density).toHaveLength(NODES);
    readAtOnce(8);
    expect(resultOf('optimize', await run(8, { kind: 'resume', maxIterations: 9 }))).toMatchObject({ ended: 'max-iterations' });
    expect(resultOf('optimize', await run(9, { kind: 'resume', maxIterations: 9 }))).toMatchObject({ iterations: [], state: { iterations: 9 } });
  });

  it('goes on from a saved state with the places where its bolts hold', async () => {
    const bolted = part(3);
    const triangles = new Uint32Array([0]);
    const bolt = { type: 'bolt', triangles, head: null, ends: [true, true] } as const;
    const spec = { ...bolted, conditions: [...bolted.conditions, bolt, bolt] };
    readAtOnce(1);
    const { state } = resultOf('optimize', await run(1, spec));
    expect([...(state.contact ?? [])]).toEqual([0, 1]);
    readAtOnce(2);
    const longer = { ...spec, parameters: { ...spec.parameters, maxIterations: 5 }, from: state };
    expect(resultOf('optimize', await run(2, longer))).toMatchObject({ state: { iterations: 5, contact: state.contact } });
  });

  it('goes on with a mechanism from what its optimizer remembers', async () => {
    const triangles = new Uint32Array([0]);
    const from = part(3);
    const parameters = { ...from.parameters, maxCompliance: 0.7 };
    const spec = { ...from, parameters, conditions: [...from.conditions, { type: 'output', triangles, direction: [0, 1, 0] } as const] };
    readAtOnce(1);
    const { state, iterations, deformation } = resultOf('optimize', await run(1, spec));
    expect(deformation).toMatchObject({ output: 0.15 });
    const seen = [...reports().flatMap((p) => p.iterations), ...iterations];
    expect(seen.map((i) => i.output)).toEqual([0.1, 0.2, 0.3]);
    expect(state.asymptotes).toEqual(new Float64Array(4 * state.design.length).fill(3));
    expect(standIn.given).toContainEqual(['output', triangles, new Float64Array([0, 1, 0])]);
    readAtOnce(2);
    expect(resultOf('optimize', await run(2, { ...spec, parameters: { ...parameters, maxIterations: 5 }, from: state }))).toMatchObject({ state: { iterations: 5 } });
  });

  it.each([['maxDisplacement', 'displacement', {}], ['maxStress', 'stress', {}], ['maxDisplacement', 'displacement', { cases: [{ weight: 1, forces: [1] }] }]] as const)('goes on with a part of limited %s from what its optimizer remembers', async (limit, value, loads) => {
    const from = { ...part(3), ...loads };
    const parameters = { ...from.parameters, [limit]: 0.5 };
    readAtOnce(1);
    const { state, iterations } = resultOf('optimize', await run(1, { ...from, parameters }));
    const seen = [...reports().flatMap((p) => p.iterations), ...iterations];
    expect(seen.map((i) => i[value])).toEqual([1, 1 / 2, 1 / 3]);
    expect(state).toMatchObject({ finished: 0.8, asymptotes: { length: 4 * state.design.length } });
    readAtOnce(2);
    const longer = { ...from, parameters: { ...parameters, maxIterations: 5 }, from: { ...state, finished: 0.7 } };
    expect(resultOf('optimize', await run(2, longer))).toMatchObject({ state: { iterations: 5, finished: 0.7 } });
  });

  it('ends with the best design, also after a run that goes on, and hands it over', async () => {
    const from = part(4);
    const spec = { ...from, parameters: { ...from.parameters, maxDisplacement: 0.5, keepsBest: true } };
    readAtOnce(1);
    const first = resultOf('optimize', await run(1, spec));
    const best = { number: 2, displacement: 1 / 2, solverIterations: 10 };
    expect(first).toMatchObject({ kept: best, state: { iterations: 4, kept: { iteration: best, density: new Float64Array(NODES).fill(2) } } });
    expect(first.density).toEqual(new Float32Array(NODES).fill(2));
    expect(first.deformation).toMatchObject({ stress: new Float32Array(NODES).fill(2) });
    // While it goes on the page sees the design of each iteration.
    readAtOnce(2);
    const seen = reports().length;
    const second = resultOf('optimize', await run(2, { kind: 'resume', maxIterations: 6 }));
    expect(reports().slice(seen).flatMap((p) => (p.density ? [p.density[0]] : []))).not.toContain(2);
    expect(second).toMatchObject({ kept: best, state: { iterations: 6 } });
    readAtOnce(3);
    const third = resultOf('optimize', await run(3, { ...spec, parameters: { ...spec.parameters, maxIterations: 7 }, from: first.state }));
    expect(standIn.given).toContainEqual(['kept', 2, 1 / 2, new Float64Array(NODES).fill(2), new Uint8Array()]);
    expect(third).toMatchObject({ kept: best, state: { iterations: 7 } });
    readAtOnce(4);
    const last = resultOf('optimize', await run(4, { ...spec, parameters: { ...spec.parameters, maxIterations: 2 } }));
    expect([last.kept, last.state.kept?.iteration.number]).toEqual([undefined, 2]);
    expect(standIn.alive()).toEqual(['OptimizationJob']);
  });

  it('keeps the design when the solid part does not carry the load, when there is no memory for its deformation, or when that is not found', async () => {
    expect(resultOf('optimize', await run(1, job(1)))).toMatchObject({ deformation: 'not-carried', state: { iterations: 1 } });
    await start({ shared, noRoom: true });
    expect(resultOf('optimize', await run(2, job(2)))).toMatchObject({ deformation: 'no-memory', state: { iterations: 2 } });
    expect(standIn.alive()).toEqual(['OptimizationJob']);
    const cells = { points: new Float64Array(12), cellSizes: Uint32Array.of(4), nodes: Uint32Array.of(0, 1, 2, 3), nodeOfPoint: new Uint32Array(), cellOfTriangle: new Uint32Array() };
    const onMesh = resultOf('optimize', await run(3, { ...part(1), mesh: cells }));
    expect([onMesh.meshDensity, onMesh.state.iterations]).toEqual([undefined, 1]);
    await start({ shared, unsolved: true });
    expect(resultOf('optimize', await run(4, job(2)))).toMatchObject({ deformation: 'not-converged', state: { iterations: 2 } });
  });

  it('says that it has converged', async () => {
    await start({ shared }); // so fast that nothing is reported before the end
    const state = { design: new Float64Array(12).fill(0.5), iterations: 998, beta: 4 };
    expect(resultOf('optimize', await run(1, { ...job(2000), from: state }))).toMatchObject({ ended: 'converged', iterations: [{ number: 999 }, { number: 1000 }] });
  });

  it('is forgotten after a cancel, but not after a refused resume', async () => {
    expect(await run(1, { kind: 'resume', maxIterations: 9 })).toMatchObject({ issue: { code: 'bad-input' } });
    await run(2, job(1));
    expect(await run(3, { kind: 'resume', maxIterations: 2.5 })).toMatchObject({ issue: { code: 'bad-input' } });
    engine.send({ type: 'cancel', id: 4 });
    expect(await run(4, { kind: 'resume', maxIterations: 9 })).toMatchObject({ issue: { code: 'cancelled' } });
    expect(await run(5, { kind: 'resume', maxIterations: 9 })).toMatchObject({ issue: { code: 'bad-input' } });
    expect(standIn.alive()).toEqual([]);
  });

  it('says that the memory is not enough for the design', async () => {
    const slice = vi.spyOn(Float32Array.prototype, 'slice').mockImplementation(() => {
      throw new RangeError('Array buffer allocation failed');
    });
    try {
      expect(await run(1, job(1))).toMatchObject({ issue: { code: 'out-of-memory' } });
    } finally {
      slice.mockRestore();
    }
    expect(standIn.alive()).toEqual([]);
  });

  it('refuses a problem without leaving anything behind', async () => {
    await run(1, job(1));
    expect(await run(2, { ...job(1), conditions: [] })).toMatchObject({ issue: { code: 'bad-input', message: 'there is no load: add a force' } });
    const half: JobSpec = { ...job(1), grid: { ...job(1).grid, cells: [2.5, 1, 1] } };
    expect(await run(3, half)).toMatchObject({ issue: { code: 'bad-input', message: expect.stringContaining('2.5') as string } });
    expect(standIn.alive()).toEqual([]);
  });
});

describe('a box of cubes', () => {
  it('is searched for its symmetries and keeps those that are chosen', async () => {
    await start({ shared: false });
    const { grid, conditions } = beam(1);
    expect(resultOf('find-symmetry', await run(1, { kind: 'find-symmetry', grid, conditions })).found).toEqual([{ symmetry: 'x', loaded: false }, { symmetry: 'y', loaded: true }, { symmetry: 'z', loaded: true, reversed: true }]);
    expect(standIn.alive()).toEqual([]);
    resultOf('optimize', await run(2, { ...beam(1), symmetry: ['y', 'turn-x'] }));
    expect(standIn.given).toEqual([['symmetric', Uint8Array.of(1, 9)]]);
    expect(standIn.alive()).toEqual(['OptimizationJob']);
  });
});

it('counts the wait for the graphics card only for the iteration that waited', async () => {
  await start({ shared: true, cardMs: 1 });
  const waits = async (id: number, spec: JobSpec) => resultOf('optimize', await run(id, spec)).iterations.map((i) => i.graphics?.solve);
  // Each ends with solving for the deformation.
  expect(await waits(1, beam(1))).toEqual([1]);
  expect(await waits(2, { kind: 'resume', maxIterations: 2 })).toEqual([1]);
  expect(await waits(3, beam(1))).toEqual([1]);
});

describe('a part for an optimizer outside', () => {
  const placed = (): JobSpec<'analyze-part'> => {
    const { parameters: { penalty, epsilon, filterRadius }, ...rest } = part(1);
    return { ...rest, kind: 'analyze-part', loads: [[1], [1]], parameters: { penalty, epsilon, filterRadius } };
  };
  const design = new Float64Array(12).fill(0.5);

  it('is placed once and evaluated for each design', async () => {
    await start({ shared: true });
    const { zones } = resultOf('analyze-part', await run(1, placed()));
    expect([...zones]).toEqual([1, ...Array<number>(11).fill(0)]);
    expect(standIn.given.slice(-2)).toEqual([['together', Uint32Array.of(1), undefined], ['together', Uint32Array.of(1), undefined]]);
    for (const [id, beta] of [[2, 1], [3, 4]] as const) {
      const found = resultOf('evaluate', await run(id, { kind: 'evaluate', design, beta }));
      expect(found.loads).toEqual([{ compliance: beta, complianceDerivative: design.map(() => -0.5) }, { compliance: 2 * beta, complianceDerivative: design.map(() => -1) }]);
      expect(found.volumeDerivative).toEqual(design.map(() => 0.1));
      expect(found).toMatchObject({ volume: 0.5, solverIterations: 10, threads: 1, density: new Float32Array(NODES).fill(10 * beta) });
      expect(found.density.buffer).toBeInstanceOf(ArrayBuffer);
    }
    const { loads } = resultOf('deform', await run(4, { kind: 'deform' }));
    expect(loads.map((l) => (typeof l === 'string' ? l : l.displacement[0]))).toEqual([-0.5, -1.5]);
    expect(standIn.alive()).toEqual(['OptimizationJob']);
  });

  it('says more of each load when asked for the stress', async () => {
    await start({ shared: true });
    resultOf('analyze-part', await run(1, placed()));
    const of = async (id: number, finished: boolean) => resultOf('evaluate', await run(id, { kind: 'evaluate', design, beta: 2, stress: { finished } })).loads.map((load) => load.stress);
    const means = [{ mean: 6, meanDerivative: design.map(() => 1.5) }, { mean: 8, meanDerivative: design.map(() => 2) }] as const;
    expect(await of(2, false)).toEqual(means);
    expect(await of(3, true)).toEqual([{ ...means[0], finished: 10 }, { ...means[1], finished: 'not-carried' }]);
    // What its description does not allow, but a page without types may send
    for (const [id, stress] of [[4, {}], [5, { finished: null }]] as const) {
      const spec = { kind: 'evaluate', design, beta: 2, stress } as unknown as JobSpec<'evaluate'>;
      expect(resultOf('evaluate', await run(id, spec)).loads.map((load) => load.stress)).toEqual(means);
    }
    expect(standIn.alive()).toEqual(['OptimizationJob']);
  });

  it('counts the wait for the graphics card of the finished part as well', async () => {
    await start({ shared: true, cardMs: 1 });
    resultOf('analyze-part', await run(1, placed()));
    const waits = async (id: number, finished: boolean) => resultOf('evaluate', await run(id, { kind: 'evaluate', design, beta: 2, stress: { finished } })).graphics?.solve;
    expect(await waits(2, true)).toBe(2);
    expect(await waits(3, false)).toBe(1);
  });

  it.each([undefined, 1])('chooses the threads by what every evaluation computes, however long the finished part takes, with a card: %s', { timeout: 30_000 }, async (cardMs) => {
    const threads = async (finishedMs: number) => {
      await start({ shared: true, stepMs: 210, mostThreads: 3, finishedMs, ...(cardMs !== undefined && { cardMs }) });
      resultOf('analyze-part', await run(1, placed()));
      const used = [];
      // With the finished part while 1 takes its turns, without it while 2 does
      for (let n = 1; n < 12; n++) used.push(resultOf('evaluate', await run(n + 1, { kind: 'evaluate', design, beta: 1, stress: { finished: n === 7 || n === 10 } })).threads);
      return used;
    };
    // The first seven are alike, then the next number takes turns with the present one.
    expect(await threads(0)).toEqual([1, 1, 1, 1, 1, 1, 1, 2, 2, 1, 1]);
    expect(await threads(400)).toEqual([1, 1, 1, 1, 1, 1, 1, 2, 2, 1, 1]);
  });

  it('expects more time of the processor for the mean of the stress when a card solves', { timeout: 30_000 }, async () => {
    await start({ shared: true, cardMs: 1, stepMs: 210, meanMs: 70, mostThreads: 3 });
    resultOf('analyze-part', await run(1, placed()));
    const used = [];
    // With the mean while 1 takes its turns, without it while 2 does
    for (let n = 1; n < 12; n++) used.push(resultOf('evaluate', await run(n + 1, { kind: 'evaluate', design, beta: 1, ...((n === 7 || n === 10) && { stress: { finished: false } }) })).threads);
    expect(used).toEqual([1, 1, 1, 1, 1, 1, 1, 2, 2, 1, 1]);
  });

  it('needs to be placed, and a design to show how that moves', async () => {
    await start({ shared: false });
    const badInput = { type: 'failed', issue: { code: 'bad-input' } };
    expect(await run(1, { kind: 'evaluate', design, beta: 1 })).toMatchObject(badInput);
    resultOf('analyze-part', await run(2, placed()));
    expect(await run(3, { kind: 'deform' })).toMatchObject(badInput);
    // An error ends it, as it ends an optimization.
    expect(await run(4, { kind: 'evaluate', design, beta: 1 })).toMatchObject(badInput);
    expect(standIn.alive()).toEqual([]);
  });

  it('places no density on a mesh', async () => {
    await start({ shared: false });
    resultOf('analyze-part', await run(1, { ...placed(), mesh: { nodes: new Float64Array(3 * NODES), cells: new Uint32Array(8), material: null } } as never));
    expect(await run(2, { kind: 'place-density', density: new Float32Array(NODES).fill(1), level: 0.4 })).toMatchObject({ type: 'failed', issue: { code: 'bad-input', message: expect.stringContaining('not on a mesh') as string } });
  });

  it('takes a finished part as well, and any forces', async () => {
    await start({ shared: true });
    resultOf('analyze-part', await run(1, placed()));
    resultOf('evaluate', await run(2, { kind: 'evaluate', design, beta: 1 }));
    const { volumes, filled, loads } = resultOf('place-density', await run(3, { kind: 'place-density', density: new Float32Array(NODES).fill(1), level: 0.4 }));
    expect(volumes).toEqual(new Float32Array(NODES).fill(0.5));
    expect(filled).toEqual(new Float32Array(8 * 6 * 2).fill(0.4));
    expect(loads).toEqual([1, 2].map((f) => new Float32Array(3 * NODES).fill(f)));
    const forces = [Float32Array.of(0, 1, 2), Float32Array.of(1, 0, 0)];
    expect(resultOf('displace', await run(4, { kind: 'displace', forces, load: 1 })).displacements).toEqual([Float32Array.of(0, 3, 6), 'not-carried']);
    expect(resultOf('displace', await run(7, { kind: 'displace', forces: [Float32Array.of(1, 0, -1)], load: 1, inBalance: true })).displacements).toEqual([Float32Array.of(3, 0, -3)]);
    expect(standIn.given.slice(-4)).toEqual([['place', 0.4], ['displace', 1], ['displace', 1], ['displace', 1]]);
    expect(resultOf('displace', await run(8, { kind: 'displace', forces, load: 1, tolerance: 0.5 }))).toEqual({
      kind: 'displace', displacements: [Float32Array.of(0, 1.5, 3), 'not-carried'], left: [Float32Array.of(0, 0.5, 1), null],
    });
    // The design from before is no longer what the engine has.
    expect(await run(5, { kind: 'deform' })).toMatchObject({ type: 'failed', issue: { code: 'bad-input' } });
    expect(await run(6, { kind: 'displace', forces })).toMatchObject({ type: 'failed', issue: { code: 'bad-input' } });
  });

  it('moves the design evaluated last, and says how that changes with it', async () => {
    await start({ shared: true });
    resultOf('analyze-part', await run(1, placed()));
    resultOf('evaluate', await run(2, { kind: 'evaluate', design, beta: 1 }));
    expect(resultOf('displace', await run(3, { kind: 'displace', forces: [Float32Array.of(0, 1, 2)], load: 1 })).displacements).toEqual([Float32Array.of(0, 3, 6)]);
    const displacements = [Float32Array.of(1, 2, 3, 4, 5, 6), Float32Array.of(7, 8, 9, 10, 11, 12)];
    const question = { kind: 'differentiate', displacements, weights: [0.5, -2], byDensity: Float32Array.of(13, 14), load: 1 } as const;
    expect(resultOf('differentiate', await run(4, question)).derivative).toEqual(new Float64Array(design.length).fill(7));
    expect(standIn.given.at(-1)).toEqual(['differentiate', 1, Float64Array.of(0.5, -2), Float32Array.of(1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12), Float32Array.of(13, 14)]);
    expect(await run(5, { ...question, weights: [1] })).toMatchObject({ type: 'failed', issue: { code: 'bad-input' } });
  });

  it('takes half of a finished part, but no design for it', async () => {
    await start({ shared: false });
    resultOf('analyze-part', await run(1, { ...placed(), half: [null, 'reversed', 'kept'] }));
    expect(standIn.given.at(-1)).toEqual(['half', Uint8Array.of(0, 2, 1)]);
    resultOf('place-density', await run(2, { kind: 'place-density', density: new Float32Array(NODES).fill(1), level: 0.4 }));
    resultOf('displace', await run(3, { kind: 'displace', forces: [Float32Array.of(0, 1, 2)] }));
    expect(await run(4, { kind: 'evaluate', design, beta: 1 })).toMatchObject({ type: 'failed', issue: { code: 'bad-input' } });
    resultOf('analyze-part', await run(5, { ...placed(), half: [null, null, null] }));
    resultOf('evaluate', await run(6, { kind: 'evaluate', design, beta: 1 }));
  });

  it('mirrors each load by itself only if asked to', async () => {
    await start({ shared: false });
    resultOf('analyze-part', await run(1, { ...placed(), symmetry: ['y'] }));
    expect(standIn.given.map(([what]) => what)).not.toContain('each');
    resultOf('analyze-part', await run(2, { ...placed(), symmetry: ['y'], mirrorEach: true }));
    expect(standIn.given.at(-1)).toEqual(['each']);
  });

  it('makes room for an optimization, and the other way round', async () => {
    await start({ shared: false });
    resultOf('analyze-part', await run(1, placed()));
    resultOf('optimize', await run(2, part(1)));
    expect(standIn.alive()).toEqual(['OptimizationJob']);
    expect(await run(3, { kind: 'evaluate', design, beta: 1 })).toMatchObject({ type: 'failed' });
    resultOf('analyze-part', await run(4, placed()));
    expect(await run(5, { kind: 'resume', maxIterations: 2 })).toMatchObject({ type: 'failed' });
    expect(standIn.alive()).toEqual(['OptimizationJob']);
  });

  it('is cancelled while it is evaluated', async () => {
    await start({ shared: true, stepMs: 20 });
    resultOf('analyze-part', await run(1, placed()));
    Atomics.store(new Int32Array(standIn.core.memory.buffer, 0, 1), 0, 2);
    expect(await run(2, { kind: 'evaluate', design, beta: 1 })).toMatchObject({ type: 'failed', issue: { code: 'cancelled' } });
    expect(standIn.alive()).toEqual([]);
  });
});

describe('a part in a grid', () => {
  it('goes on with what the stress of the finished part is under each load case', async () => {
    await start({ shared: false });
    const from = part(3);
    const spec = { ...from, cases: [{ weight: 1, forces: [1] }, { weight: 1, forces: [1] }], parameters: { ...from.parameters, maxStress: 0.5 } };
    const { state } = resultOf('optimize', await run(1, spec));
    expect(state.finished).toEqual([0.8, 0.8]);
    const longer = { ...spec, parameters: { ...spec.parameters, maxIterations: 5 }, from: { ...state, finished: [0.7, 2] } };
    expect(resultOf('optimize', await run(2, longer))).toMatchObject({ state: { iterations: 5, finished: [0.7, 2] } });
    // Without a limit there is nothing to go on with.
    const mean = { ...from, cases: spec.cases };
    const { state: ofMean } = resultOf('optimize', await run(3, mean));
    expect(ofMean.finished).toBe(1);
    expect(resultOf('optimize', await run(4, { ...mean, parameters: { ...mean.parameters, maxIterations: 5 }, from: ofMean }))).toMatchObject({ state: { iterations: 5, finished: 1 } });
    // Nor for a limit after that.
    const { state: ofOne } = resultOf('optimize', await run(5, from));
    expect(ofOne.finished).toBe(1);
    const limited = { ...from, parameters: { ...from.parameters, maxIterations: 5, maxStress: 0.5 }, from: ofOne };
    expect(resultOf('optimize', await run(6, limited))).toMatchObject({ state: { iterations: 5, finished: 0.8 } });
  });

  it('takes load cases with their weights and refuses them without', async () => {
    await start({ shared: false });
    const cases = [{ weight: 2, forces: [1] }, { weight: 1, forces: [1] }];
    const { deformations } = resultOf('optimize', await run(1, { ...part(1), cases }));
    expect(deformations).toHaveLength(2);
    expect(standIn.given.slice(-2)).toEqual([['together', Uint32Array.of(1), 2], ['together', Uint32Array.of(1), 1]]);
    await run(2, { ...part(1), cases, worst: true });
    expect(standIn.given.at(-1)).toEqual(['worst']);
    for (const wrong of [[], [{ forces: [1] }], [{ weight: 0, forces: [1] }]] as unknown as (typeof cases)[]) {
      expect(await run(3, { ...part(1), cases: wrong })).toMatchObject({ type: 'failed', issue: { code: 'bad-input' } });
    }
  });

  it('is refused with a condition of a later version', async () => {
    await start({ shared: false });
    const later = [{ type: 'heat', triangles: new Uint32Array([1]) }, { type: 'solid', body: { kind: 'ball', radius: 1 } }] as unknown as JobSpec<'optimize-part'>['conditions'];
    for (const [i, name] of ['heat', 'ball'].entries()) {
      expect(await run(i + 1, { ...part(1), conditions: later.slice(i, i + 1) })).toMatchObject({ issue: { code: 'bad-input', message: expect.stringContaining(`"${name}"`) as string } });
    }
    const conditions = [{ type: 'heat', blocks: [] }] as unknown as JobSpec<'optimize'>['conditions'];
    expect(await run(3, { ...beam(1), conditions })).toMatchObject({ issue: { code: 'bad-input', message: expect.stringContaining('"heat"') as string } });
    const beside = { type: 'force', triangles: new Uint32Array([1]), force: [1, 2, 3], per: 'area', at: [0, 0, 9] } as const;
    expect(await run(4, { ...part(1), conditions: [beside] })).toMatchObject({ issue: { code: 'bad-input', message: expect.stringContaining('is a total') as string } });
    expect(standIn.alive()).toEqual([]);
  });

  it('gets every condition as it was meant', async () => {
    await start({ shared: false });
    const [one, two] = [new Uint32Array([1]), new Uint32Array([2, 3])];
    const conditions: JobSpec<'optimize-part'>['conditions'] = [
      { type: 'fixed', triangles: one, components: [true, false, true] },
      { type: 'force', triangles: two, force: [1, 2, 3], per: 'total' },
      { type: 'force', triangles: one, force: [4, 5, 6], per: 'area' },
      { type: 'force', triangles: two, force: [3, 2, 1], per: 'area', aim: 'any' },
      { type: 'force', triangles: one, force: [6, 0, 4], per: 'total', aim: { normal: 1, angle: 20 } },
      { type: 'spring', triangles: two, stiffness: [7, 8, 9], per: 'total' },
      { type: 'spring', triangles: one, stiffness: [0, 0, 1], per: 'area' },
      { type: 'bolt', triangles: two, head: 20, ends: [true, false] },
      { type: 'bolt', triangles: one, head: null, ends: [false, true] },
      { type: 'solid', triangles: two, depth: 0.5, straight: true },
      { type: 'void', triangles: one, depth: 0.25 },
      { type: 'solid', body: { kind: 'box', min: [1, 2, 3], max: [4, 5, 6] } },
      { type: 'void', body: { kind: 'cylinder', from: [1, 2, 3], to: [1, 2, 7], radius: 5 } },
      { type: 'void', body: { kind: 'cone', from: [1, 2, 3], to: [1, 2, 7], radii: [5, 0] } },
      { type: 'void', body: { kind: 'surface', points: new Float64Array([1, 2, 3]), triangles: one } },
      { type: 'force', triangles: two, force: [1, 2, 3], per: 'total', at: [7, 8, 9] },
      { type: 'body-force', force: [1, 2, 4] },
      { type: 'fixed', triangles: two, components: [true, true, true], within: { center: [1, 2, 3], radius: 4 } },
      { type: 'bolt', triangles: two, head: null, ends: [true, false], within: { from: [1, 2, 3], to: [1, 2, 5] } },
    ];
    const from = part(1);
    const spec = { ...from, conditions, symmetry: ['z', 'turn-z'] as const, parameters: { ...from.parameters, conservatism: 0.5 } };
    resultOf('optimize', await run(1, spec));
    const { points, triangles } = spec.surface;
    expect(standIn.given).toEqual([
      ['part', points, triangles, new Uint32Array([6, 2, 1]), new Float64Array([1, 1, 1]), new Float64Array(3), 100, 0.25],
      ['fix', one, true, false, true],
      ['force', two, new Float64Array([1, 2, 3]), false],
      ['force', one, new Float64Array([4, 5, 6]), true],
      ['turning', two, new Float64Array([3, 2, 1]), true, undefined, 0],
      ['turning', one, new Float64Array([6, 0, 4]), false, 1, 20],
      ['spring', two, new Float64Array([7, 8, 9]), false],
      ['spring', one, new Float64Array([0, 0, 1]), true],
      ['bolt', two, 20, true, false],
      ['bolt', one, undefined, false, true],
      ['solid', two, 0.5, true],
      ['void', one, 0.25, false],
      ['box', true, new Float64Array([1, 2, 3]), new Float64Array([4, 5, 6])],
      ['cylinder', false, new Float64Array([1, 2, 3]), new Float64Array([1, 2, 7]), 5],
      ['cone', false, new Float64Array([1, 2, 3]), new Float64Array([1, 2, 7]), 5, 0],
      ['inside', false, new Float64Array([1, 2, 3]), one],
      ['force-at', two, new Float64Array([1, 2, 3]), new Float64Array([7, 8, 9])],
      ['body-force', new Float64Array([1, 2, 4])],
      ['fix', two, true, true, true],
      ['within', new Float64Array([1, 2, 3]), 4],
      ['bolt', two, undefined, true, false],
      ['between', new Float64Array([1, 2, 3]), new Float64Array([1, 2, 5])],
      ['symmetric', Uint8Array.of(2, 11)],
    ]);
  });

  it('is searched for its symmetries with its conditions', async () => {
    await start({ shared: false });
    const { surface, conditions } = part(1);
    const spec = { kind: 'find-symmetry', surface, conditions } as const;
    expect(resultOf('find-symmetry', await run(1, spec)).found).toEqual([{ symmetry: 'x', loaded: true }, { symmetry: 'y', loaded: false }, { symmetry: 'z', loaded: false, each: true }]);
    expect(standIn.given[1]?.[0]).toBe(conditions[0]?.type === 'fixed' ? 'fix' : conditions[0]?.type);
    const mesh = { points: new Float64Array(), cellSizes: new Uint32Array(), nodes: new Uint32Array(), nodeOfPoint: new Uint32Array(), cellOfTriangle: new Uint32Array() };
    expect(resultOf('find-symmetry', await run(2, { ...spec, mesh })).found).toEqual([{ symmetry: 'x', loaded: true, mesh: 'divided' }, { symmetry: 'y', loaded: false, mesh: 'crossed' }, { symmetry: 'z', loaded: false, each: true, mesh: 'other' }]);
    engine.send({ type: 'cancel', id: 3 });
    expect(await run(3, spec)).toMatchObject({ issue: { code: 'cancelled' } });
    expect(standIn.alive()).toEqual([]);
  });

  it('is computed on its own mesh when that comes along', async () => {
    await start({ shared: false });
    const { mesh, surface } = resultOf('open-file', await run(1, file(9, 2)));
    expect(mesh).toMatchObject({ nodes: 4, volume: 6, memory: 5000, grid: { size: [0.5, 0.5, 0.5] } });
    if (!mesh) throw new Error('there is a mesh');
    expect(resultOf('optimize', await run(2, { ...part(1), surface, grid: mesh.grid, mesh: mesh.cells })).meshDensity).toEqual(Float32Array.of(1, 1, 1, 1));
    // Five different arrays, so that none can take the place of another.
    expect(standIn.given[1]).toEqual([
      'mesh', new Float64Array(12), new Uint32Array([4]), new Uint32Array([0, 1, 2, 3]), new Uint32Array([2, 1, 0]), new Uint32Array(2),
    ]);
    expect(standIn.alive()).toEqual(['OpenPart', 'OptimizationJob']);
  });

  it.each([true, false])('is cancelled while it is placed, and shows no density before it has one (shared memory: %s)', async (shared) => {
    await start({ shared, stepMs: 60 });
    engine.whilePausing(() => { engine.send({ type: 'cancel', id: 1 }); });
    expect(await run(1, part(5))).toMatchObject({ issue: { code: 'cancelled' } });
    expect(reports()).toEqual([{ iterations: [], density: null }]);
    expect(standIn.alive()).toEqual([]);
    expect(await run(2, { kind: 'resume', maxIterations: 9 })).toMatchObject({ issue: { code: 'bad-input' } });
  });
});

describe('a file', () => {
  beforeEach(() => start({ shared: false }));

  it('becomes a part whose faces can be grouped again', async () => {
    const { surface, faces, report, mesh, format } = resultOf('open-file', await run(1, file(1, 2, 3)));
    expect({ format, mesh, triangles: surface.triangles.length, areas: [...faces.areas] }).toEqual({ format: 'stl', mesh: null, triangles: 9, areas: [3, 30] });
    expect(report).toMatchObject({ min: [0, 1, 2], max: [3, 4, 5], volume: null, openEdges: new Uint32Array([0, 1]) });
    expect(await run(2, { kind: 'group-faces', angle: 60 })).toMatchObject({ result: { kind: 'group-faces', faces: { areas: new Float64Array([3, 60]) } } });
    expect(standIn.alive()).toEqual(['OpenPart']);
  });

  it('is turned as asked, and refused with nothing left behind', async () => {
    await run(1, { ...file(1, 2, 3), turn: [1, 3, -2] });
    expect(standIn.given).toEqual([['turn', 1, 3, -2]]);
    expect(await run(2, { ...file(1, 2, 3), turn: [0, 1, 2] })).toMatchObject({ issue: { code: 'bad-input' } });
    expect(standIn.alive()).toEqual(['OpenPart']);
  });

  it('gets a plan of its grid, and stays open when that is refused', async () => {
    const plan = (cellSize: number) => ({ kind: 'plan-grid', cellSize, symmetry: ['y', 'x=-y'] }) as const;
    expect(await run(1, plan(2))).toMatchObject({ issue: { code: 'bad-input', message: 'no part is open' } });
    await run(2, file(1, 2, 3));
    expect(resultOf('plan-grid', await run(3, plan(2)))).toEqual({
      kind: 'plan-grid', grid: { cells: [10, 20, 5], size: [2, 2, 2], origin: [-1, -2, -3] }, cells: 1000, thin: new Uint32Array([2]),
    });
    expect(standIn.given).toEqual([['plan', 2, Uint8Array.of(1, 4), false]]);
    expect(await run(4, plan(0))).toMatchObject({ issue: { code: 'bad-input', message: 'the cells need a positive size' } });
    engine.send({ type: 'cancel', id: 5 });
    expect(await run(5, plan(2))).toMatchObject({ issue: { code: 'cancelled' } });
    expect(standIn.alive()).toEqual(['OpenPart']);
    resultOf('plan-grid', await run(6, { ...plan(2), continuation: true }));
    expect(standIn.given.at(-1)).toEqual(['plan', 2, Uint8Array.of(1, 4), true]);
    resultOf('plan-grid', await run(7, { ...plan(2), layer: true }));
    expect(standIn.given.at(-1)).toEqual(['plan_layer', 2, Uint8Array.of(1, 4)]);
  });

  it('gets a mesh along its faces, and stays open when there is none', async () => {
    const fit = (cellSize: number) => ({ kind: 'fit-mesh', cellSize, angle: 20 }) as const;
    expect(await run(1, fit(2))).toMatchObject({ issue: { code: 'bad-input', message: 'no part is open' } });
    await run(2, file(1, 2, 3));
    const { surface, mesh, ...rest } = resultOf('fit-mesh', await run(3, fit(2)));
    expect(rest).toEqual({ kind: 'fit-mesh', liesOn: Uint32Array.of(7, 7, 7), worst: 0.75, leftOut: 0.25 });
    expect(surface.triangles.length).toBe(9);
    expect(mesh).toMatchObject({ nodes: 4, volume: 6, memory: 5000, grid: { size: [0.25, 0.25, 0.25] } });
    expect(standIn.given).toEqual([['fit', 2, 20, false]]);
    expect(resultOf('fit-mesh', await run(8, { ...fit(2), layer: true })).mesh.grid.size).toEqual([0.125, 0.125, 0.125]);
    expect(standIn.given.at(-1)).toEqual(['fit', 2, 20, true]);
    expect(await run(4, fit(0))).toMatchObject({ issue: { code: 'bad-input', message: 'the size of the cells must be positive' } });
    engine.send({ type: 'cancel', id: 5 });
    expect(await run(5, fit(2))).toMatchObject({ issue: { code: 'cancelled' } });
    expect(standIn.alive()).toEqual(['OpenPart']);
  });

  it('gets its mesh or its cells of a grid as a file', async () => {
    const [mesh, surface, density] = [{ points: new Float64Array(12), cellSizes: Uint32Array.of(4), nodes: Uint32Array.of(0, 1, 2, 3), nodeOfPoint: new Uint32Array(), cellOfTriangle: new Uint32Array() }, { points: new Float64Array(9), triangles: new Uint32Array(3) }, new Float32Array(4)];
    expect(await run(1, { kind: 'save-mesh', format: 'msh', mesh })).toMatchObject({ result: { kind: 'save-mesh', bytes: Uint8Array.of(1, 2, 3) } });
    expect(standIn.given.slice(-2)).toEqual([['mesh', ...Object.values(mesh)], ['file', false, undefined, undefined, undefined]]);
    const grid = { cells: [4, 3, 2], size: [1, 1, 1], origin: [0, 0, 0] } as const;
    const [stress, displacement] = [new Float32Array(4).fill(2), new Float32Array(12)];
    resultOf('save-mesh', await run(2, { kind: 'save-mesh', format: 'vtu', surface, grid, density, stress, displacement }));
    expect(standIn.given.slice(-2)).toEqual([['part', surface.points, surface.triangles, Uint32Array.of(4, 3, 2), Float64Array.of(1, 1, 1), new Float64Array(3), 1, 0], ['file', true, density, stress, displacement]]);
    engine.send({ type: 'cancel', id: 3 });
    expect(await run(3, { kind: 'save-mesh', format: 'msh', mesh })).toMatchObject({ issue: { code: 'cancelled' } });
    expect(standIn.alive()).toEqual([]);
  });

  it('that cannot be read leaves the part before it open', async () => {
    expect(await run(1, { kind: 'group-faces', angle: 30 })).toMatchObject({ issue: { code: 'bad-input', message: 'no part is open' } });
    await run(2, file(1, 2, 3));
    expect(await run(3, file(1, 0))).toMatchObject({ issue: { code: 'bad-input', message: 'this is no STL file' } });
    expect(await run(4, { ...file(1), angle: 200 })).toMatchObject({ issue: { code: 'bad-input' } });
    engine.send({ type: 'cancel', id: 5 });
    expect(await run(5, file(1))).toMatchObject({ issue: { code: 'cancelled' } });
    expect(await run(6, { kind: 'group-faces', angle: 30 })).toMatchObject({ result: { faces: { areas: new Float64Array([3, 30]) } } });
    expect(standIn.alive()).toEqual(['OpenPart']);
  });
});

it.each([254, 255])('gives up a core that an exception passed through (byte %i)', async (byte) => {
  await start({ shared: false });
  engine.send({ type: 'start', id: 1, spec: file(1, byte) });
  await expect.poll(() => engine.messages.at(-1)).toEqual({ type: 'fatal', message: 'trapped on purpose' });
  expect(engine.messages.some((m) => m.type === 'failed')).toBe(false);
  expect(await run(2, file(1))).toMatchObject({ issue: { code: 'unavailable' } });
});

it('keeps one part and one run, however many there were', async () => {
  await start({ shared: false });
  for (let id = 1; id <= 40; id += 2) {
    await run(id, file(1, 2));
    await run(id + 1, beam(2));
  }
  expect(standIn.alive().sort()).toEqual(['OpenPart', 'OptimizationJob']);
});

it('moves the arrays of a message to the page, but never shared memory', () => {
  const [own, shared] = [new Float32Array(2), new Float32Array(new SharedArrayBuffer(8))];
  expect(buffersIn({ a: [1, { own }], shared, text: 'x', nothing: null })).toEqual([own.buffer]);
});

it('tries other numbers of threads during a run, keeps what it found when the run goes on, and sets them back for other jobs', async () => {
  const threads = () => standIn.given.flatMap(([what, n]) => (what === 'threads' ? [n] : []));
  await start({ shared: true, stepMs: 210, mostThreads: 3 });
  readAtOnce(1);
  const { iterations } = resultOf('optimize', await run(1, beam(11)));
  const rows = [...reports().flatMap((p) => p.iterations), ...iterations];
  // The first is not compared, the second is the first look, and four more stay alike; then the present number and the next one take turns.
  expect(rows.map((i) => i.threads)).toEqual([1, 1, 1, 1, 1, 1, 1, 2, 2, 1, expect.any(Number)]);
  expect(threads().at(-1)).toBe(1);
  const inUse = threads().at(-3); // before the deformation, which is not compared
  const before = threads().length;
  await run(2, { kind: 'resume', maxIterations: 12 });
  expect(threads()[before]).toBe(inUse);
  await run(3, file(1));
  expect(threads().at(-1)).toBe(1);
  // A new one starts anew.
  const next = threads().length;
  await run(4, beam(1));
  expect(threads()[next]).toBe(1);
});

it('looks for the number of threads anew when the large cells are done', async () => {
  await start({ shared: true, stepMs: 210, mostThreads: 2 });
  readAtOnce(1);
  const { iterations } = resultOf('optimize', await run(1, { ...part(15), continuation: { coarseIterations: 8 } }));
  const rows = [...reports().flatMap((p) => p.iterations), ...iterations];
  // 2 is being tried in iteration 8; from 9 on the first seven are alike again.
  expect(rows.map((i) => i.threads)).toEqual([1, 1, 1, 1, 1, 1, 1, 2, 1, 1, 1, 1, 1, 1, 1]);
});

it('hands on how far from the material the small cells are computed', async () => {
  await start({ shared: false });
  await run(1, { ...part(2), continuation: { coarseIterations: 1, nearMaterial: 4 } });
  await run(2, { ...part(2), continuation: { coarseIterations: 1 } });
  expect(standIn.given.filter(([name]) => name === 'coarse')).toEqual([['coarse', 1, 4], ['coarse', 1]]);
});

it('goes on without the cells that an earlier run has left out', async () => {
  await start({ shared: false });
  const spec = { ...part(3), cases: [{ weight: 1, forces: [1] }] };
  const { state } = resultOf('optimize', await run(1, spec));
  const from = { ...state, design: state.design.map((x, i) => (i ? x : 0)) };
  const on = async (id: number, continuation: { coarseIterations: number; nearMaterial?: number }) => resultOf('optimize', await run(id, { ...spec, continuation, from })).state.design[0];
  expect(await on(2, { coarseIterations: 1, nearMaterial: 4 })).toBe(0);
  // Without `nearMaterial` only an earlier version has such cells.
  expect(await on(3, { coarseIterations: 1 })).toBe(1e-3);
});

it('compares no iteration that also changed the cells', async () => {
  await start({ shared: true, stepMs: 210, mostThreads: 2 });
  readAtOnce(1);
  const { iterations } = resultOf('optimize', await run(1, { ...part(14), continuation: { coarseIterations: 2, nearMaterial: 4 } }));
  const rows = [...reports().flatMap((p) => p.iterations), ...iterations];
  // The turn of 11 is taken again in 12.
  expect(rows.map((i) => i.threads)).toEqual([1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 1, 1]);
});

it('looks for the number of threads with the graphics card too', async () => {
  await start({ shared: true, cardMs: 1, stepMs: 210, mostThreads: 2 });
  readAtOnce(1);
  const { iterations } = resultOf('optimize', await run(1, beam(8)));
  const rows = [...reports().flatMap((p) => p.iterations), ...iterations];
  expect(rows.map((i) => i.threads)).toEqual([1, 1, 1, 1, 1, 1, 1, 2]);
  expect(rows.map((i) => i.graphics?.solve)).toEqual(Array(8).fill(1));
});

it.each([[180, false], [180, true], [400, false]])('compares only what the processor computed: the card took %i ms, given up: %s', async (cardMs, cardGivesUp) => {
  await start({ shared: true, cardMs, cardGivesUp, stepMs: 210, mostThreads: 2 });
  readAtOnce(1);
  const { iterations } = resultOf('optimize', await run(1, beam(8)));
  // 30 ms of the processor in each: too little by now to try 2.
  expect([...reports().flatMap((p) => p.iterations), ...iterations].map((i) => i.threads)).toEqual(Array(8).fill(1));
});

it('solves for the deformation with the best number of threads, not with the one being tried', async () => {
  await start({ shared: true, stepMs: 210, mostThreads: 2 });
  readAtOnce(1);
  await run(1, beam(8));
  // 2 is being tried in iteration 8.
  expect(standIn.given.flatMap(([what, n]) => (what === 'threads' ? [n] : [])).slice(-3)).toEqual([2, 1, 1]);
});
