import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import type { DesignState, OptimizeProgress } from '../../interface/protocol';
import { Distribution, type Distributed, type Goal } from '../src/load-cases/distribution';
import { FrequencyOptimizer, type FrequencySpec } from '../src/load-cases/optimizer';
import { DesignFrequencies } from '../src/vibration/of-design';
import { createWorker } from './support/distribution-worker';
import { FakeEngine } from './support/fake-engine';

const CELLS = 40;
const SINGLE: Goal = { volumeFraction: 0.4, moveLimit: 0.05, aim: 'value' };
const cells = <T>(of: (i: number) => T) => Array.from({ length: CELLS }, (_, i) => of(i));
/** Bars side by side: the compliance of each is what it carries over its density. */
const CARRIED = cells((i) => 10 + i);

function evaluated(design: Float64Array, carried = CARRIED, scale = 1) {
  return {
    volume: mean(design),
    volumeDerivative: design.map(() => 1 / design.length),
    value: scale * design.reduce((sum, x, i) => sum + (carried[i] ?? NaN) / x, 0),
    derivative: design.map((x, i) => (-scale * (carried[i] ?? NaN)) / x / x),
  };
}
const mean = (of: ArrayLike<number>) => Array.from(of).reduce((sum, x) => sum + x, 0) / of.length;
const farthest = (a: ArrayLike<number>, b: ArrayLike<number>) => Math.max(...Array.from(a, (x, i) => Math.abs(x - (b[i] ?? NaN))));

describe('the distribution', () => {
  it('says what stays solid, and refuses what are no numbers', () => {
    const zones = Uint8Array.from(cells((i) => (i < 10 ? 1 : 0)));
    const distribution = new Distribution(zones, SINGLE);
    const found = evaluated(distribution.first());
    expect(distribution.next({ ...found, volumeDerivative: found.volumeDerivative.map((x, i) => (zones[i] ? 0 : x)) }).solid).toBeCloseTo(0.25, 12);
    expect(() => distribution.next(evaluated(new Float64Array(CELLS).fill(NaN)))).toThrow('no numbers');
    expect(() => new Distribution(zones, SINGLE, { design: new Float64Array(3) })).toThrow('does not fit');
  });
});

/** What a hanging bar has even without material, as the core leaves an empty cell some stiffness. */
const CORE = 0.05;
const UNEVEN = cells((i) => Math.hypot(1 + i, Math.sqrt(3) * (2 + (i * 7) % 11)) / 2);
/** Hanging bars: each also carries `own` times its density, so beyond some density more material harms. `split`: each cell as so many. */
function hanging(design: Float64Array, own: number, { scale = 1, split = 1 } = {}) {
  const count = design.length;
  const force = (i: number) => (UNEVEN[Math.floor(i / split)] ?? NaN) / 40;
  return {
    volume: mean(design), volumeDerivative: design.map(() => 1 / count),
    value: (scale / split) * design.reduce((sum, x, i) => sum + (force(i) + own * (x + CORE)) ** 2 / (x + CORE), 0),
    derivative: design.map((x, i) => (scale / split) * (own ** 2 - (force(i) / (x + CORE)) ** 2)),
  };
}
function hung(own: number, { scale = 1, split = 1, steps = 300 } = {}) {
  const distribution = new Distribution(new Uint8Array(CELLS * split), SINGLE);
  let last: Distributed = { design: distribution.first(), change: NaN, solid: NaN, asymptotes: new Float64Array() };
  for (let n = 0; n < steps; n++) last = distribution.next(hanging(last.design, own, { scale, split }));
  return last;
}
/** The best density of the bars and `CORE`, times `own`, where the volume suffices. */
const NEEDED = UNEVEN.map((x) => x / 40);

describe('the distribution of a part that weighs', () => {
  it('leaves material out where it would only harm', () => {
    const best = NEEDED.map((x) => Math.max(x / 3 - CORE, 0));
    expect(mean(best)).toBeLessThan(0.3);
    expect(best).toContain(0);
    const { design, change } = hung(3);
    expect(farthest(design, best)).toBeLessThan(1e-5);
    expect(change).toBeLessThan(1e-5);
  });

  it('uses the volume up where that helps', () => {
    // By Lagrange the densities stay in proportion.
    const { design } = hung(0.5);
    expect(farthest(design, NEEDED.map((x) => ((0.4 + CORE) * x) / mean(NEEDED) - CORE))).toBeLessThan(1e-5);
    expect(mean(design)).toBeCloseTo(0.4, 8);
  });

  it('depends neither on units nor on the mesh', () => {
    for (const own of [0.5, 3]) {
      const { design } = hung(own, { steps: 25 });
      for (const scale of [1e-9, 1e9]) {
        expect(farthest(design, hung(own, { steps: 25, scale }).design)).toBeLessThan(1e-7);
      }
      const fine = hung(own, { steps: 25, split: 8 });
      expect(farthest(design, cells((i) => fine.design[8 * i + 3] ?? NaN))).toBeLessThan(1e-7);
    }
  });

  it('finds the same densities with cells of different size', () => {
    const sizes = cells((i) => (1 + (i * 5) % 9) / 200);
    const all = sizes.reduce((sum, v) => sum + v, 0);
    const share = (i: number) => (sizes[i] ?? NaN) / all;
    const sum = (of: ArrayLike<number>) => Array.from(of).reduce((s, x, i) => s + share(i) * x, 0);
    const distribution = new Distribution(new Uint8Array(CELLS), SINGLE);
    let design: Float64Array = distribution.first();
    for (let n = 0; n < 100; n++) {
      const { value, derivative } = hanging(design, 0.5);
      design = distribution.next({ volume: sum(design), volumeDerivative: design.map((_, i) => share(i)), value, derivative: derivative.map((x, i) => CELLS * share(i) * x) }).design;
    }
    const least = (0.4 + CORE) / sum(NEEDED);
    expect(farthest(design, NEEDED.map((x) => least * x - CORE))).toBeLessThan(1e-5);
  });

  it('gives a density room while it goes on, and less when it turns back', () => {
    const distances = (steps: number) => hung(3, { steps }).asymptotes.subarray(2 * CELLS, 3 * CELLS);
    expect(distances(2)[0]).toBe(0.5);
    expect(distances(3)[0]).toBeCloseTo(0.6, 12);
    expect(Math.min(...distances(14))).toBeLessThan(0.7 * Math.max(...distances(14)));
  });

  it('does not take a sharper projection for a curve', () => {
    // Near its end a run hardly moves; then all derivatives change at once.
    const still = (sharper: boolean) => {
      const distribution = new Distribution(new Uint8Array(CELLS), SINGLE);
      let design = distribution.first();
      for (let n = 0; n < 13; n++) ({ design } = distribution.next(hanging(design, 3)));
      const after = distribution.next({ ...hanging(design, 2), sharper }).design;
      return after.filter((x, i) => Math.abs(x - (design[i] ?? NaN)) < 1e-3).length;
    };
    expect(still(false)).toBeGreaterThan(20);
    expect(still(true)).toBeLessThan(5);
  });

  it('keeps the limits and the zones in every step, and shrinks a part that is too full', () => {
    const zones = Uint8Array.from(cells((i) => (i < 4 ? 1 : i < 8 ? 2 : 0)));
    const start = Float64Array.from(cells((i) => (i < 4 ? 1 : i < 8 ? 0 : 0.9)));
    const distribution = new Distribution(zones, SINGLE, { design: start });
    let before: Float64Array = start;
    for (let n = 0; n < 40; n++) {
      const found = hanging(before, 0.5);
      const { design, change } = distribution.next({ ...found, volume: mean(before), volumeDerivative: found.volumeDerivative.map((x, i) => (zones[i] ? 0 : x)) });
      expect(design.slice(0, 8)).toEqual(start.slice(0, 8));
      expect(farthest(design, before)).toBeCloseTo(change, 12);
      expect(change).toBeLessThanOrEqual(0.05 + 1e-12);
      expect(design.every((x) => x >= 0 && x <= 1)).toBe(true);
      expect(mean(design)).toBeLessThan(Math.max(0.4 + 1e-8, mean(before)));
      before = design;
    }
    expect(mean(before)).toBeCloseTo(0.4, 8);
  });

  it('lets a cell without material grow again, and leaves one alone that changes nothing', () => {
    const start = new Float64Array(CELLS).fill(0.4);
    start[3] = 0;
    const found = hanging(start, 0.5);
    const none = (values: Float64Array) => values.map((x, i) => (i === 5 ? 0 : x));
    const { design } = new Distribution(new Uint8Array(CELLS), SINGLE, { design: start })
      .next({ ...found, volumeDerivative: none(found.volumeDerivative), derivative: none(found.derivative) });
    expect(design[3]).toBeCloseTo(0.05, 12);
    expect(design[5]).toBe(0.4);
  });

  it('goes on as if it had not stopped', () => {
    const half = hung(3, { steps: 12 });
    const distribution = new Distribution(new Uint8Array(CELLS), SINGLE, half);
    let last = half;
    for (let n = 12; n < 25; n++) last = distribution.next(hanging(last.design, 3));
    expect(last).toEqual(hung(3, { steps: 25 }));
    expect(() => new Distribution(new Uint8Array(CELLS), SINGLE, { ...half, asymptotes: new Float64Array(3) })).toThrow('does not fit');
  });
});

const LIGHT: Goal = { ...SINGLE, aim: 'volume' };
/** The compliance may be as high as `allowed`. */
function lightened({ allowed = 2500, scale = 1, split = 1, steps = 200, start = undefined as Float64Array | undefined } = {}) {
  const carried = Array.from({ length: CELLS * split }, (_, i) => (CARRIED[Math.floor(i / split)] ?? NaN) / split);
  const distribution = new Distribution(new Uint8Array(CELLS * split), LIGHT, start && { design: start });
  let last: Distributed = { design: distribution.first(), change: NaN, solid: NaN, asymptotes: new Float64Array() };
  for (let n = 0; n < steps; n++) {
    const found = evaluated(last.design, carried, scale);
    last = distribution.next({ ...found, limit: { value: found.value / allowed / scale, derivative: found.derivative.map((x) => x / allowed / scale) } });
  }
  return last;
}

describe('the distribution within a limit', () => {
  it('finds the least volume', () => {
    // By Lagrange the densities are in proportion to the roots of what they carry.
    const roots = CARRIED.map(Math.sqrt);
    const all = roots.reduce((sum, x) => sum + x, 0);
    const { design, change } = lightened();
    expect(farthest(design, roots.map((x) => (x * all) / 2500))).toBeLessThan(1e-4);
    expect(change).toBeLessThan(1e-4);
  });

  it('comes back from a design that is far beyond its limit, and fills the part where it cannot be kept', () => {
    const { design } = lightened();
    expect(farthest(lightened({ start: new Float64Array(CELLS).fill(0.1) }).design, design)).toBeLessThan(1e-4);
    expect(Math.min(...lightened({ allowed: 1000 }).design)).toBeGreaterThan(0.999);
  });

  it('depends neither on units nor on the mesh', () => {
    const { design } = lightened({ steps: 25 });
    for (const scale of [1e-9, 1e9]) expect(farthest(design, lightened({ steps: 25, scale }).design)).toBeLessThan(1e-7);
    const fine = lightened({ steps: 25, split: 8 }).design;
    expect(farthest(design, cells((i) => fine[8 * i + 3] ?? NaN))).toBeLessThan(1e-6);
  });

  it('refuses a design without its limit', () => {
    expect(() => new Distribution(new Uint8Array(CELLS), LIGHT).next(evaluated(new Float64Array(CELLS).fill(1)))).toThrow('does not fit the limit');
  });
});

const SPEC: FrequencySpec = {
  kind: 'optimize-part',
  surface: { points: new Float64Array(9), triangles: Uint32Array.of(0, 1, 2) },
  grid: { cells: [CELLS, 1, 1], size: [1, 1, 1], origin: [0, 0, 0] },
  material: { young: 1, poisson: 0.3 },
  conditions: [
    { type: 'fixed', triangles: Uint32Array.of(0), components: [true, true, true] },
    { type: 'force', triangles: Uint32Array.of(0), force: [0, 0, -1], per: 'total' },
    { type: 'force', triangles: Uint32Array.of(0), force: [0, 2, 0], per: 'total' },
  ],
  cases: [{ weight: 1, forces: [1] }, { weight: 2, forces: [2] }],
  vibration: { masses: [], massDensity: 1 },
  parameters: { volumeFraction: 0.4, penalty: 3, epsilon: 1e-6, filterRadius: 1, moveLimit: 0.02, betaInterval: 10, betaMax: 4, maxIterations: 25, tolerance: 0 },
};

/** The bars of `CARRIED` swing the slower, the more they give. `isSlow`: whether the finished part of the design with this number is far too slow. */
function swingBars(isSlow: (number: number) => boolean = () => false): void {
  const frequency = (level: number) => 1 / (2 * Math.PI * Math.sqrt(level));
  vi.spyOn(DesignFrequencies, 'of').mockImplementation((engine) => {
    if (!(engine instanceof FakeEngine)) throw new Error('only for the fake engine');
    const levelOf = () => {
      const { value, derivative } = evaluated(engine.design, CARRIED, 1 / CELLS);
      return { level: value, derivative };
    };
    return Promise.resolve({
      of: () => Promise.resolve({ ...levelOf(), frequency: frequency(levelOf().level), rounds: 1 }),
      ofFinished: () => Promise.resolve(frequency(levelOf().level * (isSlow(engine.evaluated) ? 100 : 1))),
      dispose: () => undefined,
    } as unknown as DesignFrequencies);
  });
}

describe('the optimizer', () => {
  beforeEach(() => {
    swingBars();
  });
  afterEach(() => {
    vi.restoreAllMocks();
  });

  /** 1 / (2 π f)² may be 60. */
  const LEAST = { ...SPEC.vibration, leastFrequency: 1 / (2 * Math.PI * Math.sqrt(60)) };

  it('makes a part light that swings fast enough', async () => {
    const { result } = await new FrequencyOptimizer(new FakeEngine(), createWorker).run({ ...SPEC, vibration: LEAST, parameters: { ...SPEC.parameters, volumeFraction: 1, maxIterations: 300, betaInterval: 10, betaMax: 8, moveLimit: 0.05 } });
    expect(result.iterations.at(-1)?.volume).toBeCloseTo(mean(CARRIED.map(Math.sqrt)) ** 2 / 60, 3);
    expect(result.frequency).toBeCloseTo(LEAST.leastFrequency, 4);
    expect(result.state.finished).toBeCloseTo(1, 12);
    expect(result.state.asymptotes).toHaveLength(5 * CELLS);
  });

  it('refuses to go on from the design of another problem', async () => {
    const run = (from: DesignState) => new FrequencyOptimizer(new FakeEngine(), createWorker).run({ ...SPEC, from });
    const state = { iterations: 3, beta: 1 };
    await expect(run({ ...state, design: new Float64Array(3) })).rejects.toMatchObject({ code: 'bad-input' });
    await expect(run({ ...state, design: new Float64Array(CELLS).fill(0.5), asymptotes: new Float64Array(CELLS) })).rejects.toMatchObject({ code: 'bad-input' });
  });

  it('goes on until the finished part is fast enough, if it has just become too slow at the last iteration', async () => {
    swingBars((number) => [30, 31].includes(number));
    const { result } = await new FrequencyOptimizer(new FakeEngine(), createWorker).run({ ...SPEC, vibration: LEAST, parameters: { ...SPEC.parameters, volumeFraction: 1, maxIterations: 30, betaInterval: 1, betaMax: 8 } });
    expect(result).toMatchObject({ ended: 'max-iterations', state: { iterations: 32 } });
  });

  let engine: FakeEngine;
  let workers: ReturnType<typeof createWorker>[];
  let optimizer: FrequencyOptimizer;
  const start = (options = {}) => {
    engine = new FakeEngine(options);
    workers = [];
    optimizer = new FrequencyOptimizer(engine, () => {
      const worker = createWorker();
      workers.push(worker);
      return worker;
    });
  };
  beforeEach(() => {
    start();
  });
  afterEach(() => {
    optimizer.forget();
  });

  it('reports every iteration once and ends with each case', async () => {
    start({ msPerIteration: 10 });
    const reports: OptimizeProgress[] = [];
    const sharper: number[] = [];
    let asked = 0;
    optimizer = new FrequencyOptimizer(engine, () => {
      const worker = createWorker();
      const post = worker.postMessage.bind(worker);
      return Object.assign(worker, { postMessage: (...[sent, transfer]: Parameters<typeof post>) => {
        if ('found' in sent) asked++;
        if ('found' in sent && sent.found.sharper) sharper.push(asked);
        post(sent, transfer);
      } });
    });
    const { result } = await optimizer.run(SPEC, { onProgress: (p) => reports.push(p) });
    const all = [...reports.flatMap((p) => p.iterations), ...result.iterations];
    expect(sharper).toEqual([10, 20]);
    expect(all.map((i) => i.number)).toEqual(Array.from({ length: 25 }, (_, i) => i + 1));
    expect(all.map((i) => i.beta)).toEqual(all.map(({ number }) => (number < 10 ? 1 : number < 20 ? 2 : 4)));
    expect(reports.length).toBeGreaterThan(1);
    expect(reports.length).toBeLessThan(10);
    expect(result).toMatchObject({ kind: 'optimize', ended: 'max-iterations', state: { iterations: 25, beta: 4 } });
    expect(result.deformation).toBe(result.deformations[0]);
    const forces = result.deformations.map((d) => (typeof d === 'object' ? d.effects?.flatMap((e) => (e.type === 'moved' ? [e.force] : [])) : null));
    expect(forces).toEqual([[[0, 0, -1], [0, 0, 0]], [[0, 0, 0], [0, 2, 0]]]);
  });

  it('stops, and goes on as if it had not', async () => {
    const whole = (await optimizer.run(SPEC)).result;
    const early = optimizer.run(SPEC);
    optimizer.stop();
    const half = (await early).result;
    expect(half).toMatchObject({ ended: 'stopped', state: { iterations: 1 } });
    const saved = structuredClone(half.state);
    const { result: rest } = await optimizer.run({ kind: 'resume', maxIterations: 25 });
    expect(rest.state).toEqual(whole.state);
    expect(half.state).toEqual(saved); // the page keeps it to go on from
    expect((await optimizer.run({ ...SPEC, from: saved })).result.state).toEqual(whole.state);
    expect((await optimizer.run({ kind: 'resume', maxIterations: 25 })).result).toMatchObject({ ended: 'max-iterations', iterations: [] });
  });

  it('goes on with a part that weighs, from the saved state too', async () => {
    const heavy: FrequencySpec = { ...SPEC, conditions: [...SPEC.conditions, { type: 'body-force', force: [0, 0, -1] }] };
    const whole = (await optimizer.run(heavy)).result;
    expect(whole.state.asymptotes).toHaveLength(4 * CELLS);
    const { result: { state } } = await optimizer.run({ ...heavy, parameters: { ...heavy.parameters, maxIterations: 8 } });
    const saved = structuredClone(state);
    expect((await optimizer.run({ kind: 'resume', maxIterations: 25 })).result.state).toEqual(whole.state);
    expect(state).toEqual(saved);
    expect((await optimizer.run({ ...heavy, from: saved })).result.state).toEqual(whole.state);
  });

  it('ends once no cell changes any more', async () => {
    const { result } = await optimizer.run({ ...SPEC, parameters: { ...SPEC.parameters, maxIterations: 1000, tolerance: 1e-9 } });
    expect(result.ended).toBe('converged');
    expect(result.state.iterations).toBeLessThan(200);
  });

  it('is cancelled and leaves nothing behind', async () => {
    start({ msPerIteration: 10 });
    const abort = new AbortController();
    const run = optimizer.run(SPEC, { signal: abort.signal });
    setTimeout(() => { abort.abort(); }, 45);
    await expect(run).rejects.toMatchObject({ code: 'cancelled' });
    expect(workers.map((w) => w.ended)).toEqual([true]);
    await expect(optimizer.run({ kind: 'resume', maxIterations: 30 })).rejects.toMatchObject({ code: 'bad-input' });
  });
});
