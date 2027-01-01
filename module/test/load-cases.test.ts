import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import type { DesignState, Iteration, OptimizeProgress } from '../../interface/protocol';
import { Distribution, type Distributed, type Goal } from '../src/load-cases/distribution';
import { CasesOptimizer, type CasesSpec } from '../src/load-cases/optimizer';
import { stressLimits } from '../src/load-cases/stress-limits';
import { createWorker } from './support/distribution-worker';
import { FakeEngine } from './support/fake-engine';

const CELLS = 40;
const GOAL: Goal = { weights: [1, 3], volumeFraction: 0.4, moveLimit: 0.05, weighs: false, aim: 'mean', limits: 0 };
const cells = <T>(of: (i: number) => T) => Array.from({ length: CELLS }, (_, i) => of(i));
/** Bars side by side: the compliance of each is what it carries over its density. */
const CARRIED = [cells((i) => 1 + i), cells((i) => 2 + (i * 7) % 11)];

function evaluated(design: Float64Array, carried = CARRIED, scale = 1) {
  return {
    volume: design.reduce((sum, x) => sum + x, 0) / CELLS,
    volumeDerivative: design.map(() => 1 / CELLS),
    loads: carried.map((carries) => ({
      compliance: scale * design.reduce((sum, x, i) => sum + (carries[i] ?? NaN) / x, 0),
      complianceDerivative: design.map((x, i) => (-scale * (carries[i] ?? NaN)) / x / x),
    })),
  };
}
function distributed(goal: Goal, { carried = CARRIED, scale = 1, zones = new Uint8Array(CELLS), steps = 200 } = {}) {
  const distribution = new Distribution(zones, goal);
  let last = { design: distribution.first(), compliance: NaN, change: NaN };
  for (let n = 0; n < steps; n++) last = distribution.next(evaluated(last.design, carried, scale));
  return last;
}
const farthest = (a: ArrayLike<number>, b: ArrayLike<number>) => Math.max(...Array.from(a, (x, i) => Math.abs(x - (b[i] ?? NaN))));

describe('the distribution', () => {
  it('finds the least weighted mean', () => {
    // By Lagrange each density is in proportion to the root of what the bar carries on average.
    const roots = cells((i) => Math.sqrt(((CARRIED[0]?.[i] ?? NaN) + 3 * (CARRIED[1]?.[i] ?? NaN)) / 4));
    const all = roots.reduce((sum, x) => sum + x, 0);
    const { design, compliance, change } = distributed(GOAL);
    expect(farthest(design, roots.map((x) => (0.4 * CELLS * x) / all))).toBeLessThan(1e-6);
    expect((compliance * 0.4 * CELLS) / (all * all)).toBeCloseTo(1, 8);
    expect(change).toBeLessThan(1e-6);
  });

  it('depends on the ratio of the weights only, and not on units', () => {
    const { design } = distributed(GOAL);
    expect(farthest(design, distributed({ ...GOAL, weights: [7, 21] }).design)).toBeLessThan(1e-9);
    expect(farthest(design, distributed(GOAL, { scale: 1e9 }).design)).toBeLessThan(1e-9);
    // A case twice counts as one with the sum of both weights.
    const twice = distributed({ ...GOAL, weights: [2, 3, 3] }, { carried: [...CARRIED, CARRIED[1] ?? []] });
    expect(farthest(design, twice.design)).toBeLessThan(1e-9);
    expect(farthest(design, distributed({ ...GOAL, weights: [3, 1] }).design)).toBeGreaterThan(0.01);
  });

  it('keeps the limits, the zones and the volume in every step', () => {
    const zones = Uint8Array.from(cells((i) => (i < 4 ? 1 : i < 8 ? 2 : 0)));
    const distribution = new Distribution(zones, GOAL);
    let before = distribution.first();
    expect([...before.subarray(0, 9)]).toEqual([1, 1, 1, 1, 0, 0, 0, 0, 0.4]);
    for (let n = 0; n < 40; n++) {
      const found = evaluated(before.map((x) => Math.max(x, 1e-3)));
      // As the core says it: 0 where the design is not free.
      const { design, change } = distribution.next({ ...found, volume: before.reduce((sum, x) => sum + x, 0) / CELLS, volumeDerivative: found.volumeDerivative.map((x, i) => (zones[i] ? 0 : x)) });
      expect(design.slice(0, 8)).toEqual(before.slice(0, 8));
      expect(farthest(design, before)).toBeCloseTo(change, 12);
      expect(change).toBeLessThanOrEqual(0.05 + 1e-12);
      expect(design.every((x) => x >= 0 && x <= 1)).toBe(true);
      if (n > 5) expect(design.reduce((sum, x) => sum + x, 0) / CELLS).toBeCloseTo(0.4, 8);
      before = design;
    }
  });

  it('lets a cell without material grow again', () => {
    const start = new Float64Array(CELLS).fill(0.4);
    start[3] = 0;
    const distribution = new Distribution(new Uint8Array(CELLS), GOAL, { design: start });
    const found = evaluated(start.map((x) => Math.max(x, 1e-3)));
    expect(distribution.next(found).design[3]).toBeCloseTo(0.05, 12);
  });

  it('says what stays solid, and refuses what are no numbers', () => {
    const zones = Uint8Array.from(cells((i) => (i < 10 ? 1 : 0)));
    const distribution = new Distribution(zones, GOAL);
    const found = evaluated(distribution.first());
    expect(distribution.next({ ...found, volumeDerivative: found.volumeDerivative.map((x, i) => (zones[i] ? 0 : x)) }).solid).toBeCloseTo(0.25, 12);
    expect(() => distribution.next(evaluated(new Float64Array(CELLS).fill(NaN)))).toThrow('no numbers');
    expect(() => new Distribution(zones, GOAL, { design: new Float64Array(3) })).toThrow('does not fit');
  });
});

/** What a hanging bar has even without material, as the core leaves an empty cell some stiffness. */
const CORE = 0.05;
/** Hanging bars: each also carries `own` times its density, so beyond some density more material harms. `split`: each cell as so many. */
function hanging(design: Float64Array, own: number, { scale = 1, split = 1, carried = CARRIED } = {}) {
  const count = design.length;
  const loads = carried.map((carries) => {
    const force = (i: number) => (carries[Math.floor(i / split)] ?? NaN) / 40;
    return {
      compliance: (scale / split) * design.reduce((sum, x, i) => sum + (force(i) + own * (x + CORE)) ** 2 / (x + CORE), 0),
      complianceDerivative: design.map((x, i) => (scale / split) * (own ** 2 - (force(i) / (x + CORE)) ** 2)),
    };
  });
  return { volume: design.reduce((sum, x) => sum + x, 0) / count, volumeDerivative: design.map(() => 1 / count), loads };
}
const HEAVY: Goal = { ...GOAL, weighs: true };
function hung(own: number, { scale = 1, split = 1, carried = CARRIED, goal = HEAVY, steps = 300 } = {}) {
  const distribution = new Distribution(new Uint8Array(CELLS * split), goal);
  let last: Distributed = { design: distribution.first(), compliance: NaN, change: NaN, solid: NaN };
  for (let n = 0; n < steps; n++) last = distribution.next(hanging(last.design, own, { scale, split, carried }));
  return last;
}
/** Root of the weighted mean of the squares of what the bars carry: their best density and `CORE`, times `own`, where the volume suffices. */
const NEEDED = cells((i) => Math.sqrt(((CARRIED[0]?.[i] ?? NaN) ** 2 + 3 * (CARRIED[1]?.[i] ?? NaN) ** 2) / 4) / 40);
const mean = (of: ArrayLike<number>) => Array.from(of).reduce((sum, x) => sum + x, 0) / of.length;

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
      const { design, compliance } = hung(own, { steps: 25 });
      for (const scale of [1e-9, 1e9]) {
        const scaled = hung(own, { steps: 25, scale });
        expect(farthest(design, scaled.design)).toBeLessThan(1e-7);
        expect(scaled.compliance / scale / compliance).toBeCloseTo(1, 7);
      }
      const fine = hung(own, { steps: 25, split: 8 });
      expect(farthest(design, cells((i) => fine.design[8 * i + 3] ?? NaN))).toBeLessThan(1e-7);
      expect(farthest(design, hung(own, { steps: 25, goal: { ...HEAVY, weights: [7, 21] } }).design)).toBeLessThan(1e-7);
    }
  });

  it('finds the same densities with cells of different size', () => {
    const sizes = cells((i) => (1 + (i * 5) % 9) / 200);
    const all = sizes.reduce((sum, v) => sum + v, 0);
    const share = (i: number) => (sizes[i] ?? NaN) / all;
    const sum = (of: ArrayLike<number>) => Array.from(of).reduce((s, x, i) => s + share(i) * x, 0);
    const distribution = new Distribution(new Uint8Array(CELLS), HEAVY);
    let design: Float64Array = distribution.first();
    for (let n = 0; n < 100; n++) {
      const { loads } = hanging(design, 0.5);
      design = distribution.next({ volume: sum(design), volumeDerivative: design.map((_, i) => share(i)), loads: loads.map((load) => ({ ...load, complianceDerivative: load.complianceDerivative.map((x, i) => CELLS * share(i) * x) })) }).design;
    }
    const least = (0.4 + CORE) / sum(NEEDED);
    expect(farthest(design, NEEDED.map((x) => least * x - CORE))).toBeLessThan(1e-5);
  });

  it('gives a density room while it goes on, and less when it turns back', () => {
    const distances = (steps: number) => hung(3, { steps }).asymptotes?.subarray(2 * CELLS, 3 * CELLS) ?? [];
    expect(distances(2)[0]).toBe(0.5);
    expect(distances(3)[0]).toBeCloseTo(0.6, 12);
    expect(Math.min(...distances(14))).toBeLessThan(0.7 * Math.max(...distances(14)));
  });

  it('does not take a sharper projection for a curve', () => {
    // Near its end a run hardly moves; then all derivatives change at once.
    const still = (sharper: boolean) => {
      const distribution = new Distribution(new Uint8Array(CELLS), HEAVY);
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
    const distribution = new Distribution(zones, HEAVY, { design: start });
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
    const { design } = new Distribution(new Uint8Array(CELLS), HEAVY, { design: start })
      .next({ volume: found.volume, volumeDerivative: none(found.volumeDerivative), loads: found.loads.map((load) => ({ ...load, complianceDerivative: none(load.complianceDerivative) })) });
    expect(design[3]).toBeCloseTo(0.05, 12);
    expect(design[5]).toBe(0.4);
  });

  it('goes on as if it had not stopped', () => {
    const half = hung(3, { steps: 12 });
    const distribution = new Distribution(new Uint8Array(CELLS), HEAVY, half);
    let last = half;
    for (let n = 12; n < 25; n++) last = distribution.next(hanging(last.design, 3));
    expect(last).toEqual(hung(3, { steps: 25 }));
    expect(() => new Distribution(new Uint8Array(CELLS), HEAVY, { ...half, asymptotes: new Float64Array(3) })).toThrow('does not fit');
  });
});

const WORST: Goal = { ...GOAL, weights: [1, 1], aim: 'worst' };
/** The best densities of the bars for the higher of two compliances: in proportion to the root of what they carry with the shares that make both equal. */
function evenly([one = [], two = []] = CARRIED) {
  let [low, high] = [0, 1];
  let best: number[] = [];
  for (let n = 0; n < 60; n++) {
    const share = (low + high) / 2;
    const roots = cells((i) => Math.sqrt(share * (one[i] ?? NaN) + (1 - share) * (two[i] ?? NaN)));
    best = roots.map((x) => (0.4 * x) / mean(roots));
    const of = (carries: readonly number[]) => best.reduce((sum, x, i) => sum + (carries[i] ?? NaN) / x, 0);
    if (of(one) > of(two)) low = share;
    else high = share;
  }
  return best;
}
/** Of the same size as the first, but where the bars differ, so that both count. */
const OPPOSED = [cells((i) => 1 + i), cells((i) => CELLS - i)];

describe('the distribution for the worst load case', () => {
  const compliances = (design: Float64Array, carried: readonly number[][]) => evaluated(design, [...carried]).loads.map(({ compliance }) => compliance);

  it('finds the least highest compliance, where the cases that count are equal', () => {
    const uneven = [cells((i) => 1 + i), cells((i) => 1.2 * (CELLS - i))];
    const { design, compliance, change } = distributed(WORST, { carried: uneven });
    expect(farthest(design, evenly(uneven))).toBeLessThan(1e-4);
    const [one = NaN, two = NaN] = compliances(design, uneven);
    expect(one / two).toBeCloseTo(1, 5);
    expect(compliance / one).toBeCloseTo(1, 5);
    expect(change).toBeLessThan(1e-3);
    // The mean is another goal.
    const averaged = compliances(distributed({ ...WORST, aim: 'mean' }, { carried: uneven }).design, uneven);
    expect(Math.max(...averaged) / one).toBeGreaterThan(1.005);
  });

  it('is that of a single case where the others are never the worst', () => {
    const weak = [OPPOSED[0] ?? [], (OPPOSED[1] ?? []).map((x) => x / 5), (OPPOSED[1] ?? []).map((x) => x / 9)];
    const { design } = distributed({ ...WORST, weights: [1, 1, 1] }, { carried: weak });
    expect(farthest(design, distributed({ ...GOAL, weights: [1] }, { carried: weak.slice(0, 1) }).design)).toBeLessThan(1e-4);
  });

  it('counts each compliance times its weight, by the ratio of the weights only, and not by units', () => {
    const carried = [OPPOSED[0] ?? [], OPPOSED[1] ?? [], CARRIED[1] ?? []];
    const goal = { ...WORST, weights: [1, 2, 3] };
    const last = distributed(goal, { carried, steps: 25 });
    const same = distributed({ ...goal, weights: [1, 1, 1] }, { carried: carried.map((each, n) => each.map((x) => ((n + 1) / 3) * x)), steps: 25 });
    expect(farthest(last.design, same.design)).toBeLessThan(1e-7);
    // What is shown is a compliance, not one times a weight.
    const each = compliances(last.design, carried);
    const worst = each.map((c, n) => (n + 1) * c).reduce((best, x, n, all) => (x > (all[best] ?? NaN) ? n : best), 0);
    expect(distributed(goal, { carried, steps: 26 }).compliance).toBeCloseTo(each[worst] ?? NaN, 6);
    expect(farthest(last.design, distributed({ ...goal, weights: [7, 14, 21] }, { carried, steps: 25 }).design)).toBeLessThan(1e-7);
    for (const scale of [1e-9, 1e9]) expect(farthest(last.design, distributed(goal, { carried, scale, steps: 25 }).design)).toBeLessThan(1e-7);
  });

  it('takes equal cases as one', () => {
    const [only = []] = CARRIED;
    const once = distributed({ ...GOAL, weights: [1] }, { carried: [only] });
    expect(farthest(distributed(WORST, { carried: [only, only] }).design, once.design)).toBeLessThan(1e-4);
  });

  it('finds the least highest compliance of a part that weighs, with the volume used up and not', () => {
    const carried = [cells((i) => 1 + i), cells((i) => 1.05 * (CELLS - i))];
    for (const own of [0.5, 3]) {
      const of = (design: ArrayLike<number>) => hanging(Float64Array.from(design), own, { carried }).loads.map(({ compliance }) => compliance);
      // By the share that makes both equal; for a share, each bar as in `NEEDED`.
      let [low, high] = [0, 1];
      let best: number[] = [];
      for (let n = 0; n < 50; n++) {
        const share = (low + high) / 2;
        const needed = cells((i) => Math.sqrt(share * (carried[0]?.[i] ?? NaN) ** 2 + (1 - share) * (carried[1]?.[i] ?? NaN) ** 2) / 40);
        const enough = needed.map((x) => x / own - CORE);
        best = mean(enough) <= 0.4 ? enough : needed.map((x) => ((0.4 + CORE) * x) / mean(needed) - CORE);
        const [one = NaN, two = NaN] = of(best);
        if (one > two) low = share;
        else high = share;
      }
      expect(Math.min(...best)).toBeGreaterThan(0);
      expect(Math.max(...best)).toBeLessThan(1);
      const { design } = hung(own, { carried, goal: { ...WORST, weighs: true } });
      expect(farthest(design, best)).toBeLessThan(1e-4);
      if (own === 3) expect(mean(design)).toBeLessThan(0.39);
      else expect(mean(design)).toBeCloseTo(0.4, 8);
    }
  });

  it('does not depend on the mesh, with weight too', () => {
    for (const own of [0, 0.5, 3]) {
      const goal = { ...WORST, weighs: own > 0 };
      const { design } = hung(own, { steps: 25, goal });
      const fine = hung(own, { steps: 25, split: 8, goal });
      expect(farthest(design, cells((i) => fine.design[8 * i + 3] ?? NaN))).toBeLessThan(1e-6);
    }
  });

  it('keeps the limits and the zones in every step, and shrinks a part that is too full', () => {
    const zones = Uint8Array.from(cells((i) => (i < 4 ? 1 : i < 8 ? 2 : 0)));
    const start = Float64Array.from(cells((i) => (i < 4 ? 1 : i < 8 ? 0 : 0.9)));
    const distribution = new Distribution(zones, WORST, { design: start });
    let before: Float64Array = start;
    for (let n = 0; n < 40; n++) {
      const found = evaluated(before.map((x) => Math.max(x, 1e-3)), OPPOSED);
      const { design, change } = distribution.next({ ...found, volume: mean(before), volumeDerivative: found.volumeDerivative.map((x, i) => (zones[i] ? 0 : x)) });
      expect(design.slice(0, 8)).toEqual(start.slice(0, 8));
      expect(change).toBeLessThanOrEqual(0.05 + 1e-12);
      expect(design.every((x) => x >= 0 && x <= 1)).toBe(true);
      before = design;
    }
    expect(mean(before)).toBeCloseTo(0.4, 8);
  });

  it('goes on as if it had not stopped', () => {
    const half = distributed(WORST, { carried: OPPOSED, steps: 7 });
    const saved = 'asymptotes' in half ? half.asymptotes as Float64Array : undefined;
    expect(saved).toHaveLength(5 * CELLS);
    const next = (distribution: Distribution) => distribution.next(evaluated(half.design, OPPOSED)).design;
    expect(next(new Distribution(new Uint8Array(CELLS), WORST, { design: half.design, ...(saved && { asymptotes: saved }) }))).toEqual(distributed(WORST, { carried: OPPOSED, steps: 8 }).design);
  });
});

const LIGHT: Goal = { ...GOAL, weights: [1, 1], aim: 'volume', limits: 2 };
/** Each compliance may be as high as `allowed`. */
const limited = (found: ReturnType<typeof evaluated>, allowed: readonly number[]) => ({
  ...found, limits: found.loads.map(({ compliance, complianceDerivative }, n) => ({ value: compliance / (allowed[n] ?? NaN), derivative: complianceDerivative.map((x) => x / (allowed[n] ?? NaN)) })),
});
function lightened({ allowed = [6000, 6000], scale = 1, split = 1, steps = 200, goal = LIGHT, start = undefined as Float64Array | undefined } = {}) {
  const carried = OPPOSED.map((carries) => Array.from({ length: CELLS * split }, (_, i) => (carries[Math.floor(i / split)] ?? NaN) / split));
  const distribution = new Distribution(new Uint8Array(CELLS * split), goal, start && { design: start });
  let last: Distributed = { design: distribution.first(), compliance: NaN, change: NaN, solid: NaN };
  for (let n = 0; n < steps; n++) {
    const found = evaluated(last.design, carried, scale);
    const count = last.design.length;
    last = distribution.next(limited({ ...found, volume: mean(last.design), volumeDerivative: new Float64Array(count).fill(1 / count) }, allowed.map((x) => scale * x)));
  }
  return last;
}

describe('the distribution for the product of the compliances', () => {
  it('weighs each by its share, whatever the size of its forces', () => {
    const goal: Goal = { ...GOAL, aim: 'product', weights: [1, 1], limits: 0 };
    const { design, compliance } = distributed(goal, { carried: OPPOSED });
    // By Lagrange: as with the mean, where each case counts in inverse proportion to its compliance, here by symmetry both the same.
    const roots = cells(() => Math.sqrt((CELLS + 1) / 2));
    expect(farthest(design, roots.map((x) => (0.4 * x) / mean(roots)))).toBeLessThan(1e-4);
    const [one = [], two = []] = OPPOSED;
    const scaled = distributed(goal, { carried: [one, two.map((x) => 100 * x)] });
    expect(farthest(design, scaled.design)).toBeLessThan(1e-7);
    expect(scaled.compliance / compliance).toBeCloseTo(100, 4);
    expect(farthest(design, distributed({ ...goal, weights: [1, 3] }, { carried: OPPOSED }).design)).toBeGreaterThan(0.01);
  });
});

describe('the distribution within limits', () => {
  it('finds the least volume', () => {
    // The densities are in proportion to those that are best for the higher of both, as both limits count.
    const best = evenly(OPPOSED);
    const [one = NaN] = evaluated(Float64Array.from(best), OPPOSED).loads.map(({ compliance }) => compliance);
    const { design, compliance, change } = lightened();
    expect(farthest(design, best.map((x) => (x * one) / 6000))).toBeLessThan(1e-4);
    expect(compliance / 6000).toBeCloseTo(1, 4);
    expect(change).toBeLessThan(1e-4);
  });

  it('leaves a limit alone that is kept anyway', () => {
    const { design } = lightened({ allowed: [2500, 60000] });
    const roots = (OPPOSED[0] ?? []).map(Math.sqrt);
    const all = roots.reduce((sum, x) => sum + x, 0);
    expect(farthest(design, roots.map((x) => (x * all) / 2500))).toBeLessThan(1e-4);
  });

  it('comes back from a design that is far beyond its limits, and fills the part where they cannot be kept', () => {
    const { design } = lightened();
    expect(farthest(lightened({ start: new Float64Array(CELLS).fill(0.02) }).design, design)).toBeLessThan(1e-4);
    expect(Math.min(...lightened({ allowed: [500, 500] }).design)).toBeGreaterThan(0.999);
  });

  it('keeps a limit beside that of the volume', () => {
    // The first case as stiff as possible, while the second needs more than that would leave it.
    const goal: Goal = { ...LIGHT, aim: 'mean', weights: [1, 0], limits: 2 };
    const [free = NaN, held = NaN] = evaluated(lightened({ goal, allowed: [1e9, 1e9] }).design, OPPOSED).loads.map(({ compliance }) => compliance);
    const allowed = 0.9 * held;
    const last = lightened({ goal, allowed: [1e9, allowed] }).design;
    const [worse = NaN, kept = NaN] = evaluated(last, OPPOSED).loads.map(({ compliance }) => compliance);
    expect(kept / allowed).toBeCloseTo(1, 3);
    expect(worse).toBeGreaterThan(free);
    expect(mean(last)).toBeCloseTo(0.4, 6);
  });

  it('depends neither on units nor on the mesh', () => {
    const { design } = lightened({ steps: 25 });
    for (const scale of [1e-9, 1e9]) expect(farthest(design, lightened({ steps: 25, scale }).design)).toBeLessThan(1e-7);
    const fine = lightened({ steps: 25, split: 8 }).design;
    expect(farthest(design, cells((i) => fine[8 * i + 3] ?? NaN))).toBeLessThan(1e-6);
  });

  it('refuses a design without its limits', () => {
    expect(() => new Distribution(new Uint8Array(CELLS), LIGHT).next(evaluated(new Float64Array(CELLS).fill(1)))).toThrow('a limit is missing');
  });
});

const SPEC: CasesSpec = {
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
  worst: false,
  parameters: { volumeFraction: 0.4, penalty: 3, epsilon: 1e-6, filterRadius: 1, moveLimit: 0.02, betaInterval: 10, betaMax: 4, maxIterations: 25, tolerance: 0 },
};

describe('the limits of the stress', () => {
  const stressed = (finished: number | 'not-carried' | undefined, mean = 10) => ({
    compliance: 5, complianceDerivative: Float64Array.of(-1, -4), stress: { mean, meanDerivative: Float64Array.of(-20, 10), ...(finished !== undefined && { finished }) },
  });

  it('are shares of the allowed stress that change as the mean does', () => {
    const { limits, stress, volumeFraction } = stressLimits({ loads: [stressed(50), stressed(49)], volume: 0.4 }, 50);
    expect(stress).toBe(50);
    expect(volumeFraction).toBeCloseTo(0.4, 12);
    const [higher, lower] = limits;
    if (!higher || !lower) throw new Error('two loads have two limits');
    // A little lower than allowed, as the volume always shrinks a little.
    expect(higher.value).toBeCloseTo(1.02, 3);
    expect(lower.value).toBeCloseTo(1, 3);
    expect([...higher.derivative]).toEqual([expect.closeTo(-2 * higher.value, 12), expect.closeTo(higher.value, 12)]);
    // Before the finished part is looked at, about twice the mean.
    expect(stressLimits({ loads: [stressed(undefined, 25)], volume: 0.4 }, 50)).toMatchObject({ stress: 50, limits: [{ value: higher.value }] });
  });

  it('shrink and grow the part in small steps', () => {
    const volumeAt = (...finished: number[]) => stressLimits({ loads: finished.map((s) => stressed(s)), volume: 0.4 }, 50).volumeFraction / 0.4;
    expect([volumeAt(1, 2), volumeAt(1, 49), volumeAt(51, 1), volumeAt(1, 5000)]).toEqual([0.95, Math.sqrt(0.98), Math.sqrt(1.02), 1.05].map((x) => expect.closeTo(x, 12) as number));
    expect(stressLimits({ loads: [stressed(500)], volume: 0.99 }, 50).volumeFraction).toBe(1);
  });

  it('ask for stiffness where a part does not carry its load, and for more material', () => {
    const { limits, volumeFraction, ...rest } = stressLimits({ loads: [stressed(1), stressed('not-carried')], volume: 0.4 }, 50);
    expect(rest).toEqual({ peaks: [expect.closeTo(0.1, 12), null] });
    expect(volumeFraction).toBeCloseTo(0.42, 12);
    // A greater β has made struts vanish: at least as much as before is asked for.
    expect(stressLimits({ loads: [stressed('not-carried')], volume: 0.4 }, 50, { volume: 0.6, peaks: [5] }).volumeFraction).toBeCloseTo(0.63, 12);
    expect(stressLimits({ loads: [stressed(50 * 0.99 ** 2)], volume: 0.4 }, 50, { volume: 0.6, peaks: [null] }).volumeFraction).toBeCloseTo(0.396, 12);
    // Where the finished part is not looked at, it is as it was found last.
    expect(stressLimits({ loads: [stressed(undefined, 12), stressed(undefined)], volume: 0.4 }, 50, { volume: 0.4, peaks: [3, 4] }).stress).toBe(40);
    expect(stressLimits({ loads: [stressed(undefined), stressed(undefined)], volume: 0.4 }, 50, { volume: 0.4, peaks: [3, null] })).not.toHaveProperty('stress');
    expect(limits[1]?.value).toBeCloseTo(1.1, 12);
    expect([...(limits[1]?.derivative ?? [])]).toEqual([expect.closeTo(-0.22, 12), expect.closeTo(-0.88, 12)]);
  });
});

describe('a part that comes apart', () => {
  it('has its next design from approximations of its own, as with another β', () => {
    const goal: Goal = { weights: [1], volumeFraction: 0.5, moveLimit: 0.5, weighs: false, aim: 'product', limits: 1 };
    const after = (sharper: boolean, ...finished: (number | 'not-carried')[]) => {
      const distribution = new Distribution(new Uint8Array(3), goal);
      const designs = finished.map((one, n) => distribution.next({
        loads: [{ compliance: 5, complianceDerivative: Float64Array.of(-1, -1.2, -1 - n / 10), stress: { mean: 10, meanDerivative: Float64Array.of(-20, 10, -5 * n), finished: one } }],
        volume: 0.5, volumeDerivative: new Float64Array(3).fill(1 / 3), allowedStress: 50, sharper: sharper && n === finished.length - 1,
      }).design);
      return [...designs.at(-1) ?? []];
    };
    expect(after(false, 50, 50, 'not-carried')).toEqual(after(true, 50, 50, 'not-carried'));
    expect(after(false, 50, 50, 50)).not.toEqual(after(true, 50, 50, 50));
  });
});

describe('the optimizer', () => {
  it('makes a part light that is safe in each case', async () => {
    const run = (maxStress: number, weight = 1) => new CasesOptimizer(new FakeEngine(), createWorker).run({
      ...SPEC, cases: [{ weight: 1, forces: [1] }, { weight, forces: [2] }], parameters: { ...SPEC.parameters, volumeFraction: 1, maxStress, maxIterations: 300, betaInterval: 10, betaMax: 8, moveLimit: 0.05 },
    });
    const { result } = await run(2);
    // A bar needs what the case asks that pulls it harder, and none less than half of what the most loaded one does.
    const needed = cells((i) => Math.max(i + 1, CELLS - i) / CELLS / 2);
    expect(result.iterations.at(-1)?.stress).toBeCloseTo(2, 1);
    expect(result.iterations.at(-1)?.volume).toBeGreaterThan(0.99 * mean(needed));
    expect(result.iterations.at(-1)?.volume).toBeLessThan(1.05 * mean(needed));
    expect(result.state.asymptotes).toHaveLength(6 * CELLS);
    expect((await run(4)).result.iterations.at(-1)?.volume).toBeCloseTo((result.iterations.at(-1)?.volume ?? NaN) / 2, 2);
    expect((await run(2, 10)).result.state.design).toEqual(result.state.design);
  });

  it('refuses to go on from the design of another problem', async () => {
    const run = (from: DesignState) => new CasesOptimizer(new FakeEngine(), createWorker).run({ ...SPEC, worst: true, from });
    const state = { iterations: 3, beta: 1 };
    await expect(run({ ...state, design: new Float64Array(3) })).rejects.toMatchObject({ code: 'bad-input' });
    await expect(run({ ...state, design: new Float64Array(CELLS).fill(0.5), asymptotes: new Float64Array(CELLS) })).rejects.toMatchObject({ code: 'bad-input' });
  });

  it('does not rest before the stress of the finished part is known', async () => {
    const run = (betaMax: number, tolerance: number) => new CasesOptimizer(new FakeEngine(), createWorker).run({
      ...SPEC, parameters: { ...SPEC.parameters, volumeFraction: 1, maxStress: 1.3, maxIterations: 150, betaMax, moveLimit: 0.05, tolerance },
    });
    // The estimate is too high for the full part, which then stays as it is for a while.
    for (const betaMax of [4, 8]) expect((await run(betaMax, 1e-5)).result.iterations.at(-1)?.stress).toBeCloseTo(1.3, 1);
    // The steps get shorter with β, and so does what counts as no change.
    const { iterations } = (await run(64, 0.01)).result;
    expect(iterations.filter(({ beta }) => beta === 64).length).toBeGreaterThan(1);
  });

  it('goes on until the part carries its loads, if it has just come apart at the last iteration', async () => {
    const fake = new FakeEngine();
    const run = fake.run.bind(fake);
    let evaluated = 0;
    vi.spyOn(fake, 'run').mockImplementation(async (spec, options) => {
      const done = await run(spec, options);
      const { result } = done;
      if (result.kind !== 'evaluate' || ![30, 31].includes(++evaluated)) return done;
      return { ...done, result: { ...result, loads: result.loads.map((load) => ({ ...load, ...(load.stress && { stress: { ...load.stress, finished: 'not-carried' as const } }) })) } };
    });
    const reported: Iteration[] = []; // on a slow computer also these
    const { result } = await new CasesOptimizer(fake, createWorker).run({ ...SPEC, parameters: { ...SPEC.parameters, maxStress: 2, maxIterations: 30, betaInterval: 1, betaMax: 8 } }, { onProgress: ({ iterations }) => reported.push(...iterations) });
    expect(result.ended).toBe('max-iterations');
    const all = [...reported, ...result.iterations];
    expect(all.at(-1)).toMatchObject({ number: 32, stress: expect.any(Number) as number });
    expect(all.at(-2)).not.toHaveProperty('stress');
  });

  let engine: FakeEngine;
  let workers: ReturnType<typeof createWorker>[];
  let optimizer: CasesOptimizer;
  const start = (options = {}) => {
    engine = new FakeEngine(options);
    workers = [];
    optimizer = new CasesOptimizer(engine, () => {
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
    optimizer = new CasesOptimizer(engine, () => {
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
    const compliances = all.map((i) => i.compliance);
    expect(compliances.at(-1)).toBeLessThan((compliances[0] ?? NaN) - 0.05);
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
    const heavy: CasesSpec = { ...SPEC, conditions: [...SPEC.conditions, { type: 'body-force', force: [0, 0, -1] }] };
    const whole = (await optimizer.run(heavy)).result;
    expect(whole.state.asymptotes).toHaveLength(4 * CELLS);
    expect((await optimizer.run(SPEC)).result.state).not.toHaveProperty('asymptotes');
    const { result: { state } } = await optimizer.run({ ...heavy, parameters: { ...heavy.parameters, maxIterations: 8 } });
    const saved = structuredClone(state);
    expect((await optimizer.run({ kind: 'resume', maxIterations: 25 })).result.state).toEqual(whole.state);
    expect(state).toEqual(saved);
    expect((await optimizer.run({ ...heavy, from: saved })).result.state).toEqual(whole.state);
  });

  it('gives the densities at the nodes of a mesh that is no grid', async () => {
    const mesh = { points: new Float64Array(24), cellSizes: Uint32Array.of(8), nodes: Uint32Array.from({ length: 8 }, (_, i) => i), nodeOfPoint: new Uint32Array(3), cellOfTriangle: new Uint32Array(1) };
    const { result } = await optimizer.run({ ...SPEC, mesh });
    expect(result.meshDensity).toHaveLength(8);
    expect((await optimizer.run(SPEC)).result).not.toHaveProperty('meshDensity');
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
