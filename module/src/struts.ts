import type { DesignStrutsProgress, DesignStrutsResult, DesignStrutsSpec, FoundStruts, ReadStrutsSpec, Struts } from '../../interface/struts';
import type { JobId, JobResult, Surface } from '../../interface/protocol';
import type { LoadedCore } from './core-load';
import { issue } from './issue';
import type { RunningJob } from './jobs';
import { actTogether, onPart, withoutWeight } from './problem';
import { cutResult, loadCutter } from './result-mesh';
import { tidy } from './result-tidy';
import type { StrutFaces } from './step-save';
import { readShape, type StrutShape } from './strut-shape';

type Api = LoadedCore['api'];
type ReadStruts = InstanceType<Api['ReadStruts']>;
type DesignJob = ReturnType<ReadStruts['design']>;
type RecalculationJob = InstanceType<Api['RecalculationJob']>;

/** As in `core/topo-cli/src/evaluate.rs`, in diameters of the thinnest strut. */
const DEVIATION = 0.025;

function strutsOf(layout: ReturnType<ReadStruts['layout']>): FoundStruts {
  try {
    return { joints: layout.joints(), ends: layout.ends(), diameters: layout.diameters(), added: layout.added(), images: layout.images() };
  } finally {
    layout.free();
  }
}

function read(api: Api, id: JobId, spec: ReadStrutsSpec | DesignStrutsSpec): ReadStruts {
  return onPart(api, spec, (problem) => {
    actTogether(problem, withoutWeight(spec.loads));
    return new api.ReadStruts(id, problem, spec.density, spec.level, spec.thickness);
  }, spec.grid);
}

export function createStrutReading(api: Api, id: JobId, spec: ReadStrutsSpec): RunningJob {
  let found: JobResult<'read-struts'> | undefined;
  return {
    step() {
      const of = read(api, id, spec);
      try {
        found = { kind: 'read-struts', struts: strutsOf(of.layout()), covered: of.covered(), slenderness: of.slender(), cellsAcross: of.across(), suitable: of.is_good() };
      } finally {
        of.free();
      }
      return true;
    },
    progress: () => {
      throw new Error('reading struts takes one step');
    },
    result() {
      if (!found) throw new Error('there are no struts');
      return found;
    },
    end: () => undefined,
  };
}

export function facesOfStruts(api: Api, id: JobId, { points, triangles }: Surface, { joints, ends, diameters }: Struts, deviation: number): StrutFaces {
  const made = new api.StrutFaces(id, points, triangles, joints, ends, diameters, deviation);
  try {
    const bars = made.bars();
    return {
      surface: { points: made.points(), triangles: made.triangles() },
      bars: Array.from({ length: bars.length / 2 }, (_, b) => ({ first: bars[2 * b] ?? 0, sides: bars[2 * b + 1] ?? 0 })),
    };
  } finally {
    made.free();
  }
}

export function smoothStruts(api: Api, id: JobId, shape: Float64Array): StrutShape | null {
  const numbers = api.smooth_struts(id, shape);
  return numbers ? readShape(numbers) : null;
}

/** The twin of `core/topo-cli/src/struts.rs`. */
export async function createStrutDesign(api: Api, id: JobId, spec: DesignStrutsSpec): Promise<RunningJob> {
  const { surface: part, held, loaded, pockets = [], struts, thickness, maxStress, buckling, search } = spec;
  const cutter = await loadCutter();
  let design: DesignJob | undefined;
  let isSized = false;
  let check: { readonly job: RecalculationJob; readonly volume: number; readonly about: Pick<DesignStrutsResult, 'struts' | 'around' | 'shape' | 'buckling'>; readonly keeps: Pick<DesignStrutsResult['holds'], 'buckling' | 'space'> } | undefined;
  let best: Omit<DesignStrutsResult, 'rounds'> | undefined;
  /** Begun, and ended with values */
  let [round, calculated] = [0, 0];

  function startDesign(): DesignJob {
    const found = read(api, id, spec);
    const used = struts ? found.with(struts.joints, struts.ends, struts.diameters, struts.added) : found;
    return used.design(id, thickness, maxStress, buckling, search);
  }

  function startCheck({ points, triangles }: Surface, cellSize: number): RecalculationJob {
    return onPart(api, spec, (problem) => {
      actTogether(problem, withoutWeight(spec.loads));
      return new api.RecalculationJob(id, points, triangles, problem, cellSize, undefined, true);
    }, spec.grid);
  }

  function begin(of: DesignJob): void {
    const solid = of.solid();
    let around: Surface;
    try {
      around = { points: solid.points(), triangles: solid.triangles() };
    } finally {
      solid.free();
    }
    const { surface, kept, joined } = cutResult(cutter, { result: around, part, deviation: DEVIATION * of.thinnest(), held, loaded, moved: [], pockets });
    if (!joined) throw issue('bad-input', 'the struts do not join the loads with the supports');
    round++;
    const cell = of.cell();
    // The cut may leave crumbs at the sides of the part, which no cell fits into.
    const bodies = kept.filter(({ volume }) => volume > cell ** 3);
    check = {
      job: startCheck(tidy(surface, bodies.flatMap(({ shells }) => shells.flat())), cell),
      volume: bodies.reduce((sum, { volume }) => sum + volume, 0),
      about: { struts: strutsOf(of.layout()), around, shape: of.shape() ?? null, buckling: of.buckling() },
      keeps: { buckling: of.is_stable(), space: of.is_inside() },
    };
  }

  /** Whether the part is calculated. Without a mesh that fits it another one follows, if that is worth its time. */
  function calculate(of: DesignJob, { job }: NonNullable<typeof check>): 'running' | 'done' | 'given-up' {
    try {
      return job.step() ? 'done' : 'running';
    } catch (e) {
      if (!(e instanceof Error) || e.name !== 'bad-input') throw e;
      job.free();
      check = undefined;
      if (of.vary()) return 'running';
      if (!best) throw e;
      return 'given-up';
    }
  }

  /** Whether the best part is found. */
  function learn(of: DesignJob, { job, volume, about, keeps }: NonNullable<typeof check>): boolean {
    const values = job.take();
    if (!values) throw new Error('there are no values');
    let surface: Surface, stress: Float32Array, cell: number;
    try {
      [surface, stress, cell] = [{ points: values.points(), triangles: values.triangles() }, values.stress(), values.size()];
    } finally {
      values.free();
    }
    job.free();
    check = undefined;
    calculated++;
    const learned = of.learn(volume, cell, surface.points, stress);
    const { stress: highest, holds, is_best: isBest, is_enough: isEnough } = learned;
    learned.free();
    if (isBest) best = { kind: 'design-struts', ...about, surface, stress, volume, highest, holds: { stress: holds, ...keeps } };
    return isEnough;
  }

  function next(): boolean {
    design ??= startDesign();
    if (!isSized) isSized = design.step();
    else if (!check) begin(design);
    else {
      const how = calculate(design, check);
      return how === 'given-up' || (how === 'done' && learn(design, check));
    }
    return false;
  }

  return {
    step() {
      try {
        return next();
      } catch (e) {
        // The best part so far holds all the same.
        if (best && e instanceof Error && (e.name === 'bad-input' || e.name === 'out-of-memory')) return true;
        throw e;
      }
    },
    // Asked only once the page wants a stop: without a part the search ends, and the first part follows.
    canStop() {
      if (!best) design?.stop();
      return best !== undefined;
    },
    progress(): DesignStrutsProgress {
      if (isSized) return { stage: 'check', fraction: check?.job.fraction() ?? 0, round: Math.max(1, round) };
      return { stage: 'search', fraction: design?.fraction() ?? 0, struts: design && design.fraction() > 0 ? strutsOf(design.layout()) : null };
    },
    result() {
      if (!best) throw new Error('there is no part');
      return { ...best, rounds: calculated };
    },
    end() {
      check?.job.free();
      design?.free();
    },
  };
}
