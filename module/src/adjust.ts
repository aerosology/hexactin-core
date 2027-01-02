import type { AdjustedValues, AdjustSurfaceResult, AdjustSurfaceSpec } from '../../interface/adjust';
import type { JobId, Surface } from '../../interface/protocol';
import type { LoadedCore } from './core-load';
import { issue } from './issue';
import type { RunningJob } from './jobs';
import { actTogether, onPart, withoutWeight } from './problem';
import { cutResult, loadCutter } from './result-mesh';
import { tidy } from './result-tidy';

type Api = LoadedCore['api'];
type Adjustment = InstanceType<Api['SurfaceAdjustment']>;
type RecalculationJob = InstanceType<Api['RecalculationJob']>;
type Tried = NonNullable<ReturnType<Adjustment['best']>>;

/** As in `core/topo-cli/src/evaluate.rs`, in cells of the grid that the moved surface is made on. */
const DEVIATION = 0.025;
const LIMITS = ['stress', 'displacement', 'frequency'] as const;

const valuesOf = (tried: Tried): AdjustedValues => ({ volume: tried.volume(), stress: tried.stress(), displacement: tried.displacement(), frequency: tried.frequency() ?? null });

const hasName = (e: unknown, names: readonly string[]): boolean => e instanceof Error && names.includes(e.name);

/** The twin of `core/topo-cli/src/adjust.rs`. */
export async function createSurfaceAdjustment(api: Api, id: JobId, spec: AdjustSurfaceSpec, resultAround: () => Surface): Promise<RunningJob> {
  const { surface: part, deviation, held, loaded, pockets = [], cellSize, thickness, maxStress, maxDisplacement, reach, vibration } = spec;
  const cutter = await loadCutter();
  let adjustment: Adjustment | undefined;
  let result: { readonly around: Surface; readonly surface: Surface; readonly volume: number } | undefined;
  let check: { readonly job: RecalculationJob; readonly around: Surface; readonly volume: number } | undefined;
  let best: Pick<AdjustSurfaceResult, 'around' | 'surface' | 'stress' | 'displacement'> | undefined;
  let round = 1;

  /** Null if it came apart or nothing is left */
  function cut(around: Surface, within: number): NonNullable<typeof result> | null {
    const { surface, kept, joined } = cutResult(cutter, { result: around, part, deviation: within, held, loaded, moved: [], pockets });
    if (!joined) return null;
    // The cut may leave crumbs at the sides of the part, which no cell of the optimization fits into.
    const bodies = kept.filter(({ volume }) => volume > cellSize ** 3);
    if (!bodies.length) return null;
    return { around, surface: tidy(surface, bodies.flatMap(({ shells }) => shells.flat())), volume: bodies.reduce((sum, { volume }) => sum + volume, 0) };
  }

  function start(): Adjustment {
    const around = resultAround();
    if (around.triangles.length === 0) throw issue('bad-input', 'nothing of the result is dense enough yet: let it compute longer');
    const made = cut(around, deviation);
    if (!made) throw issue('bad-input', 'the result does not join its loads with its supports yet: let it compute longer');
    result = made;
    const places = Float64Array.from(pockets.flatMap(({ from, to, radius }) => [...from, ...to, radius]));
    return onPart(api, spec, (problem) => {
      actTogether(problem, withoutWeight(spec.loads));
      const { points, triangles } = made.surface;
      return new api.SurfaceAdjustment(id, points, triangles, problem, places, cellSize, made.volume, reach, thickness, maxStress, maxDisplacement, vibration?.leastFrequency);
    });
  }

  function calculationOf({ points, triangles }: Surface, of: Adjustment): RecalculationJob {
    const all = onPart(api, spec, (problem) => {
      actTogether(problem, withoutWeight(spec.loads));
      return new api.RecalculationJob(id, points, triangles, problem, of.size(), undefined, true);
    });
    const job = of.can_go_back() ? all.in_search() : all;
    if (!vibration) return job;
    const { massDensity, masses } = vibration;
    const conditions = masses.map(({ triangles: faces, within }) => ({ type: 'force', triangles: faces, force: [1, 0, 0], per: 'total', ...(within && { within }) }) as const);
    return onPart(api, { ...spec, conditions }, (pulls) => job.swinging(massDensity, Float64Array.from(masses.flatMap(({ mass, at }) => [mass, ...at])), pulls));
  }

  /** False if there is nothing better to come. */
  function begin(of: Adjustment): boolean {
    const moved = of.surface();
    let made = result;
    if (moved) {
      let around: Surface;
      try {
        around = { points: moved.points(), triangles: moved.triangles() };
      } finally {
        moved.free();
      }
      try {
        made = cut(around, DEVIATION * of.fineness()) ?? undefined;
      } catch (e) {
        if (!hasName(e, ['bad-input'])) throw e;
        made = undefined;
      }
    }
    if (!made) return of.learn_apart();
    check = { job: calculationOf(made.surface, of), around: made.around, volume: made.volume };
    return true;
  }

  /** False as above. */
  function calculate(of: Adjustment, { job, around, volume }: NonNullable<typeof check>): boolean {
    try {
      if (!job.step()) return true;
    } catch (e) {
      if (!hasName(e, ['bad-input'])) throw e;
      job.free();
      check = undefined;
      if (of.vary()) return true;
      throw e;
    }
    const values = job.take();
    if (!values) throw new Error('there are no values');
    try {
      // First what may not fit into memory: afterwards `of` counts on this part.
      const now = { around, surface: { points: values.points(), triangles: values.triangles() }, stress: values.stress(), displacement: values.displacement() };
      const learned = of.learn(volume, values);
      const { is_best: isBest, is_enough: isEnough } = learned;
      learned.free();
      if (isBest) best = now;
      if (!isEnough) round++;
      return !isEnough;
    } finally {
      values.free();
      job.free();
      check = undefined;
    }
  }

  return {
    step() {
      try {
        if (!adjustment) adjustment = start();
        else return !(check ? calculate(adjustment, check) : begin(adjustment));
        return false;
      } catch (e) {
        // The best part so far holds all the same.
        if (best && hasName(e, ['bad-input', 'out-of-memory', 'not-converged'])) return true;
        throw e;
      }
    },
    canStop: () => best !== undefined,
    progress: () => ({ round, fraction: check?.job.fraction() ?? 0 }),
    result(): AdjustSurfaceResult {
      const [first, last] = [adjustment?.first(), adjustment?.best()];
      if (!adjustment || !best || !first || !last) throw new Error('there is no part');
      const made: AdjustSurfaceResult = {
        kind: 'adjust-surface', ...best, ways: adjustment.ways(best.surface.points), shift: last.shift(), before: valuesOf(first), after: valuesOf(last), strictest: LIMITS[last.strictest()] ?? 'stress',
        holds: last.holds(), hasReserve: adjustment.has_reserve(), rounds: adjustment.rounds(),
      };
      first.free();
      last.free();
      return made;
    },
    end() {
      check?.job.free();
      adjustment?.free();
    },
  };
}
