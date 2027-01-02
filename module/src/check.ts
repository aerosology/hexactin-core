import type { CheckPartResult, CheckPartSpec } from '../../interface/check';
import type { Effect, JobId, Recalculated } from '../../interface/protocol';
import type { LoadedCore } from './core-load';
import type { RunningJob } from './jobs';
import { actTogether, onMasses, onPart, withoutWeight } from './problem';
import { onBothMeshes } from './result-recalculate';

type Api = LoadedCore['api'];

/** Around a sharp edge the stress of so many cells follows the size of the cells. */
const CELLS_AT_EDGE = 2;

/** The effects of the last load come without the forces of the others. */
function onAllConditions<T extends Recalculated>(values: T, { conditions, loads = [] }: CheckPartSpec): T {
  const named = new Set(loads.slice(0, -1).flat());
  for (const n of loads.at(-1) ?? []) named.delete(n);
  const acting = values.effects.values();
  return { ...values, effects: conditions.map((_, n): Effect => (named.has(n) ? { type: 'none' } : (acting.next().value ?? { type: 'none' }))) };
}

export function createPartCheck(api: Api, id: JobId, spec: CheckPartSpec): RunningJob {
  const { surface: { points, triangles }, loads, reach, vibration, material } = spec;
  const size = api.first_cell_size(points, triangles);
  let job = onPart(api, spec, (problem) => {
    actTogether(problem, withoutWeight(loads));
    return new api.RecalculationJob(id, points, triangles, problem, size, reach, false);
  }).finished();
  if (vibration) job = onMasses(api, material, vibration.masses, (masses, pulls) => job.swinging(vibration.massDensity, masses, pulls));
  return {
    step: () => job.step(),
    progress: () => ({ fraction: job.fraction() }),
    result(): CheckPartResult {
      const values = job.take();
      if (!values) throw new Error('there are no values');
      try {
        const common = onBothMeshes(values);
        const { surface, near, values: { cellSize }, larger } = common;
        if (!near) throw new Error('it is unknown what is near the conditions');
        const sharp = api.places_near_sharp(id, points, triangles, surface.points, CELLS_AT_EDGE * cellSize);
        return { kind: 'check-part', ...common, values: onAllConditions(common.values, spec), larger: larger && onAllConditions(larger, spec), near, sharp, farthest: values.farthest(), frequency: values.frequency() ?? null };
      } finally {
        values.free();
      }
    },
    end() {
      job.free();
    },
  };
}
