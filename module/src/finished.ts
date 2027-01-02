/** The jobs that examine a finished part. */
import type { FindBucklingSpec } from '../../interface/cases';
import type { JobId } from '../../interface/protocol';
import type { LoadedCore } from './core-load';
import type { Graphics } from './graphics';
import type { RunningJob } from './jobs';
import { actTogether, badInput, onPart, withoutWeight } from './problem';

type Api = LoadedCore['api'];

const range = (count: number): number[] => [...Array(count).keys()];

export function createFindBuckling(api: Api, id: JobId, spec: FindBucklingSpec, graphics?: Graphics): RunningJob {
  const { density, level, loads, load = 0, grid } = spec;
  if (loads && !loads[load]) throw badInput(`there is no load ${String(load)}`);
  const job = onPart(api, spec, (problem) => {
    actTogether(problem, withoutWeight(loads));
    return new api.FindBucklingJob(id, problem, density, level, load);
  }, grid);
  if (graphics) job.accelerate(graphics.set, graphics.solve);
  return {
    step: () => job.step(),
    progress: () => ({ fraction: job.fraction() }),
    result() {
      const factors = [...job.factors()];
      return {
        kind: 'find-buckling',
        bucklings: range(factors.length).map((i) => ({ factor: factors[i] ?? NaN, shape: job.shape(i), strain: job.strain(i), thickness: job.thickness(i) ?? null })),
        atMost: job.at_most() ?? null,
      };
    },
    end: () => {
      job.free();
    },
  };
}
