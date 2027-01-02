/** The jobs that examine a finished part. */
import type { FindBucklingSpec, FindFrequenciesSpec } from '../../interface/cases';
import type { JobId, JobResult, Vec3 } from '../../interface/protocol';
import type { LoadedCore } from './core-load';
import type { Graphics } from './graphics';
import type { RunningJob } from './jobs';
import { actTogether, badInput, onMasses, onPart, withoutWeight } from './problem';

type Api = LoadedCore['api'];
type Found = InstanceType<Api['FindBucklingJob']> | InstanceType<Api['FindFrequenciesJob']>;

function running<Job extends Found>(job: Job, graphics: Graphics | undefined, result: (job: Job) => JobResult): RunningJob {
  if (graphics) job.accelerate(graphics.set, graphics.solve);
  return {
    step: () => job.step(),
    progress: () => ({ fraction: job.fraction() }),
    result: () => result(job),
    end: () => {
      job.free();
    },
  };
}

export function createFindBuckling(api: Api, id: JobId, spec: FindBucklingSpec, graphics?: Graphics): RunningJob {
  const { density, level, loads, load = 0, grid } = spec;
  if (loads && !loads[load]) throw badInput(`there is no load ${String(load)}`);
  const job = onPart(api, spec, (problem) => {
    actTogether(problem, withoutWeight(loads));
    return new api.FindBucklingJob(id, problem, density, level, load);
  }, grid);
  return running(job, graphics, (found) => ({
    kind: 'find-buckling',
    bucklings: [...found.factors()].map((factor, i) => ({ factor, shape: found.shape(i), strain: found.strain(i), thickness: found.thickness(i) ?? null })),
    atMost: found.at_most() ?? null,
  }));
}

export function createFindFrequencies(api: Api, id: JobId, spec: FindFrequenciesSpec, graphics?: Graphics): RunningJob {
  const { density, level, loads, load = 0, grid, material, massDensity, masses } = spec;
  // A part also swings without a load.
  if (loads?.length && !loads[load]) throw badInput(`there is no load ${String(load)}`);
  const job = onPart(api, spec, (problem) => {
    actTogether(problem, withoutWeight(loads));
    return onMasses(api, material, masses, (all, pulls) => new api.FindFrequenciesJob(id, problem, density, level, load, massDensity, all, pulls));
  }, grid);
  return running(job, graphics, (found) => ({
    kind: 'find-frequencies',
    vibrations: [...found.frequencies()].map((frequency, i) => ({ frequency, shape: found.shape(i), moving: [...found.moving(i)] as unknown as Vec3 })),
  }));
}
