/** The jobs that ask the core many times: natural frequencies, also as the goal of an optimization, and buckling. */
import { EngineClient, EngineError, type EngineWorker } from '../../interface/client';
import type { CarriedMass, FindBucklingSpec, FindFrequenciesSpec } from '../../interface/cases';
import type { JobSpec, OptimizePartSpec, OptimizeProgress } from '../../interface/protocol';
import { findBuckling } from './buckling/factors';
import type { Conducted } from './conductor';
import { FrequencyOptimizer, type FrequencySpec } from './load-cases/optimizer';
import { findFrequencies } from './vibration/frequencies';

/** The page decides how long a cancelled job may take; this is as long as a timer can wait. */
const NEVER_MS = 2 ** 31 - 1;

export function createConducted(core: () => EngineWorker): Conducted {
  const engine = new EngineClient(core, { graceMs: NEVER_MS });
  const optimizer = new FrequencyOptimizer(engine);
  return {
    async run(spec: JobSpec, { signal, onProgress }) {
      const found = (fraction: number) => {
        onProgress({ fraction });
      };
      const iterated = (progress: OptimizeProgress) => {
        onProgress(progress);
      };
      switch (spec.kind) {
        case 'find-frequencies':
          optimizer.forget();
          checkFinished(spec);
          checkMasses(spec.masses, spec.massDensity);
          return { kind: 'find-frequencies', vibrations: await findFrequencies(engine, spec, signal, found) };
        case 'find-buckling':
          optimizer.forget();
          checkFinished(spec);
          return findBuckling(engine, spec, signal, found);
        case 'optimize-part':
          optimizer.forget();
          return (await optimizer.run(checked(spec), { signal, onProgress: iterated })).result;
        case 'resume':
          return (await optimizer.run(spec, { signal, onProgress: iterated })).result;
        default:
          throw new Error(`“${spec.kind}” is a job of the core alone`);
      }
    },
    canResume: () => optimizer.canResume(),
    stop: () => {
      optimizer.stop();
    },
    forget: () => {
      optimizer.forget();
    },
  };
}

const refuse = (message: string): EngineError => new EngineError('bad-input', message);
const isAbove0 = (x: number): boolean => x > 0 && x < Infinity;

/** The checked job of an optimization. */
function checked(spec: OptimizePartSpec): FrequencySpec {
  const { cases = [], vibration, conditions, continuation, mesh, mirrorEach, parameters: { maxStress, maxDisplacement, maxCompliance } } = spec;
  if (!vibration) throw new Error('without a vibration this is a job of the core alone');
  if (!cases.every(({ weight }) => isAbove0(weight))) throw refuse('the weight of a load case must be above 0');
  if (continuation) throw refuse('a natural frequency cannot be optimized with larger cells first');
  if (maxDisplacement !== undefined || maxStress !== undefined || maxCompliance !== undefined) throw refuse('a natural frequency cannot be optimized with a limited displacement, stress or compliance');
  if (conditions.some((condition) => condition.type === 'output' || (condition.type === 'force' && condition.aim))) throw refuse('a natural frequency cannot be optimized with an output or a force of uncertain direction');
  if (mesh) throw refuse('a natural frequency can only be optimized in a grid');
  if (mirrorEach) throw refuse('a natural frequency cannot be optimized with a mirroring for each load');
  if (vibration.leastFrequency !== undefined && !isAbove0(vibration.leastFrequency)) throw refuse('the least natural frequency must be above 0');
  checkMasses(vibration.masses, vibration.massDensity);
  return { ...spec, cases, vibration };
}

function checkMasses(masses: readonly CarriedMass[], massDensity: number): void {
  if (!isAbove0(massDensity)) throw refuse('the mass per volume must be above 0');
  if (!masses.every(({ mass, at }) => isAbove0(mass) && at.every(Number.isFinite))) throw refuse('a mass must be above 0 and have a place');
}

function checkFinished({ kind, density, grid, loads, load = 0 }: FindFrequenciesSpec | FindBucklingSpec): void {
  if (density.length !== grid.cells.reduce((count, n) => count * (n + 1), 1)) throw refuse('the density does not fit the grid');
  // A part also swings without a load.
  if (loads && !loads[load] && (loads.length > 0 || kind === 'find-buckling')) throw refuse(`there is no load ${String(load)}`);
}
