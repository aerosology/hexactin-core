/** The jobs that ask the core many times: natural frequencies and buckling. */
import { EngineClient, EngineError, type EngineWorker } from '../../interface/client';
import type { CarriedMass, FindBucklingSpec, FindFrequenciesSpec } from '../../interface/cases';
import type { JobSpec } from '../../interface/protocol';
import { findBuckling } from './buckling/factors';
import type { Conducted } from './conductor';
import { findFrequencies } from './vibration/frequencies';

/** The page decides how long a cancelled job may take; this is as long as a timer can wait. */
const NEVER_MS = 2 ** 31 - 1;

export function createConducted(core: () => EngineWorker): Conducted {
  const engine = new EngineClient(core, { graceMs: NEVER_MS });
  return async (spec: JobSpec, { signal, onProgress }) => {
    const found = (fraction: number) => {
      onProgress({ fraction });
    };
    switch (spec.kind) {
      case 'find-frequencies':
        checkFinished(spec);
        checkMasses(spec.masses, spec.massDensity);
        return { kind: 'find-frequencies', vibrations: await findFrequencies(engine, spec, signal, found) };
      case 'find-buckling':
        checkFinished(spec);
        return findBuckling(engine, spec, signal, found);
      default:
        throw new Error(`“${spec.kind}” is a job of the core alone`);
    }
  };
}

const refuse = (message: string): EngineError => new EngineError('bad-input', message);
const isAbove0 = (x: number): boolean => x > 0 && x < Infinity;

function checkMasses(masses: readonly CarriedMass[], massDensity: number): void {
  if (!isAbove0(massDensity)) throw refuse('the mass per volume must be above 0');
  if (!masses.every(({ mass, at }) => isAbove0(mass) && at.every(Number.isFinite))) throw refuse('a mass must be above 0 and have a place');
}

function checkFinished({ kind, density, grid, loads, load = 0 }: FindFrequenciesSpec | FindBucklingSpec): void {
  if (density.length !== grid.cells.reduce((count, n) => count * (n + 1), 1)) throw refuse('the density does not fit the grid');
  // A part also swings without a load.
  if (loads && !loads[load] && (loads.length > 0 || kind === 'find-buckling')) throw refuse(`there is no load ${String(load)}`);
}
