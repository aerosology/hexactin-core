import type { LoadedCore } from './core-load';
import type { DesignState, Iteration } from '../../interface/protocol';

type Api = LoadedCore['api'];
type OptimizationJob = InstanceType<Api['OptimizationJob']>;

export function goOn(api: Api, p: InstanceType<Api['OptimizationParameters']>, { design, iterations, beta, contact, asymptotes, finished, kept }: DesignState): void {
  // Without a limit it is saved as 1, however many loads there are, and with one as long as nobody has looked at a finished part.
  const isKnown = (p.max_displacement !== undefined || p.max_stress !== undefined) && finished !== undefined && finished !== 1;
  p.go_on_from(design, iterations, beta, contact, asymptotes, isKnown ? Float64Array.from([finished].flat()) : undefined);
  if (!kept) return;
  const { solverIterations, ...rest } = kept.iteration;
  const iteration = Object.assign(new api.OptimizationIteration(), rest, { solver_iterations: solverIterations });
  p.keep(iteration, kept.density, kept.contact);
  iteration.free();
}

export function stateOf(job: OptimizationJob): DesignState {
  const best = job.kept();
  const kept = best && { iteration: iterationOf(best.iteration), density: best.density, contact: best.contact };
  best?.free();
  return { design: job.design(), iterations: job.iterations(), beta: job.beta(), contact: job.contact(), asymptotes: job.asymptotes(), finished: finishedOf(job), ...(kept && { kept }) };
}

/** As versions before 1.11.0 know it, where one load acts. */
function finishedOf(job: OptimizationJob): number | number[] {
  const [first = 1, ...others] = job.finished();
  return others.length ? [first, ...others] : first;
}

export function lastIteration(job: OptimizationJob): Iteration | null {
  const last = job.last();
  return last ? iterationOf(last) : null;
}

/** From now until the next step the job shows its best design, if that is not the last one. */
export function showKept(job: OptimizationJob): Iteration | null {
  const best = job.show_kept();
  return best ? iterationOf(best) : null;
}

function iterationOf(from: InstanceType<Api['OptimizationIteration']>): Iteration {
  const { number, compliance, output, displacement, stress, volume, change, beta, solver_iterations: solverIterations } = from;
  from.free();
  return { number, compliance, ...(output !== undefined && { output }), ...(displacement !== undefined && { displacement }), ...(stress !== undefined && { stress }), volume, change, beta, solverIterations };
}
