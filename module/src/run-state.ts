import type { LoadedCore } from './core-load';
import type { DesignState, Iteration } from '../../interface/protocol';

type Api = LoadedCore['api'];
type OptimizationJob = InstanceType<Api['OptimizationJob']>;

export function goOn(api: Api, p: InstanceType<Api['OptimizationParameters']>, { design, iterations, beta, contact, asymptotes, finished, kept }: DesignState): void {
  p.go_on_from(design, iterations, beta, contact, asymptotes, finished);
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
  return { design: job.design(), iterations: job.iterations(), beta: job.beta(), contact: job.contact(), asymptotes: job.asymptotes(), finished: job.finished(), ...(kept && { kept }) };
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
