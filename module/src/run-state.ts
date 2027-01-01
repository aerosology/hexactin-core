import type { LoadedCore } from './core-load';
import type { DesignState, Iteration } from '../../interface/protocol';

type Api = LoadedCore['api'];
type OptimizationJob = InstanceType<Api['OptimizationJob']>;

export function goOn(p: InstanceType<Api['OptimizationParameters']>, { design, iterations, beta, contact, asymptotes, finished }: DesignState): void {
  p.go_on_from(design, iterations, beta, contact, asymptotes, finished);
}

export function stateOf(job: OptimizationJob): DesignState {
  return { design: job.design(), iterations: job.iterations(), beta: job.beta(), contact: job.contact(), asymptotes: job.asymptotes(), finished: job.finished() };
}

export function lastIteration(job: OptimizationJob): Iteration | null {
  const last = job.last();
  if (!last) return null;
  const { number, compliance, output, displacement, stress, volume, change, beta, solver_iterations: solverIterations } = last;
  last.free();
  return { number, compliance, ...(output !== undefined && { output }), ...(displacement !== undefined && { displacement }), ...(stress !== undefined && { stress }), volume, change, beta, solverIterations };
}
