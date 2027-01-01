import { EngineError } from '../../../interface/client';

export const cancelled = () => new EngineError('cancelled', 'cancelled');

/** How browsers say that an array finds no place. */
const NO_MEMORY = /allocat|out of memory|array length/i;

/** What a worker answers that gives one answer to each question. */
export function ask<Answer extends object>(worker: Worker, question: unknown, moved: Transferable[], signal: AbortSignal): Promise<Answer> {
  const { promise, resolve, reject } = Promise.withResolvers<Answer>();
  const abort = () => {
    reject(cancelled());
  };
  signal.addEventListener('abort', abort);
  worker.onmessage = ({ data }: MessageEvent<Answer | { error: string }>) => {
    if ('error' in data) reject(new EngineError(NO_MEMORY.test(data.error) ? 'out-of-memory' : 'crashed', data.error));
    else resolve(data);
  };
  worker.onerror = (e) => {
    reject(new EngineError('unavailable', e.message || 'a part of the core could not be loaded'));
  };
  worker.postMessage(question, moved);
  return promise.finally(() => {
    signal.removeEventListener('abort', abort);
  });
}
