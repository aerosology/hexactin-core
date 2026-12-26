import { expect } from 'vitest';
import type { LoadedCore } from '../../src/core-load';
import { createEngine } from '../../src/engine';
import type { ToEngine } from '../../../interface/protocol';
import type { FromCore } from '../../src/relay';

export async function startEngine(core: LoadedCore) {
  const messages: FromCore[] = [];
  let onPause: () => void = () => undefined;
  const send = createEngine({
    cores: 4,
    post: (m) => messages.push(m),
    load: () => Promise.resolve({ core }),
    pause: () => {
      onPause();
      return Promise.resolve();
    },
  });
  const finish = async (id: number, ...toSend: ToEngine[]) => {
    toSend.forEach(send);
    const end = () => messages.find((m) => (m.type === 'done' || m.type === 'failed') && m.id === id);
    await expect.poll(end, { timeout: 20_000 }).toBeDefined();
    return end();
  };
  send({ type: 'init' });
  await expect.poll(() => messages[0]?.type).toBe('ready');
  return { messages, send, finish, whilePausing: (f: () => void) => (onPause = f) };
}
