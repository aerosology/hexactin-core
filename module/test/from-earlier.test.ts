import { expect, it } from 'vitest';
import { fromEarlier } from '../src/load-cases/from-earlier';

it('goes on with a run that version 1.5.0 has saved', () => {
  const state = { design: Float64Array.of(0, 0.4), iterations: 7, beta: 2 };
  expect(fromEarlier(state, true)).toEqual({ ...state, design: Float64Array.of(1e-3, 0.4) });
  const asymptotes = Float64Array.of(0, 0.45, 0.02, 0.5, 0.5, 0.25, -3, -2);
  expect(fromEarlier({ ...state, asymptotes }, true)).toEqual({ ...state, asymptotes: Float64Array.of(0, 0.45, 0.02, 0.5, -0.5, 0.2, 0.5, 0.7) });
  const now = { ...state, asymptotes: new Float64Array(10) };
  expect(fromEarlier(now, true)).toEqual(now);
  // Saved by a run for the worst case
  expect(fromEarlier({ ...now, design: Float64Array.of(0.4, 0.6) }, false)).toEqual({ design: Float64Array.of(0.4, 0.6), iterations: 7, beta: 2 });
});
