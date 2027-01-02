import { expect, it } from 'vitest';
import { fromEarlier } from '../src/load-cases/from-earlier';

it('goes on with a run that an earlier version has saved', () => {
  const state = { design: Float64Array.of(0, 0.4), iterations: 7, beta: 2 };
  expect(fromEarlier(state, 1, true)).toEqual({ ...state, design: Float64Array.of(1e-3, 0.4) });
  const asymptotes = Float64Array.of(0, 0.45, 0.02, 0.5, 0.5, 0.25, -3, -2);
  const converted = Float64Array.of(0, 0.45, 0.02, 0.5, -0.5, 0.2, 0.5, 0.7);
  expect(fromEarlier({ ...state, asymptotes }, 1, true)).toEqual({ ...state, asymptotes: converted });
  const now = { ...state, asymptotes: new Float64Array(10) };
  expect(fromEarlier(now, 1, true)).toEqual(now);
  // For the worst of two cases, and for the stress under one, it has one value more per cell, whether the part weighs or not.
  const gains = Float64Array.of(...asymptotes, -5, -4);
  expect(fromEarlier({ ...state, asymptotes: gains }, 2, false)).toEqual({ ...state, asymptotes: converted });
  expect(fromEarlier({ ...state, asymptotes: new Float64Array(12) }, 2, true).asymptotes).toHaveLength(12);
  // A limited stress keeps what is saved now.
  expect(fromEarlier({ ...state, asymptotes: converted, finished: [2, 3] }, 3, false)).toEqual({ ...state, asymptotes: converted, finished: [2, 3] });
  // So does the highest frequency, which remembers one value more per cell than before.
  expect(fromEarlier(now, 1, true)).toEqual(now);
  // Another goal, whose values are as many as those of an earlier version for this one
  expect(fromEarlier({ ...state, asymptotes: converted }, 1, true)).toEqual({ ...state, asymptotes: converted });
  // A single case with `worst`
  expect(fromEarlier({ ...now, design: Float64Array.of(0.4, 0.6) }, 1, false)).toEqual({ design: Float64Array.of(0.4, 0.6), iterations: 7, beta: 2 });
});
