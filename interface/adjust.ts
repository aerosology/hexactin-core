import type { Swinging } from './cases';
import type { AnalyzePartSpec, RecalculateSpec, Surface } from './protocol';

/**
 * From version 1.10.0 on. Moves the whole surface of a result evenly, inwards where the limits leave a reserve and outwards where one is violated,
 * and calculates the part each time, until the strictest limit just holds. What the result shares with the sides of the part stays, as do its solid
 * and empty zones and what lies at supports and loads. At least one of the limits is needed, all of them above zero.
 *
 * Takes the result as `recalculate` does, and needs the loads joined with the supports. `bad-input` with the reason for an `output` and an `aim`, if
 * the result fills the part, and if no mesh follows it. `stop` ends the job with the best part so far, at the earliest after the first one.
 */
export interface AdjustSurfaceSpec extends Omit<RecalculateSpec, 'kind' | 'moved' | 'cellSize' | 'reach'> {
  readonly kind: 'adjust-surface';
  /** As in `analyze-part`. */
  readonly loads?: AnalyzePartSpec['loads'];
  /** Of the optimization, in the length of the surface. This far and half as much again the surface moves at most. */
  readonly cellSize: number;
  /** The least that moving inwards may leave, 0 for no limit. What is thinner already stays as it is. */
  readonly thickness: number;
  /** Von Mises, under any load, not at most `reach` away from supports and loads. */
  readonly maxStress?: number;
  readonly reach: number;
  /** Of the place that moves farthest, under any load. */
  readonly maxDisplacement?: number;
  /** The slowest natural frequency is at least this. */
  readonly vibration?: Swinging & { readonly leastFrequency: number };
}

/** `round` counts from 1, `fraction` is that of the round. */
export interface AdjustSurfaceProgress {
  readonly round: number;
  readonly fraction: number;
}

export interface AdjustedValues {
  readonly volume: number;
  /** The highest that counts. */
  readonly stress: number;
  readonly displacement: number;
  /** Only with `vibration`. */
  readonly frequency: number | null;
}

export interface AdjustSurfaceResult {
  readonly kind: 'adjust-surface';
  /** So far outwards, below zero inwards. */
  readonly shift: number;
  /** Before it is cut with the part: `around` of `save-result` and `recalculate`. */
  readonly around: Surface;
  /** The part, with the highest stress of all loads and the displacement under the last one at its points. */
  readonly surface: Surface;
  readonly stress: Float32Array;
  readonly displacement: Float32Array;
  /** x, y, z of each of its points: from where it has come, to where it is; 0 away from what has moved. */
  readonly ways: Float32Array;
  /** Of the result as it was, calculated in the same way. */
  readonly before: AdjustedValues;
  readonly after: AdjustedValues;
  readonly strictest: 'stress' | 'displacement' | 'frequency';
  /** Otherwise this is the part that lacks least: more material in the optimization helps. */
  readonly holds: boolean;
  /** The limits allow clearly more, but nothing thinner that holds could be calculated: less material in the optimization makes a lighter part. */
  readonly hasReserve: boolean;
  /** So many times the part was calculated to the end. */
  readonly rounds: number;
}
