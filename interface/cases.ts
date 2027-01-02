/** Several load cases in one optimization, natural frequencies and buckling: what the jobs of `protocol.ts` take and return for them. From version 1.5.0 on. */
import type { AnalyzePartSpec, FaceCondition, PlaceDensitySpec, Vec3 } from './protocol';

/** Forces that act together, but not at the same time as those of the other cases. */
export interface LoadCase {
  /** Above 0. Only the ratios count. Without effect with a limit and with `vibration`. */
  readonly weight: number;
  /** The numbers of its forces in `conditions`, counted from 0, as in `loads` of `analyze-part`. */
  readonly forces: readonly number[];
}

/**
 * A mass that the part carries, as a point that follows the mean movement and turning of these faces and does not make them stiffer. Its weight is no
 * load; for that see `at` of a force.
 */
export interface CarriedMass extends Pick<Extract<FaceCondition, { type: 'force' }>, 'triangles' | 'within'> {
  readonly mass: number;
  /** Its center of gravity, which may lie beside the part. */
  readonly at: Vec3;
}

/** In units that fit the others: with mm and N/mm² a mass is in t, a mass per volume in t/mm³ and a frequency in Hz. */
export interface Swinging {
  /** Mass per volume of solid material. */
  readonly massDensity: number;
  readonly masses: readonly CarriedMass[];
}

/**
 * What `optimize-part` takes in addition. Without `cases` all forces act together. `cases` and `vibration` go neither with an `output` nor with an
 * `aim`. Up to version 1.13.0 they did not go with `maxDisplacement`; from which version on they go with `continuation`: `cases` from 1.7.0 on, with
 * `maxStress` from 1.11.0 on, `vibration` from 1.14.0 on.
 */
export interface CasesOfPart {
  /**
   * The weighted mean of their compliances is to become small, or with limits the part as light as these allow in every one of them. None only
   * with `vibration`.
   */
  readonly cases?: readonly LoadCase[];
  /** The highest of the compliances, each times its weight, takes the place of their mean. Without effect with a limit and with `vibration`. */
  readonly worst?: boolean;
  /** With `cases`, as in `analyze-part`. */
  readonly mirrorEach?: boolean;
  /**
   * The slowest natural frequency is to become high, or the part light with at least `leastFrequency` once it is finished; `volumeFraction` is then
   * without effect. From version 1.14.0 on `leastFrequency` goes together with `maxStress` and `maxDisplacement`, and the part keeps all limits
   * in every one of the `cases`. Without such a limit the `cases` are only looked at, and without them no force acts: `deformation` is then
   * `not-carried`. Up to version 1.17.0 all of a symmetric part was computed, whatever `mirrorEach` said. Up to version 1.13.0 not with `mirrorEach` or a `mesh`.
   */
  readonly vibration?: Swinging & { readonly leastFrequency?: number };
}

type FinishedPart = Pick<AnalyzePartSpec, 'surface' | 'grid' | 'material' | 'conditions' | 'loads'> & Pick<PlaceDensitySpec, 'density' | 'level'>;

/** The slowest natural frequencies of a finished part, solid where `density` exceeds `level`. Its loads do not change them, except for what a bolt touches. */
export interface FindFrequenciesSpec extends FinishedPart, Swinging {
  readonly kind: 'find-frequencies';
  /** What bolts touch is as under this one of the `loads`; the first when left out. */
  readonly load?: number;
}

export interface Vibration {
  /** In Hz with the units of `Swinging`. */
  readonly frequency: number;
  /** x, y, z of each node of the grid; of the part the farthest one moves by 1. Around the part it goes on as its side moves. */
  readonly shape: Float32Array;
  /** Of all the mass, the share that swings along when the supports are shaken along x, y and z (0 to 1). */
  readonly moving: Vec3;
}

export interface FindFrequenciesResult {
  readonly kind: 'find-frequencies';
  /** The slowest first, at most 6. */
  readonly vibrations: readonly Vibration[];
}

/** How many times a load a finished part, solid where `density` exceeds `level`, carries before it buckles. */
export interface FindBucklingSpec extends FinishedPart {
  readonly kind: 'find-buckling';
  /** Which of the `loads` grows; the first when left out. */
  readonly load?: number;
}

export interface Buckling {
  /** So many times the load. */
  readonly factor: number;
  /** As in `Vibration`. */
  readonly shape: Float32Array;
  /** At each node, how much the material is deformed then, relative to other nodes. */
  readonly strain: Float32Array;
  /** Of the place that buckles, in cells; null where it ends on the borders of cells. Otherwise struts only a few cells thick come out too strong. */
  readonly thickness: number | null;
}

export interface FindBucklingResult {
  readonly kind: 'find-buckling';
  /** The smallest factor first, at most 3; fewer, or none, if there are no others or the search was given up. */
  readonly bucklings: readonly Buckling[];
  /** The search was given up before the next one was exact: the part buckles there or earlier. */
  readonly atMost: number | null;
}

/** Of a search, 0 to 1. */
export interface SearchProgress {
  readonly fraction: number;
}
