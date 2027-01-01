/**
 * What makes a part light and safe in each of its load cases: limits of the highest stress of the finished part, and a volume that shrinks while
 * that is lower than allowed everywhere. Of each volume the stiffest part within the limits is looked for: with the volume itself as the aim,
 * struts that carry little but hold others vanished, and the part fell to pieces.
 *
 * The highest stress changes its place from one design to the next, so
 * its change is that of a power mean, scaled to the highest one: C. Le, J. Norato, T. Bruns, C. Ha, D. Tortorelli, "Stress-based topology
 * optimization for continua", Struct. Multidiscip. Optim. 41 (2010), 605-620 (section 4).
 */
import type { EvaluateResult } from '../../../interface/protocol';
import type { Limit } from './distribution';

/** While the finished part is not looked at: about how many times the mean the highest stress is. */
const PEAK = 2;
/** No step allows or asks for more than about this share of stress: what the cells show of a thin member jumps from one design to the next. */
const AT_ONCE = 0.1;
/** The volume changes as the square root of the stress share, by so much at most in one step. */
const VOLUME_AT_ONCE = 0.05;
/**
 * By so much it shrinks even at the allowed stress, and the limits are as much lower that the stress ends there. Otherwise the run rested at the
 * first design that has just the allowed stress, where the limits ask for nothing, though another one could do with less.
 */
const ALWAYS = 0.01;

/** Of the design before. */
export interface StressesBefore {
  readonly volume: number;
  /** Of each load case how many times its mean the highest stress of the finished part was when it was last looked at; null where it did not carry the load. */
  readonly peaks: readonly (number | null)[];
}

export interface StressLimits {
  readonly limits: readonly Limit[];
  /** For the next design. */
  readonly volumeFraction: number;
  readonly peaks: StressesBefore['peaks'];
  /** Over all load cases; left out where a finished part does not carry its load. */
  readonly stress?: number;
}

/** A part that has come apart gets at least as much volume again as `before`. */
export function stressLimits({ loads, volume }: Pick<EvaluateResult, 'loads' | 'volume'>, allowed: number, before?: StressesBefore): StressLimits {
  const aimed = allowed * (1 - ALWAYS) ** 2;
  const highest: number[] = [];
  const peaks: (number | null)[] = [];
  const limits = loads.map(({ compliance, complianceDerivative, stress }, n): Limit => {
    if (!stress) throw new Error('the core returned no stress');
    const { mean, meanDerivative } = stress;
    const known = before?.peaks[n];
    const finished = stress.finished ?? (known === null ? 'not-carried' : (known ?? PEAK) * mean);
    // A part that does not carry the load needs material where that makes it stiffer.
    const isBroken = finished === 'not-carried';
    const value = isBroken ? 1 + AT_ONCE : 1 + AT_ONCE * Math.tanh((finished / aimed - 1) / AT_ONCE);
    peaks.push(isBroken ? null : mean > 0 ? finished / mean : PEAK);
    if (!isBroken) highest.push(finished);
    const [of, derivative] = isBroken ? [compliance, complianceDerivative] : [mean, meanDerivative];
    return { value, derivative: derivative.map((x) => (of > 0 ? (value * x) / of : 0)) };
  });
  const stress = highest.length === loads.length ? Math.max(...highest) : null;
  const follows = stress === null ? (1 + VOLUME_AT_ONCE) * Math.max(volume, before?.volume ?? 0) : volume * Math.min(Math.max((1 - ALWAYS) * Math.sqrt(stress / aimed), 1 - VOLUME_AT_ONCE), 1 + VOLUME_AT_ONCE);
  return { limits, volumeFraction: Math.min(follows, 1), peaks, ...(stress !== null && { stress }) };
}
