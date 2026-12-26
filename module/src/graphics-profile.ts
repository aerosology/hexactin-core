/** A page that measures asks for `Profile` on this channel, once a run has ended. */
export const PROFILE = 'topo-graphics-profile';
/** Milliseconds of each step of one iteration, in its order, and how fast the card copies its own memory. */
export interface Profile {
  readonly steps: readonly (readonly [name: string, ms: number])[];
  readonly copyGBPerSecond: number;
}
