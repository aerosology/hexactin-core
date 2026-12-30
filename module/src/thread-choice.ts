/** Which numbers of threads are tried, besides the first and the largest one. */
const LADDER = [1, 2, 3, 4, 6, 8, 10, 12, 16, 20, 24, 32, 48, 64];
/** Where the present number and another one take turns, so that a computer that slows down meanwhile treats both alike. */
const TURNS = ['present', 'other', 'other', 'present'] as const;
/** Shorter ones scatter too much. */
const LEAST_MS = 200;
/** More threads must save this share of the time; fewer ones are taken as soon as they are not slower. */
const WORTH = 0.03;
/** So many turns without a change until the neighbors are tried again: a warm computer may want another number than a cool one. */
const REST = 40;
/** So many turns with the number of the first look, before the neighbors are tried: a page that times a few iterations there needs one number. */
const FIRST_REST = 4;
/** One sample of the first look. What it gets wrong, the turns set right later. */
const LOOK_MS = 50;

/**
 * Looks for the number of threads that computes fastest while a job runs. Every number gives the same result, so nothing is computed
 * twice.
 */
export class ThreadChoice {
  /** The fastest so far. */
  threads: number;
  /** Differs from `threads` while another number is tried. */
  inUse: number;
  private readonly ladder: readonly number[];
  private up = true;
  private triedBoth = false;
  private turn = 0;
  private costs = { present: 0, other: 0 };
  private taken = { ms: 0, work: 0 };
  private rest = FIRST_REST;
  /**
   * The first look halves the number for as long as that is not slower, since the first number can be far too large and the turns take one
   * step at a time. Holds the cost of the best number so far; `Infinity` before the first sample, null once the look is over.
   */
  private look: number | null = Infinity;
  /** The first iteration also prepares the solver. */
  private begun = false;

  /** `setThreads` takes effect with the next work. */
  constructor(
    first: number,
    most: number,
    private readonly setThreads: (threads: number) => void,
  ) {
    this.threads = first;
    this.inUse = first;
    this.ladder = [...new Set([...LADDER.filter((n) => n < most), first, most])].sort((a, b) => a - b);
  }

  /** `work` in any unit that tells about how long it takes. */
  took(ms: number, work: number): void {
    if (!this.begun) {
      this.begun = true;
      return;
    }
    this.taken = { ms: this.taken.ms + ms, work: this.taken.work + work };
    if (this.taken.ms < (this.look === null ? LEAST_MS : LOOK_MS)) return;
    const cost = this.taken.ms / this.taken.work;
    this.taken = { ms: 0, work: 0 };
    if (this.look !== null) {
      this.lookFurther(cost, this.look);
      return;
    }
    if (this.rest > 0) {
      this.rest--;
      if (this.rest === 0) this.compare();
      return;
    }
    this.costs[TURNS[this.turn] ?? 'present'] += cost;
    this.turn++;
    if (this.turn < TURNS.length) this.use();
    else this.decide();
  }

  private lookFurther(cost: number, best: number): void {
    const half = this.ladder.findLast((n) => n <= this.inUse / 2);
    if (cost <= best) this.threads = this.inUse;
    if (cost <= best && half !== undefined) {
      this.look = cost;
      this.set(half);
    } else {
      this.look = null;
      this.set(this.threads);
    }
  }

  private get other(): number | undefined {
    return this.ladder[this.ladder.indexOf(this.threads) + (this.up ? 1 : -1)];
  }

  private set(threads: number): void {
    this.inUse = threads;
    this.setThreads(threads);
  }

  private use(): void {
    this.set(TURNS[this.turn] === 'other' ? (this.other ?? this.threads) : this.threads);
  }

  private compare(): void {
    this.turn = 0;
    this.costs = { present: 0, other: 0 };
    if (this.other === undefined) this.turnAround();
    else this.use();
  }

  private decide(): void {
    const { present, other } = this.costs;
    if (this.other !== undefined && other <= present * (this.up ? 1 - WORTH : 1)) {
      this.threads = this.other;
      this.triedBoth = true; // where it comes from is slower
      this.set(this.threads);
      this.compare();
    } else this.turnAround();
  }

  private turnAround(): void {
    this.up = !this.up;
    if (this.triedBoth) {
      this.triedBoth = false;
      this.rest = REST;
      this.set(this.threads);
    } else {
      this.triedBoth = true;
      this.compare();
    }
  }
}
