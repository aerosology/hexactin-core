/**
 * How fast a design swings, as one value that an optimizer can make small, and how that changes with the densities.
 *
 * Written from publications:
 * - the derivative of a natural frequency: R. T. Haftka, Z. Gürdal, "Elements of Structural Optimization", 3rd ed., Kluwer 1992 (section 7.3)
 * - less mass than stiffness where the density is low, or places that are nearly empty would swing by themselves: J. Du, N. Olhoff,
 *   "Topological design of freely vibrating continuum structures for maximum values of simple and multiple eigenfrequencies and frequency
 *   gaps", Struct. Multidiscip. Optim. 34 (2007), 91-110 (section 2.2)
 * - one value for several frequencies, which may be equal and change their order: the power mean, as for stresses in P. Duysinx, O. Sigmund,
 *   "New developments in handling stress constraints in optimal material distribution", AIAA-98-4906 (1998). A sum over equal ones
 *   does not depend on which of their movements stand for them, so it has a derivative where a single one has none.
 */
import type { GridSpec } from '../../../interface/protocol';
import { Masses, type Component } from './masses';
import type { Moved } from './displace';
import { aroundFilled, PartNodes } from './nodes';
import { Search, type Found, type Next } from './search';

/** So many of the slowest count. */
export const COUNTED = 4;
/** The mean takes their values to the power of 2 to this. The higher, the closer it is to the slowest one, and the less the others have a say. */
const SQUARINGS = 3;
/** Of a movement, for the value and the derivative; they are off by about the square and by this. More where one counts less. */
const EXACT = 0.03;
/**
 * So often, in designs, movements without symmetry are looked at beside the earlier ones. From one design to the next hardly any other comes to the front. The third, sixth
 * and so on are those that the optimizer compares with their finished part, whose search always looks at them.
 */
const AFRESH = 3;
/** With what every browser computes alike. */
const power = (x: number): number => Array.from({ length: SQUARINGS }).reduce<number>((y) => y * y, x);
const root = (x: number): number => Array.from({ length: SQUARINGS }).reduce<number>((y) => Math.sqrt(y), x);

/** Below this density the mass falls faster than the stiffness. */
const FAINT = 0.1;

/** Mass of a place with the density `rho`, as a share of the solid one, and its derivative: the density itself, and below `FAINT` a polynomial that goes on from it smoothly. */
export function massAt(rho: number): readonly [number, number] {
  if (rho >= FAINT) return [rho, 1];
  const x = Math.max(rho, 0) / FAINT;
  const x5 = x * x * x * x * x;
  return [FAINT * x5 * x * (6 - 5 * x), x5 * (36 - 35 * x)];
}

export interface PlacedDesign {
  readonly grid: GridSpec;
  /** Of the full part around each node. */
  readonly volumes: Float32Array;
  /** The share of the full part in each eighth of each cell. */
  readonly filled: Float32Array;
  /** Mass per volume. */
  readonly density: number;
  /** With the shares for all nodes of the grid. */
  readonly components: readonly Component[];
}

export interface Level {
  /** 1 / ω² of the slowest ones, the largest first. */
  readonly values: readonly number[];
  /** A mean of these that is at least as large as the largest. */
  readonly level: number;
  /** For `differentiate`: the derivative of the level. */
  readonly displacements: Float32Array<ArrayBuffer>[];
  readonly weights: readonly number[];
  readonly byDensity: Float32Array<ArrayBuffer>;
}

/** 1 / ω² of a finished part. */
export interface Slowest {
  readonly slowest: number;
}

export interface Asked {
  /** For all nodes of the grid. */
  readonly forces: Float32Array<ArrayBuffer>[];
}

export class DesignSearch {
  private readonly at: PartNodes;
  private readonly places: Float32Array;
  private readonly masses: Masses;
  /** Of the newest design, for the next one. */
  private slowest: readonly Float32Array[] = [];
  private search: Search | null = null;
  private count = 0;
  private densities = new Float32Array();
  /** Whether `search` is for a design and not for a finished part. */
  private isDesign = true;

  constructor(private readonly placed: PlacedDesign) {
    this.at = new PartNodes(aroundFilled(placed.filled, placed.grid.cells), placed.grid);
    this.places = this.at.places();
    this.masses = new Masses(new Float64Array(this.at.nodes.length), this.places, this.components(() => true));
  }

  /** At those of their nodes that `carry`: one in the void finds no hold. */
  private components(carry: (i: number) => boolean): Component[] {
    return this.placed.components.map((one) => ({ ...one, shares: this.at.own(one.shares, 1).map((share, i) => (carry(i) ? share : 0)) }));
  }

  /** The same for the finished part, of whose material `volumes` are around the nodes, beginning with what the newest design does. */
  finished(volumes: Float32Array): Asked | Level | Slowest {
    const own = this.at.own(volumes, 1);
    const masses = new Masses(Float64Array.from(own, (volume) => this.placed.density * volume), this.places, this.components((i) => (own[i] ?? 0) > 0));
    this.isDesign = false;
    this.search = new Search({ on: (u) => masses.on(u), least: 0 }, this.places, 1, { exact: EXACT, twice: false, from: this.slowest });
    return this.from(this.search.first());
  }

  /** `densities`: of all nodes. */
  first(densities: Float32Array): Asked | Level | Slowest {
    this.isDesign = true;
    this.densities = this.at.own(densities, 1);
    this.masses.set(Float64Array.from(this.densities, (rho, i) => this.fullMass(i) * massAt(rho)[0]));
    this.count++;
    this.search = new Search({ on: (u) => this.masses.on(u), least: 0 }, this.places, COUNTED, { exact: EXACT, twice: false, from: this.slowest, alone: this.slowest.length > 0 && this.count % AFRESH !== 0, weight: power });
    return this.from(this.search.first());
  }

  next({ moved, left }: Moved): Asked | Level | Slowest {
    if (!this.search) throw new Error('there is no design');
    return this.from(this.search.next({ moved: moved.map((u) => this.at.own(u)), left: left.map((f) => f && this.at.own(f)) }));
  }

  private fullMass(i: number): number {
    return this.placed.density * (this.placed.volumes[this.at.nodes[i] ?? -1] ?? 0);
  }

  private from(step: Next): Asked | Level | Slowest {
    if ('forces' in step) return { forces: step.forces.map((own) => this.at.whole(own)) };
    if (!step.done.length) throw new Error('the design has no natural frequency');
    if (!this.isDesign) return { slowest: step.done[0]?.value ?? NaN };
    this.slowest = step.done.map(({ shape }) => shape);
    return this.levelOf(step.done);
  }

  /** Each value μ = u · M u belongs to a movement with u · K u = 1, so that it changes by u · (dM - μ dK) u. */
  private levelOf(found: readonly Found[]): Level {
    const values = found.map(({ value }) => value);
    const largest = values[0] ?? NaN;
    // The powers of values as small as 1 / ω² would be 0.
    const sum = values.reduce((all, value) => all + power(value / largest), 0);
    const shares = values.map((value) => ((power(value / largest) / (value / largest)) * root(sum)) / sum);
    const byDensity = new Float32Array(this.at.nodes.length);
    byDensity.forEach((_, i) => {
      const [, slope] = massAt(this.densities[i] ?? NaN);
      const swings = found.reduce((all, { shape }, n) => all + (shares[n] ?? NaN) * ((shape[3 * i] ?? NaN) ** 2 + (shape[3 * i + 1] ?? NaN) ** 2 + (shape[3 * i + 2] ?? NaN) ** 2), 0);
      byDensity[i] = this.fullMass(i) * slope * swings;
    });
    return {
      values, level: largest * root(sum), displacements: found.map(({ shape }) => this.at.whole(shape)),
      weights: values.map((value, n) => -(shares[n] ?? NaN) * value), byDensity: this.at.whole(byDensity),
    };
  }
}
