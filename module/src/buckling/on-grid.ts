/** `Search` for the nodes of a grid, of which only some are at the part. */
import type { GridSpec, HalfPart } from '../../../interface/protocol';
import { aroundPart } from '../vibration/around';
import type { Moved } from '../vibration/displace';
import { Half } from '../vibration/half';
import { farthestBy1, PartNodes } from '../vibration/nodes';
import { EXACT, Search, type Next } from '../vibration/search';
import { StressForces, type Elastic } from './forces';

export interface Placed {
  /** The whole one, of which this may be a half; all else is of the half. */
  readonly grid: GridSpec;
  readonly half: HalfPart;
  /** The share of the part in each eighth of each cell. */
  readonly filled: Float32Array;
  /** Under the load, which is kept beyond every plane: x, y, z of each node. */
  readonly displacement: Float32Array;
  readonly material: Elastic;
  readonly wanted: number;
}
export interface Question {
  /** For all nodes of the half. */
  readonly forces: Float32Array<ArrayBuffer>[];
  /** Factors that are exact enough already. */
  readonly found: number;
  readonly values: readonly number[];
}
export interface Buckling {
  /** 1 / `value`: the part buckles under so many times the load. */
  readonly value: number;
  /** x, y, z of each node of the whole grid; of the part the farthest one moves by 1. */
  readonly shape: Float32Array<ArrayBuffer>;
  /** At each node of the whole grid, how much the material is deformed then, relative to other nodes. */
  readonly strain: Float32Array<ArrayBuffer>;
  /** Of the place that buckles, in cells; null where it ends on the borders of cells. */
  readonly thickness: number | null;
}
export interface Answer {
  readonly done: readonly Buckling[];
  /** As in `Next`. */
  readonly open: number | null;
}

export class OnGrid {
  private readonly half: Half;
  private readonly part: StressForces;
  private readonly search: Search;
  private readonly at: PartNodes;

  constructor(private readonly placed: Placed) {
    const { grid, half, filled, displacement, material, wanted } = placed;
    this.half = new Half(grid, half);
    this.part = new StressForces(filled, displacement, this.half.grid, material);
    this.at = new PartNodes(this.part.nodes, this.half.grid);
    this.search = new Search(this.part, this.at.places(), wanted, { exact: EXACT, twice: true });
  }

  first(): Question | Answer {
    return this.onAll(this.search.first());
  }

  next({ moved, left, atLeast }: Moved & { readonly atLeast: number }): Question | Answer {
    return this.onAll(this.search.next({ moved: moved.map((u) => this.at.own(u)), left: left.map((f) => f && this.at.own(f)) }, atLeast));
  }

  private onAll(next: Next): Question | Answer {
    if ('forces' in next) return { ...next, forces: next.forces.map((own) => this.at.whole(own)) };
    const { done, open } = next;
    if (done.length === 0) return { done: [], open };
    const { part, at } = this.onWhole();
    return {
      done: done.map(({ value, shape: half }) => {
        const shape = farthestBy1(at.own(this.half.movement(this.at.whole(half))));
        const around = (values: Float32Array) => aroundPart(at.whole(values), at.nodes, this.half.whole.cells);
        return { value, shape: around(shape), strain: around(part.strainAt(shape)), thickness: part.thicknessAt(shape) };
      }),
      open,
    };
  }

  /** A strut on a plane is as thick, and as deformed there, as both of its sides together. */
  private onWhole(): { part: StressForces; at: PartNodes } {
    if (!this.half.beyond.some((side) => side)) return { part: this.part, at: this.at };
    const { grid, filled, displacement, material } = this.placed;
    const kept = new Half(grid, this.half.beyond.map((side) => side && 'kept') as unknown as HalfPart);
    const part = new StressForces(kept.eighths(filled), kept.movement(displacement), grid, material);
    return { part, at: new PartNodes(part.nodes, grid) };
  }
}
