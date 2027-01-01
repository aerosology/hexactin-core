/** `Vibrations` for the nodes of a grid, of which only some are at the part. */
import type { GridSpec, HalfPart } from '../../../interface/protocol';
import { aroundPart } from './around';
import type { Moved } from './displace';
import { Half } from './half';
import { Vibrations, type Next, type Vibration } from './modes';
import { Masses, type Component } from './masses';
import { aroundFilled, PartNodes } from './nodes';

export interface Placed {
  /** The whole one, of which this may be a half; all else is of the half. */
  readonly grid: GridSpec;
  readonly half: HalfPart;
  /** Of the material around each node. */
  readonly volumes: Float32Array;
  /** The share of the part in each eighth of each cell. */
  readonly filled: Float32Array;
  /** Mass per volume. */
  readonly density: number;
  /** Only for a whole one. */
  readonly components: readonly Component[];
  readonly wanted: number;
}
export interface Question {
  /** For all nodes of the half. */
  readonly forces: Float32Array<ArrayBuffer>[];
  /** Vibrations that are exact enough already. */
  readonly found: number;
  readonly values: readonly number[];
}
export interface Answer {
  /** For all nodes of the whole grid: around the part they go on as its side moves, as its smooth surface lies beyond its nodes in places. */
  readonly vibrations: readonly Vibration[];
}

export class OnGrid {
  private readonly at: PartNodes;
  private readonly search: Vibrations;
  private readonly half: Half;

  constructor({ grid, half, volumes, filled, density, components, wanted }: Placed) {
    this.half = new Half(grid, half);
    this.at = new PartNodes(aroundFilled(filled, this.half.grid.cells), this.half.grid);
    const places = this.at.places();
    const own = Float64Array.from(this.at.nodes, (node) => density * (volumes[node] ?? 0));
    // What is left of a face carries the component; its nodes in the void find no hold.
    const masses = new Masses(own, places, components.map((one) => ({ ...one, shares: this.at.own(one.shares, 1).map((share, i) => (own[i] ? share : 0)) })));
    this.search = new Vibrations(masses, places, wanted);
  }

  first(): Question | Answer {
    return this.onAll(this.search.first());
  }

  next({ moved, left, atLeast }: Moved & { readonly atLeast: number }): Question | Answer {
    return this.onAll(this.search.next({ moved: moved.map((u) => this.at.own(u)), left: left.map((f) => f && this.at.own(f)) }, atLeast));
  }

  private onAll(next: Next): Question | Answer {
    if ('forces' in next) return { ...next, forces: next.forces.map((own) => this.at.whole(own)) };
    const nodes = this.half.nodes(this.at.nodes);
    return {
      vibrations: next.vibrations.map(({ value, shape, moving }) => ({
        value, shape: aroundPart(this.half.movement(this.at.whole(shape)), nodes, this.half.whole.cells),
        moving: moving.map((share, axis) => (this.half.isTogether(axis) ? share : 0)) as [number, number, number],
      })),
    };
  }
}
