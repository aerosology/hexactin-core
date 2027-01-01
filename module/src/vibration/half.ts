/** Half of a grid, or a quarter or an eighth, of which the rest is the image. For parts that are the same on both sides of the planes between. */
import type { Engine } from '../../../interface/client';
import type { AnalyzePartSpec, GridSpec, HalfPart, PlaceDensitySpec } from '../../../interface/protocol';

/** Densities further apart are not images of each other: those of one that is computed by half are equal, on a mesh of its own nearly so. */
const SAME = 1e-5;
const AXES = [0, 1, 2] as const;
const NAMES = ['x', 'y', 'z'] as const;

const countOf = (cells: GridSpec['cells']) => cells.map((n) => n + 1) as [number, number, number];

export class Half {
  /** Of the half alone. */
  readonly grid: GridSpec;

  /** `beyond`: what a movement of the half is on the other side of its planes. */
  constructor(readonly whole: GridSpec, readonly beyond: HalfPart) {
    this.grid = { ...whole, cells: whole.cells.map((n, d) => (beyond[d] ? n / 2 : n)) as [number, number, number] };
  }

  /** From one value for each node of the whole grid to those of the half. */
  own(values: Float32Array): Float32Array<ArrayBuffer> {
    const [nx, ny, nz] = countOf(this.grid.cells);
    const [ax, ay] = countOf(this.whole.cells);
    const own = new Float32Array(nx * ny * nz);
    for (let k = 0, n = 0; k < nz; k++) for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) own[n++] = values[i + ax * (j + ay * k)] ?? 0;
    return own;
  }

  /** Those of the whole grid, in rising order. */
  nodes(own: Uint32Array): Uint32Array<ArrayBuffer> {
    const isIn = new Uint8Array(countOf(this.grid.cells).reduce((product, n) => product * n, 1));
    for (const node of own) isIn[node] = 1;
    const all: number[] = [];
    this.unfold(countOf, (node, from) => { if (isIn[from]) all.push(node); });
    return Uint32Array.from(all);
  }

  /** x, y, z of each node, for the whole grid. */
  movement(own: Float32Array): Float32Array<ArrayBuffer> {
    const all = new Float32Array(countOf(this.whole.cells).reduce((product, n) => product * n, 3));
    this.unfold(countOf, (node, from, beyond) => {
      for (const c of AXES) all[3 * node + c] = this.sign(c, beyond) * (own[3 * from + c] ?? 0);
    });
    return all;
  }

  /** A value for each eighth of each cell, x first, for the whole grid. */
  eighths(own: Float32Array): Float32Array<ArrayBuffer> {
    const all = new Float32Array(this.whole.cells.reduce((product, n) => product * n, 8));
    this.unfold((cells) => cells, (cell, from, beyond) => {
      for (let q = 0; q < 8; q++) all[8 * cell + q] = own[8 * from + (q ^ beyond)] ?? 0;
    });
    return all;
  }

  /** Whether what moves along this axis moves the same way beyond every plane, so that it does not cancel out over the whole. */
  isTogether(axis: number): boolean {
    return AXES.every((d) => !this.beyond[d] || (d === axis) === (this.beyond[d] === 'reversed'));
  }

  /** Of a movement along `axis`, at a place `beyond` these planes: 1 for that normal to x, 2 to y and 4 to z. */
  private sign(axis: number, beyond: number): number {
    return AXES.reduce<number>((sign, d) => ((beyond >> d) & 1 && this.beyond[d] && (d === axis) !== (this.beyond[d] === 'reversed') ? -sign : sign), 1);
  }

  /** For each place of the whole, a node or a cell: its number, that of its image in the half, and the planes it lies beyond, as in `sign`. */
  private unfold(count: (cells: GridSpec['cells']) => readonly [number, number, number], visit: (place: number, from: number, beyond: number) => void): void {
    const [all, own] = [count(this.whole.cells), count(this.grid.cells)];
    const [nx, ny] = own;
    let place = 0;
    for (let k = 0; k < all[2]; k++) {
      const [z, pz] = k < own[2] ? [k, 0] : [all[2] - 1 - k, 4];
      for (let j = 0; j < all[1]; j++) {
        const [y, py] = j < ny ? [j, 0] : [all[1] - 1 - j, 2];
        const row = nx * (y + ny * z);
        for (let i = 0; i < all[0]; i++) visit(place++, row + (i < nx ? i : all[0] - 1 - i), py + pz + (i < nx ? 0 : 1));
      }
    }
  }
}

/** Whether the densities at the nodes are the same on both sides of the middle of `axis`, with a border between cells there. */
function isMirrored(density: Float32Array, cells: GridSpec['cells'], axis: 0 | 1 | 2): boolean {
  if (cells[axis] % 2 !== 0) return false;
  const count = countOf(cells);
  const step = [1, count[0], count[0] * count[1]][axis] ?? NaN;
  const row = step * count[axis];
  for (let first = 0; first < density.length; first += row) {
    for (let i = 0; 2 * i < cells[axis]; i++) {
      const [low, high] = [first + i * step, first + (cells[axis] - i) * step];
      for (let n = 0; n < step; n++) if (Math.abs((density[low + n] ?? NaN) - (density[high + n] ?? NaN)) > SAME) return false;
    }
  }
  return true;
}

type Part = Pick<AnalyzePartSpec, 'surface' | 'grid' | 'conditions' | 'loads'> & Pick<PlaceDensitySpec, 'density'>;

/**
 * What any movement of the part is the sum of, each in the smallest share of the part: beyond every plane that part, density, loads and supports share it is
 * kept in one and reversed in the other. The first is kept everywhere. Without such a plane it is the whole. `loadsAre`: whether a plane may also reverse the loads.
 */
export async function halvesOf(engine: Engine, { surface, grid, conditions, loads, density }: Part, loadsAre: 'any' | 'kept', signal: AbortSignal): Promise<readonly HalfPart[]> {
  const same = AXES.filter((axis) => isMirrored(density, grid.cells, axis));
  // What a bolt touches is only known for the whole part.
  if (same.length === 0 || conditions.some(({ type }) => type === 'bolt')) return [[null, null, null]];
  const { result: { found } } = await engine.run({ kind: 'find-symmetry', surface, conditions, ...(loads && { loads }) }, { signal });
  const planes = same.filter((axis) => found.some(({ symmetry, loaded, reversed }) => symmetry === NAMES[axis] && loaded && !(loadsAre === 'kept' && reversed)));
  return Array.from({ length: 2 ** planes.length }, (_, n) => AXES.map((axis) => {
    const place = planes.indexOf(axis);
    return place < 0 ? null : (n >> place) & 1 ? 'reversed' : 'kept';
  }) as unknown as HalfPart);
}
