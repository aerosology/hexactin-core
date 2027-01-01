import type { GridSpec } from '../../../interface/protocol';

/** Those of the nodes of a grid that are at the part: a list with three values for each of all, and one for each of these. */
export class PartNodes {
  /** `nodes`: their numbers in the grid, in rising order. */
  constructor(readonly nodes: Uint32Array<ArrayBuffer>, private readonly grid: GridSpec) {}

  /** x, y, z of each. */
  places(): Float32Array<ArrayBuffer> {
    const { cells: [nx, ny], size, origin } = this.grid;
    const places = new Float32Array(3 * this.nodes.length);
    this.nodes.forEach((node, i) => {
      const at = [node % (nx + 1), Math.floor(node / (nx + 1)) % (ny + 1), Math.floor(node / ((nx + 1) * (ny + 1)))];
      for (let d = 0; d < 3; d++) places[3 * i + d] = (origin[d] ?? 0) + (at[d] ?? 0) * (size[d] ?? 0);
    });
    return places;
  }

  /** `values`: so many for each node. */
  own(all: Float32Array, values = 3): Float32Array<ArrayBuffer> {
    const own = new Float32Array(values * this.nodes.length);
    this.nodes.forEach((node, i) => {
      for (let d = 0; d < values; d++) own[values * i + d] = all[values * node + d] ?? 0;
    });
    return own;
  }

  /** 0 for the others. One or more values for each node. */
  whole(own: Float32Array): Float32Array<ArrayBuffer> {
    const values = own.length / this.nodes.length;
    const all = new Float32Array(this.grid.cells.reduce((count, n) => count * (n + 1), values));
    this.nodes.forEach((node, i) => {
      for (let d = 0; d < values; d++) all[values * node + d] = own[values * i + d] ?? 0;
    });
    return all;
  }
}

/** The corners of all cells with material. Those outside of it have no mass, but what is left of the forces acts on them as well: without them the search does not come to an end. */
export function aroundFilled(filled: Float32Array, [nx, ny, nz]: GridSpec['cells']): Uint32Array<ArrayBuffer> {
  const [row, layer] = [nx + 1, (nx + 1) * (ny + 1)];
  const isAt = new Uint8Array(layer * (nz + 1));
  for (let cell = 0; cell < nx * ny * nz; cell++) {
    if (!filled.subarray(8 * cell, 8 * cell + 8).some((share) => share > 0)) continue;
    const first = (cell % nx) + row * (Math.floor(cell / nx) % ny) + layer * Math.floor(cell / (nx * ny));
    for (let corner = 0; corner < 8; corner++) isAt[first + (corner & 1) + row * ((corner >> 1) & 1) + layer * (corner >> 2)] = 1;
  }
  return Uint32Array.from([...isAt.keys()].filter((node) => isAt[node]));
}

/** A movement, always in the same of both directions: the farthest place moves up its longest axis, by 1 in all. */
export function farthestBy1(shape: Float32Array): Float32Array<ArrayBuffer> {
  let [farthest, way] = [0, 0];
  for (let i = 0; i < shape.length; i += 3) {
    const moved = Math.hypot(shape[i] ?? 0, shape[i + 1] ?? 0, shape[i + 2] ?? 0);
    if (moved > farthest) [farthest, way] = [moved, i];
  }
  const main = [0, 1, 2].map((c) => shape[way + c] ?? 0).reduce((most, x) => (Math.abs(x) > Math.abs(most) ? x : most), 0);
  const by = farthest ? Math.sign(main) / farthest : 0;
  return Float32Array.from(shape, (x) => x * by);
}
