/** Keeps a design symmetric that is computed as a whole: what swings need not be symmetric where the part is. */
import type { GridSpec, Symmetry } from '../../../interface/protocol';

type Cell = [number, number, number];

/** Where a cell goes, in a grid that falls onto itself. */
function imageOf(symmetry: Symmetry, cells: GridSpec['cells'], cell: Cell): Cell {
  const [a, b] = ({ x: [0, 0], y: [1, 1], z: [2, 2], 'x=y': [0, 1], 'x=-y': [0, 1], 'y=z': [1, 2], 'y=-z': [1, 2], 'z=x': [2, 0], 'z=-x': [2, 0], 'turn-x': [1, 2], 'turn-y': [2, 0], 'turn-z': [0, 1] } as const)[symmetry];
  const image: Cell = [...cell];
  const beyond = (d: 0 | 1 | 2) => cells[d] - 1 - cell[d];
  if (a === b) image[a] = beyond(a);
  else if (symmetry.startsWith('turn')) [image[a], image[b]] = [beyond(b), cell[a]];
  else if (symmetry.includes('-')) [image[a], image[b]] = [beyond(b), beyond(a)];
  else [image[a], image[b]] = [cell[b], cell[a]];
  return image;
}

/** For each cell the lowest number among those that the `symmetry` makes alike. */
export function orbitsOf({ cells }: GridSpec, symmetry: readonly Symmetry[]): Uint32Array {
  const [nx, ny, nz] = cells;
  const orbits = Uint32Array.from({ length: nx * ny * nz }, (_, cell) => cell);
  const lowest = (cell: number): number => {
    let at = cell;
    for (let next = orbits[at] ?? at; next !== at; next = orbits[at] ?? at) at = next;
    return at;
  };
  for (const one of symmetry) {
    for (let cell = 0; cell < orbits.length; cell++) {
      const [i, j, k] = imageOf(one, cells, [cell % nx, Math.floor(cell / nx) % ny, Math.floor(cell / (nx * ny))]);
      const [own, other] = [lowest(cell), lowest(i + nx * (j + ny * k))];
      if (own !== other) orbits[Math.max(own, other)] = Math.min(own, other);
    }
  }
  return orbits.map((_, cell) => lowest(cell));
}

/** Gives alike cells the mean of their values. */
export function average(values: Float64Array, orbits: Uint32Array): void {
  const [sums, counts] = [new Float64Array(values.length), new Uint32Array(values.length)];
  orbits.forEach((orbit, cell) => {
    sums[orbit] = (sums[orbit] ?? 0) + (values[cell] ?? 0);
    counts[orbit] = (counts[orbit] ?? 0) + 1;
  });
  orbits.forEach((orbit, cell) => { values[cell] = (sums[orbit] ?? 0) / (counts[orbit] ?? 1); });
}
