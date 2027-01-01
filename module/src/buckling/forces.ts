/**
 * What the stress in a part does to it while it bends, cell by cell: a strut under pressure is pushed further aside the farther it has
 * moved. Where that is as strong as its stiffness, it buckles.
 *
 * Written from publications:
 * - the matrix of the stress: R. D. Cook et al., "Concepts and Applications of Finite Element Analysis", 4th ed., Wiley 2002, chapter 18
 * - displacements within a cell that let it bend: R. L. Taylor, P. J. Beresford, E. L. Wilson, "A non-conforming element for stress
 *   analysis", Int. J. Numer. Methods Eng. 10 (1976) 1211–1219
 */
import type { GridSpec } from '../../../interface/protocol';

/** Of a cell with a smaller share of material nothing is counted. */
const SLIVER = 0.01;
/** A part does not buckle any more where its mean strain would have to be a third. */
const CRUSHED = 3;
const GAUSS = 1 / Math.sqrt(3);
/** Entries of a symmetric matrix with a row for each corner. */
const PAIRS = 36;
const CORNERS = 8;

export interface Elastic {
  readonly young: number;
  readonly poisson: number;
}

/** On which side of the middle a corner and the Gauss point of the same number lie. */
const signOf = (corner: number, axis: number): number => ((corner >> axis) & 1 ? 1 : -1);

/** Derivatives along x, y and z of the shape function of each corner, one after the other, at each Gauss point. */
const slopes = (size: GridSpec['size']): Float64Array[] =>
  Array.from({ length: CORNERS }, (_, q) => Float64Array.from({ length: 3 * CORNERS }, (_, i) => {
    const [a, axis] = [Math.floor(i / 3), i % 3];
    return [0, 1, 2].reduce((product, d) => product * (d === axis ? signOf(a, d) / size[d as 0 | 1 | 2] : (1 + signOf(a, d) * signOf(q, d) * GAUSS) / 2), 1);
  }));

/** Lamé's constants. */
const lame = ({ young, poisson }: Elastic) => ({ lambda: (young * poisson) / ((1 + poisson) * (1 - 2 * poisson)), mu: young / (2 * (1 + poisson)) });

/** Into `to`: the derivatives (xx, xy, xz, yx, …) of the movement `u` of a cell with these corners, x, y, z for each of them. */
function derive(to: Float64Array, gradient: Float64Array, u: Float32Array, corners: Uint32Array, cell: number): void {
  to.fill(0);
  for (let a = 0; a < CORNERS; a++) {
    const node = 3 * (corners[CORNERS * cell + a] ?? 0);
    for (let c = 0; c < 3; c++) for (let k = 0; k < 3; k++) to[3 * c + k] = (to[3 * c + k] ?? 0) + (u[node + c] ?? 0) * (gradient[3 * a + k] ?? 0);
  }
}

/** Movements within a cell, 1 - ξ², 1 - η² and 1 - ζ² along each axis, with which it can bend. */
const WITHIN = 9;
const CORNER_VALUES = 3 * CORNERS;

/** For movements with x, y, z of each of the `nodes`, which are those of all cells with material. */
export class StressForces {
  /** Their numbers in the grid, in rising order. */
  readonly nodes: Uint32Array<ArrayBuffer>;
  /** Eight places in `nodes` for each cell with material, */
  private readonly corners: Uint32Array;
  /** and the shares of its eighths. */
  private readonly shares: Float32Array;
  private readonly matrices: Float32Array;
  private readonly gradients: readonly Float64Array[];
  /** Of a full cell. */
  private readonly rows: Float64Array;
  /** The share that all eighths of each cell have. */
  private readonly even: Float32Array;
  /** Their numbers in the grid. */
  private readonly cells: Uint32Array;
  private readonly counts: GridSpec['cells'];
  /** For `Search`. */
  readonly least: number;

  /** `filled`: the share of the part in each eighth of each cell. `moved`: x, y, z of each node of the grid under the load. */
  constructor(filled: Float32Array, moved: Float32Array, { cells: counts, size }: GridSpec, material: Elastic) {
    const [nx, ny, nz] = counts;
    const cells = Uint32Array.from([...Array(nx * ny * nz).keys()].filter((cell) => filled.subarray(CORNERS * cell, CORNERS * (cell + 1)).reduce((sum, x) => sum + x, 0) > CORNERS * SLIVER));
    const place = new Int32Array(moved.length / 3).fill(-1);
    const inGrid = new Uint32Array(CORNERS * cells.length);
    cells.forEach((cell, i) => {
      const [x, y, z] = [cell % nx, Math.floor(cell / nx) % ny, Math.floor(cell / (nx * ny))];
      for (let a = 0; a < CORNERS; a++) {
        const node = x + (a & 1) + (nx + 1) * (y + ((a >> 1) & 1) + (ny + 1) * (z + (a >> 2)));
        inGrid[CORNERS * i + a] = node;
        place[node] = 0;
      }
    });
    this.nodes = Uint32Array.from([...place.keys()].filter((node) => place[node] === 0));
    this.nodes.forEach((node, i) => { place[node] = i; });
    this.corners = inGrid.map((node) => place[node] ?? 0);
    this.shares = Float32Array.from({ length: CORNERS * cells.length }, (_, i) => filled[CORNERS * (cells[Math.floor(i / CORNERS)] ?? 0) + (i % CORNERS)] ?? 0);
    this.matrices = new Float32Array(PAIRS * cells.length);
    this.cells = cells;
    this.counts = counts;
    const gradients = slopes(size);
    this.gradients = gradients;
    const weight = (size[0] * size[1] * size[2]) / CORNERS;

    this.rows = excessRows(gradients, size, material);
    this.even = Float32Array.from(cells, (_, i) => this.shares.subarray(CORNERS * i, CORNERS * (i + 1)).reduce((least, x) => Math.min(least, x), 1));

    const { lambda, mu } = lame(material);
    const d = new Float64Array(9);
    let [squares, whole] = [0, 0];
    for (let i = 0; i < cells.length; i++) {
      for (const [q, g] of gradients.entries()) {
        const share = weight * (this.shares[CORNERS * i + q] ?? 0);
        derive(d, g, moved, inGrid, i);
        const [xx = 0, xy = 0, xz = 0, yx = 0, yy = 0, yz = 0, zx = 0, zy = 0, zz = 0] = d;
        squares += share * (xx * xx + yy * yy + zz * zz + ((xy + yx) ** 2 + (yz + zy) ** 2 + (zx + xz) ** 2) / 2);
        whole += share;
        const all = lambda * (xx + yy + zz);
        const [sx, sy, sz, txy, tyz, tzx] = [all + 2 * mu * xx, all + 2 * mu * yy, all + 2 * mu * zz, mu * (xy + yx), mu * (yz + zy), mu * (zx + xz)];
        for (let a = 0, at = PAIRS * i; a < CORNERS; a++) {
          const [gx = 0, gy = 0, gz = 0] = [g[3 * a], g[3 * a + 1], g[3 * a + 2]];
          // Pressure is negative, and pushes aside.
          const [fx, fy, fz] = [-share * (sx * gx + txy * gy + tzx * gz), -share * (txy * gx + sy * gy + tyz * gz), -share * (tzx * gx + tyz * gy + sz * gz)];
          for (let b = 0; b <= a; b++, at++) this.matrices[at] = (this.matrices[at] ?? 0) + fx * (g[3 * b] ?? 0) + fy * (g[3 * b + 1] ?? 0) + fz * (g[3 * b + 2] ?? 0);
        }
      }
    }
    this.least = whole ? CRUSHED * Math.sqrt(squares / whole) : 0;
  }

  /** The forces of the stress under the load on the part, moved by `u`. */
  on(u: Float32Array): Float32Array<ArrayBuffer> {
    const { corners, matrices } = this;
    const sum = new Float64Array(u.length);
    for (let i = 0; CORNERS * i < corners.length; i++) {
      for (let a = 0, at = PAIRS * i; a < CORNERS; a++) {
        const to = 3 * (corners[CORNERS * i + a] ?? 0);
        for (let b = 0; b <= a; b++, at++) {
          const [g, from] = [matrices[at] ?? 0, 3 * (corners[CORNERS * i + b] ?? 0)];
          for (let c = 0; c < 3; c++) sum[to + c] = (sum[to + c] ?? 0) + g * (u[from + c] ?? 0);
          if (a !== b) for (let c = 0; c < 3; c++) sum[from + c] = (sum[from + c] ?? 0) + g * (u[to + c] ?? 0);
        }
      }
    }
    return Float32Array.from(sum);
  }

  /**
   * The forces that the cells need too much when moved by `u`: their sides stay straight, so they are too stiff to bend, the more the
   * fewer lie across a strut. It is what movements within the cells would take away. Of a cell that is partly filled only the share that
   * all of it has counts: a thin layer in a cell bends stiffly enough only by this fault.
   */
  excessOn(u: Float32Array): Float32Array<ArrayBuffer> {
    const { corners, rows, even } = this;
    const sum = new Float64Array(u.length);
    const own = new Float64Array(CORNER_VALUES);
    const back = new Float64Array(CORNER_VALUES);
    for (let i = 0; i < even.length; i++) {
      const share = even[i] ?? 0;
      if (share === 0) continue;
      for (let k = 0; k < CORNER_VALUES; k++) own[k] = u[3 * (corners[CORNERS * i + Math.floor(k / 3)] ?? 0) + (k % 3)] ?? 0;
      back.fill(0);
      for (let row = 0; row < rows.length; row += CORNER_VALUES) {
        let x = 0;
        for (let k = 0; k < CORNER_VALUES; k++) x += (rows[row + k] ?? 0) * (own[k] ?? 0);
        for (let k = 0; k < CORNER_VALUES; k++) back[k] = (back[k] ?? 0) + share * x * (rows[row + k] ?? 0);
      }
      for (let k = 0; k < CORNER_VALUES; k++) {
        const to = 3 * (corners[CORNERS * i + Math.floor(k / 3)] ?? 0) + (k % 3);
        sum[to] = (sum[to] ?? 0) + (back[k] ?? 0);
      }
    }
    return Float32Array.from(sum);
  }

  /**
   * How much the material is deformed at each of the `nodes` when moved by `u`: the strain after von Mises, of the mean over the eighths of
   * cells around it. A strut that buckles gives way where this is largest, not where it moves most.
   */
  strainAt(u: Float32Array): Float32Array<ArrayBuffer> {
    const { corners, shares, gradients, nodes } = this;
    const sums = new Float64Array(6 * nodes.length);
    const around = new Float64Array(nodes.length);
    const d = new Float64Array(9);
    for (let i = 0; CORNERS * i < corners.length; i++) {
      for (const [q, g] of gradients.entries()) {
        const [share, node] = [shares[CORNERS * i + q] ?? 0, corners[CORNERS * i + q] ?? 0];
        derive(d, g, u, corners, i);
        const [xx = 0, xy = 0, xz = 0, yx = 0, yy = 0, yz = 0, zx = 0, zy = 0, zz = 0] = d;
        [xx, yy, zz, (xy + yx) / 2, (yz + zy) / 2, (zx + xz) / 2].forEach((e, k) => { sums[6 * node + k] = (sums[6 * node + k] ?? 0) + share * e; });
        around[node] = (around[node] ?? 0) + share;
      }
    }
    return Float32Array.from(around, (whole, node) => {
      const [xx = 0, yy = 0, zz = 0, xy = 0, yz = 0, zx = 0] = sums.subarray(6 * node, 6 * node + 6);
      const squares = ((xx - yy) ** 2 + (yy - zz) ** 2 + (zz - xx) ** 2) / 2 + 3 * (xy * xy + yz * yz + zx * zx);
      return whole > 0 ? (2 / 3) * Math.sqrt(squares) / whole : 0;
    });
  }

  /**
   * How many cells thick the part is where the stress works most on the movement `u`, that is where it buckles: the mean over these places.
   * Null where it ends on borders between cells, which are then exact.
   */
  thicknessAt(u: Float32Array): number | null {
    const { corners, matrices, cells, counts: [nx, ny, nz] } = this;
    const work = Float64Array.from(cells, (_, i) => {
      let sum = 0;
      for (let a = 0, at = PAIRS * i; a < CORNERS; a++) for (let b = 0; b <= a; b++, at++) for (let c = 0; c < 3; c++) {
        sum += (a === b ? 1 : 2) * (matrices[at] ?? 0) * (u[3 * (corners[CORNERS * i + a] ?? 0) + c] ?? 0) * (u[3 * (corners[CORNERS * i + b] ?? 0) + c] ?? 0);
      }
      return sum;
    });
    const most = work.reduce((x, y) => Math.max(x, y), 0);
    const share = new Float32Array(nx * ny * nz);
    cells.forEach((cell, i) => { share[cell] = this.shares.subarray(CORNERS * i, CORNERS * (i + 1)).reduce((sum, x) => sum + x, 0) / CORNERS; });
    const shareAt = (x: number, y: number, z: number) => (x < 0 || y < 0 || z < 0 || x >= nx || y >= ny || z >= nz ? 0 : (share[x + nx * (y + ny * z)] ?? 0));
    let [sum, all, cut] = [0, 0, 0];
    cells.forEach((cell, i) => {
      const weight = work[i] ?? 0;
      if (weight < 0.1 * most || most === 0) return;
      const at = [cell % nx, Math.floor(cell / nx) % ny, Math.floor(cell / (nx * ny))] as const;
      let [thinnest, isCut] = [Infinity, false];
      for (const [dx, dy, dz] of WAYS) {
        if (nz === 1 && dz !== 0) continue;
        let [through, whole] = [shareAt(...at), true];
        for (const way of [1, -1]) {
          let last = shareAt(...at);
          for (let n = way; ; n += way) {
            const next = shareAt(at[0] + n * dx, at[1] + n * dy, at[2] + n * dz);
            if (next === 0) break;
            through += next;
            last = next;
          }
          whole &&= last > WHOLE;
        }
        const thick = through * Math.hypot(dx, dy, dz);
        if (thick < thinnest) [thinnest, isCut] = [thick, !whole];
      }
      sum += weight * thinnest;
      all += weight;
      cut += isCut ? weight : 0;
    });
    return cut > 0.1 * all ? sum / all : null;
  }
}

/** Along the axes, and across them. */
const WAYS = [[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 0], [1, -1, 0], [1, 0, 1], [1, 0, -1], [0, 1, 1], [0, 1, -1], [1, 1, 1], [1, 1, -1], [1, -1, 1], [-1, 1, 1]] as const;
/** From this share on a cell counts as full. */
const WHOLE = 0.99;

/** For a full cell nine rows for its 24 displacements, whose squares add up to the energy (twice) it has too much. */
function excessRows(gradients: readonly Float64Array[], size: GridSpec['size'], material: Elastic): Float64Array {
  const { lambda, mu } = lame(material);
  const weight = (size[0] * size[1] * size[2]) / CORNERS;
  /** Of 1 - ξ² and so on at each Gauss point, along its axis. */
  const slope = Float64Array.from({ length: 3 * CORNERS }, (_, i) => ((-4 * GAUSS) / size[(i % 3) as 0 | 1 | 2]) * signOf(Math.floor(i / 3), i % 3));
  /** Row and column are a function and the axis it moves along. */
  const at = (function_: number, along: number) => 3 * function_ + along;
  const lower = new Float64Array(WITHIN * WITHIN);
  for (let m = 0; m < 3; m++) for (let n = 0; n < 3; n++) {
    let product = 0;
    for (let q = 0; q < CORNERS; q++) product += weight * (slope[3 * q + m] ?? 0) * (slope[3 * q + n] ?? 0);
    for (let a = 0; a < 3; a++) for (let b = 0; b < 3; b++) {
      // λ ∂a ∂b + μ (∂b ∂a + δab ∂·∂), where the function m has a derivative along m only
      const entry = (a === m && b === n ? lambda : 0) + (b === m && a === n ? mu : 0) + (a === b && m === n ? mu : 0);
      lower[WITHIN * at(m, a) + at(n, b)] = entry * product;
    }
  }
  decompose(lower);
  const rows = new Float64Array(WITHIN * CORNER_VALUES);
  const work = new Float64Array(WITHIN);
  for (let k = 0; k < CORNER_VALUES; k++) {
    const [corner, c] = [Math.floor(k / 3), k % 3];
    work.fill(0);
    for (const [q, g] of gradients.entries()) {
      for (let m = 0; m < 3; m++) for (let a = 0; a < 3; a++) {
        const [own, across] = [g[3 * corner + c] ?? 0, (c === a ? (g[3 * corner + m] ?? 0) : 0) + (c === m ? (g[3 * corner + a] ?? 0) : 0)];
        work[at(m, a)] = (work[at(m, a)] ?? 0) + weight * ((a === m ? lambda * own : 0) + mu * across) * (slope[3 * q + m] ?? 0);
      }
    }
    solve(lower, work);
    work.forEach((x, row) => { rows[CORNER_VALUES * row + k] = x; });
  }
  return rows;
}

/** A = L Lᵀ in place, after Cholesky. */
function decompose(a: Float64Array): void {
  for (let i = 0; i < WITHIN; i++) {
    for (let j = 0; j <= i; j++) {
      let left = a[WITHIN * i + j] ?? 0;
      for (let k = 0; k < j; k++) left -= (a[WITHIN * i + k] ?? 0) * (a[WITHIN * j + k] ?? 0);
      const pivot = a[WITHIN * j + j] ?? 0;
      a[WITHIN * i + j] = i === j ? Math.sqrt(left) : left / pivot;
    }
  }
}

/** L⁻¹ b in place. */
function solve(lower: Float64Array, b: Float64Array): void {
  for (let i = 0; i < WITHIN; i++) {
    let left = b[i] ?? 0;
    for (let k = 0; k < i; k++) left -= (lower[WITHIN * i + k] ?? 0) * (b[k] ?? 0);
    b[i] = left / (lower[WITHIN * i + i] ?? 0);
  }
}
