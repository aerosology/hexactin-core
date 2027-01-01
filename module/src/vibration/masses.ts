/**
 * The masses that swing: those of the material at the nodes, and those of components that the part carries. A component is a point with a
 * mass that follows the nodes of its faces without stiffening them: it moves and turns with them as the rigid body does that fits their
 * movement best, each node weighted by its share of the faces.
 *
 * Written from R. D. Cook et al., "Concepts and Applications of Finite Element Analysis", 4th ed., Wiley 2002 (section 11.3, lumped masses),
 * and, for the fit, from the description of the element RBE3 in MSC Nastran, "Quick Reference Guide" (the forces on the component are spread
 * like those on a group of bolts). That the fit and the spreading are each other's transpose follows from the virtual work.
 */
import { eigen } from './eigen';

export interface Component {
  readonly mass: number;
  /** Its center of gravity, which may lie beside the part. */
  readonly at: readonly [number, number, number];
  /** Of each node; 0 for those that are not at its faces. */
  readonly shares: Float32Array;
}

type Vec3 = readonly [number, number, number];
const cross = ([a, b, c]: Vec3, [x, y, z]: Vec3): Vec3 => [b * z - c * y, c * x - a * z, a * y - b * x];

/** A direction in which the nodes spread less than this share of the farthest one does not say how the component turns about it. */
const IN_LINE = 1e-6;

class Carried {
  private readonly nodes: readonly number[];
  private readonly shares: readonly number[];
  /** From the middle of the nodes to each of them, and to the component. */
  private readonly arms: readonly Vec3[];
  private readonly out: Vec3;
  /** From a moment to a turn. */
  private readonly turning: readonly Vec3[];

  constructor(readonly mass: number, { at, shares }: Component, places: Float32Array) {
    this.nodes = [...shares.keys()].filter((node) => (shares[node] ?? 0) > 0);
    const all = this.nodes.reduce((sum, node) => sum + (shares[node] ?? 0), 0);
    if (!(all > 0)) throw new Error('a component is at no node of the part');
    this.shares = this.nodes.map((node) => (shares[node] ?? 0) / all);
    const placeOf = (node: number): Vec3 => [places[3 * node] ?? NaN, places[3 * node + 1] ?? NaN, places[3 * node + 2] ?? NaN];
    const middle = [0, 1, 2].map((c) => this.nodes.reduce((sum, node, i) => sum + (this.shares[i] ?? 0) * (placeOf(node)[c] ?? 0), 0));
    const from = ([x, y, z]: Vec3): Vec3 => [x - (middle[0] ?? 0), y - (middle[1] ?? 0), z - (middle[2] ?? 0)];
    this.arms = this.nodes.map((node) => from(placeOf(node)));
    this.out = from(at);
    const inertia = [0, 1, 2].map((a) => [0, 1, 2].map((b) => this.arms.reduce((sum, r, i) => {
      const length = r[0] * r[0] + r[1] * r[1] + r[2] * r[2];
      return sum + (this.shares[i] ?? 0) * ((a === b ? length : 0) - (r[a] ?? 0) * (r[b] ?? 0));
    }, 0)));
    const { values, vectors } = eigen(inertia);
    this.turning = [0, 1, 2].map((a) => [0, 1, 2].map((b) => values.reduce((sum, value, k) => (value > IN_LINE * (values[0] ?? 0) ? sum + ((vectors[k]?.[a] ?? 0) * (vectors[k]?.[b] ?? 0)) / value : sum), 0)) as unknown as Vec3);
  }

  private turned(moment: Vec3): Vec3 {
    return this.turning.map((row) => row[0] * moment[0] + row[1] * moment[1] + row[2] * moment[2]) as unknown as Vec3;
  }

  /** How the component moves with the nodes. */
  private movement(u: Float32Array): Vec3 {
    const [way, moment] = [[0, 0, 0], [0, 0, 0]] as [[number, number, number], [number, number, number]];
    this.nodes.forEach((node, i) => {
      const share = this.shares[i] ?? 0;
      const own: Vec3 = [u[3 * node] ?? 0, u[3 * node + 1] ?? 0, u[3 * node + 2] ?? 0];
      const about = cross(this.arms[i] ?? [0, 0, 0], own);
      for (const c of [0, 1, 2] as const) {
        way[c] += share * own[c];
        moment[c] += share * about[c];
      }
    });
    const swung = cross(this.turned(moment), this.out);
    return [way[0] + swung[0], way[1] + swung[1], way[2] + swung[2]];
  }

  /** Adds to `to` what a mass times a movement u of the nodes is for the component, spread on the nodes. */
  add(u: Float32Array, to: Float32Array): void {
    const [x, y, z] = this.movement(u);
    const force: Vec3 = [this.mass * x, this.mass * y, this.mass * z];
    const turn = this.turned(cross(this.out, force));
    this.nodes.forEach((node, i) => {
      const share = this.shares[i] ?? 0;
      const about = cross(turn, this.arms[i] ?? [0, 0, 0]);
      for (const c of [0, 1, 2] as const) to[3 * node + c] = (to[3 * node + c] ?? 0) + share * (force[c] + about[c]);
    });
  }
}

export class Masses {
  private readonly carried: readonly Carried[];
  /** Of the material alone. */
  private own: Float64Array;

  /** `own`: one per node. `places`: x, y, z of each. */
  constructor(own: Float64Array, places: Float32Array, components: readonly Component[] = []) {
    this.own = own;
    this.carried = components.filter(({ mass }) => mass > 0).map((one) => new Carried(one.mass, one, places));
  }

  /** Other material, with the same components. */
  set(own: Float64Array): void {
    this.own = own;
  }

  get total(): number {
    return this.own.reduce((sum, mass) => sum + mass, 0) + this.carried.reduce((sum, { mass }) => sum + mass, 0);
  }

  /** M u */
  on(u: Float32Array): Float32Array<ArrayBuffer> {
    const forces = Float32Array.from(u, (x, i) => x * (this.own[Math.floor(i / 3)] ?? 0));
    for (const one of this.carried) one.add(u, forces);
    return forces;
  }
}
