/** Writes a closed surface in OpenCascade's own text format: sewing its faces in the library takes over ten times as long. */
import { cross, minus, pointOf, type Body, type Point } from './result-mesh';
import type { Surface } from '../../interface/protocol';

/** Triangles that the core found to lie on a round bar, see `Bar` in `core/topo-geom/src/struts/bars.rs`. */
export interface Bar {
  readonly first: number;
  readonly sides: number;
}

/** The usual tolerance of OpenCascade, in mm. */
const TOLERANCE = '1e-07';
/** Of the curves of the ellipses on the cylinder: over a twelfth of a turn they leave them by less than 1e-8 of its radius. */
const DEGREE = 7;

const plus = (a: Point, b: Point, times = 1): Point => [a[0] + times * b[0], a[1] + times * b[1], a[2] + times * b[2]];
const words = (...all: Point[]) => all.map((p) => p.join(' ')).join(' ');
const unit = (a: Point): Point => {
  const length = Math.hypot(...a);
  return [a[0] / length, a[1] / length, a[2] / length];
};

/** Curves, surfaces and shapes refer to each other by numbers from 1 on; an edge that a face has the other way around is negative. */
class Brep {
  private readonly curves: string[] = [];
  /** On surfaces, in their two parameters */
  private readonly flatCurves: string[] = [];
  private readonly surfaces: string[] = [];
  private readonly edges: { readonly from: number; readonly to: number; readonly length: number; /** Its curve, and where it runs on the surfaces beside it */ on: string }[] = [];
  private readonly lines = new Map<number, number>();
  private readonly faces: { readonly surface: number; readonly sides: readonly number[] }[] = [];

  constructor(private readonly points: readonly Point[]) {}

  private readonly at = (p: number): Point => this.points[p] ?? [NaN, NaN, NaN];

  private straight(from: number, to: number): number {
    const way = minus(this.at(to), this.at(from));
    const length = Math.hypot(...way);
    const curve = this.curves.push(`1 ${words(this.at(from), unit(way))}`);
    return this.edges.push({ from, to, length, on: `1  ${String(curve)} 0 0 ${String(length)}` });
  }

  /** The straight edge between two points, the same for both faces beside it. */
  private line(a: number, b: number): number {
    const [from, to] = a < b ? [a, b] : [b, a];
    const key = from * this.points.length + to;
    let edge = this.lines.get(key);
    if (edge === undefined) {
      edge = this.straight(from, to);
      this.lines.set(key, edge);
    }
    return a < b ? edge : -edge;
  }

  private runs(edge: number, on: string): void {
    const found = this.edges[edge - 1];
    if (found) found.on += `\n${on}`;
  }

  flat(corners: readonly [number, number, number]): number {
    const [a, b, c] = corners;
    const x = unit(minus(this.at(b), this.at(a)));
    const normal = unit(cross(x, minus(this.at(c), this.at(a))));
    const surface = this.surfaces.push(`1 ${words(this.at(a), normal, x, cross(normal, x))}`);
    return this.faces.push({ surface, sides: [this.line(a, b), this.line(b, c), this.line(c, a)] });
  }

  /**
   * A cylinder between two rings of points. At each end flat faces lead from the straight sides between the points a little outward, until each meets
   * the cylinder in an arc of an ellipse, so that other flat faces can go on at the sides.
   */
  bar(low: readonly number[], high: readonly number[]): number[] {
    const count = low.length;
    const center = (ring: readonly number[]): Point => ring.reduce<Point>((sum, p) => plus(sum, this.at(p), 1 / count), [0, 0, 0]);
    const [from, to] = [center(low), center(high)];
    const way = unit(minus(to, from));
    const length = Math.hypot(...minus(to, from));
    const first = minus(this.at(low[0] ?? 0), from);
    const radius = Math.hypot(...first);
    const [x, y] = [unit(first), cross(way, unit(first))];
    const half = Math.PI / count;
    /** Along the axis for each step away from it: the arc reaches as far as the side is long. Steeper faces raise the stress at the side. */
    const slope = (2 * half) / (1 - Math.cos(half));
    /** On an ellipse: the angle around the cylinder, a whole turn in the middle of the side. Cuts fail where it is negative. */
    const [start, end] = [2 * Math.PI - half, 2 * Math.PI + half];
    const range = `${String(start)} ${String(end)}`;

    const cylinder = this.surfaces.push(`2 ${words(from, way, x, y)} ${String(radius)}`);
    const ends = ([[low, from, 0, 1], [high, to, length, -1]] as const).map(([ring, middle, height, inward]) => ring.map((p, k) => {
      const next = ring[(k + 1) % count] ?? p;
      const angle = (2 * k + 1) * half;
      const out = plus(plus([0, 0, 0], x, Math.cos(angle)), y, Math.sin(angle));
      const along = cross(way, out);
      const inPlane = plus(out, way, inward * slope);
      const axis = plus(middle, way, -inward * slope * radius * Math.cos(half));
      const ellipse = this.curves.push(`3 ${words(axis, unit(cross(inPlane, along)), unit(inPlane), along)} ${String(radius * Math.hypot(1, slope))} ${String(radius)}`);
      const poles = bump(half).map((rise, i) => `${String(angle + (2 * i / DEGREE - 1) * half)} ${String(height + inward * slope * radius * rise)}`).join(' ');
      const onCylinder = this.flatCurves.push(`7 0 0 ${String(DEGREE)} ${String(DEGREE + 1)} 2 ${poles}\n${String(start)} ${String(DEGREE + 1)}\n${String(end)} ${String(DEGREE + 1)}`);
      const arc = this.edges.push({ from: p, to: next, length: 2 * half * radius, on: `1  ${String(ellipse)} 0 ${range}\n2  ${String(onCylinder)} ${String(cylinder)} 0 ${range}` });
      const normal = unit(plus(out, way, -inward / slope));
      const surface = this.surfaces.push(`1 ${words(this.at(p), normal, along, cross(normal, along))}`);
      const side = this.line(p, next);
      return { arc, flat: this.faces.push({ surface, sides: inward > 0 ? [side, -arc] : [arc, -side] }) };
    }));
    const [lower = [], upper = []] = ends.map((end) => end.map(({ arc }) => arc));
    // Where the cylinder closes, its edge lies at both ends of the first parameter.
    const seam = this.straight(low[0] ?? 0, high[0] ?? 0);
    const [closing, opening] = [2 * Math.PI, 0].map((u) => this.flatCurves.push(`1 ${String(u)} 0 0 1`));
    this.runs(seam, `3  ${String(closing)} ${String(opening)}CN ${String(cylinder)} 0 0 ${String(length)}`);
    const round = this.faces.push({ surface: cylinder, sides: [...lower, seam, ...upper.map((e) => -e).reverse(), -seam] });
    return [round, ...ends.flat().map(({ flat }) => flat)];
  }

  /** `bodies`: the faces of each shell of each. */
  text(bodies: readonly (readonly (readonly number[])[])[]): string {
    const { points, edges, faces } = this;
    // Shapes are counted from the last one, which is 1.
    const [edge, wire, face] = [points.length, points.length + edges.length, points.length + edges.length + faces.length];
    const shell = face + faces.length;
    const shellCount = bodies.reduce((n, shells) => n + shells.length, 0);
    const total = shell + shellCount + bodies.length + 1;
    const shape = (number: number, forward = true) => `${forward ? '+' : '-'}${String(total - number)} 0`;
    const list = (numbers: readonly number[], from: number) => `${numbers.map((n) => shape(from + n)).join(' ')} *`;
    const out = ['DBRep_DrawableShape\n', 'CASCADE Topology V1, (c) Matra-Datavision', 'Locations 0', `Curve2ds ${String(this.flatCurves.length)}`];
    const append = (lines: readonly string[]) => {
      for (const line of lines) out.push(line);
    };
    append(this.flatCurves);
    out.push(`Curves ${String(this.curves.length)}`);
    append(this.curves);
    out.push('Polygon3D 0', 'PolygonOnTriangulations 0', `Surfaces ${String(this.surfaces.length)}`);
    append(this.surfaces);
    out.push('Triangulations 0', '', `TShapes ${String(total)}`);
    for (const p of points) out.push('Ve', TOLERANCE, words(p), '0 0', '', '0101101', '*');
    for (const { from, to, on } of edges) out.push('Ed', ` ${TOLERANCE} 1 1 0`, on, '0', '', '0101000', `${shape(from)} ${shape(to, false)} *`);
    for (const { sides } of faces) out.push('Wi', '', '0101100', `${sides.map((side) => shape(edge + Math.abs(side) - 1, side > 0)).join(' ')} *`);
    faces.forEach(({ surface }, f) => out.push('Fa', `0  ${TOLERANCE} ${String(surface)} 0`, '', '0101000', list([f], wire)));
    for (const shells of bodies) for (const shell of shells) out.push('Sh', '', '0101100', list(shell.map((f) => f - 1), face));
    let next = 0;
    for (const shells of bodies) out.push('So', '', '1100000', list(shells.map(() => next++), shell));
    out.push('Co', '', '1100000', list(bodies.map((_, b) => b), shell + shellCount), '', '+1 0 ');
    return out.join('\n');
  }
}

/** Poles of a curve that is cos t - cos `half` high from -`half` to `half`, exact at both ends up to the third derivative. */
function bump(half: number): number[] {
  const wide = 2 * half;
  const [first, second, third] = [wide * Math.sin(half), -(wide ** 2) * Math.cos(half), -(wide ** 3) * Math.sin(half)];
  const p1 = first / 7;
  const p2 = 2 * p1 + second / 42;
  const rising = [0, p1, p2, 3 * p2 - 3 * p1 + third / 210];
  return [...rising, ...rising.toReversed()];
}

/** Every triangle becomes a flat face, apart from those of `bars`. */
export function brepOf(surface: Surface, bodies: readonly Body[], bars: readonly Bar[] = []): string {
  const { points, triangles } = surface;
  const count = points.length / 3;
  const corner = (t: number, i: number) => triangles[3 * t + i] ?? 0;
  const brep = new Brep(Array.from({ length: count }, (_, p) => pointOf(surface, p)));
  const facesOf: number[][] = [];
  for (const { first, sides } of bars) {
    const ring = (corners: (k: number) => number) => Array.from({ length: sides }, (_, k) => corners(k));
    facesOf[first] = brep.bar(ring((k) => corner(first + 2 * k, 0)), ring((k) => corner(first + 2 * k + 1, 2)));
    for (let t = first + 1; t < first + 2 * sides; t++) facesOf[t] = [];
  }
  for (let t = 0; t < triangles.length / 3; t++) facesOf[t] ??= [brep.flat([corner(t, 0), corner(t, 1), corner(t, 2)])];
  return brep.text(bodies.map(({ shells }) => shells.map((shell) => shell.flatMap((t) => facesOf[t] ?? []))));
}
