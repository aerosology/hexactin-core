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
/** Of the curves that follow a circle: over an eighth of a turn they leave it by 2e-8 of its radius. */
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

  constructor(private readonly points: Point[], private readonly most: number) {}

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
    const key = from * this.most + to;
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
   * A cylinder between two rings of points. At each end narrow faces lead from the circle to the straight sides between the points, so that flat
   * faces can go on there.
   */
  bar(low: readonly number[], high: readonly number[]): number[] {
    const count = low.length;
    const center = (ring: readonly number[]): Point => ring.reduce<Point>((sum, p) => plus(sum, this.at(p), 1 / count), [0, 0, 0]);
    const [from, to] = [center(low), center(high)];
    const way = unit(minus(to, from));
    const length = Math.hypot(...minus(to, from));
    const out = minus(this.at(low[0] ?? 0), from);
    const radius = Math.hypot(...out);
    const angle = (2 * Math.PI) / count;
    const narrow = Math.min(Math.hypot(...minus(this.at(low[1] ?? 0), this.at(low[0] ?? 0))), length / 4);
    const round = length - 2 * narrow;
    const axes = words(way, unit(out), cross(way, unit(out)));
    const numbers = (start: number, end: number) => `${String(start)} ${String(end)}`;

    const cylinder = this.surfaces.push(`2 ${words(plus(from, way, narrow))} ${axes} ${String(radius)}`);
    /** The points on both circles, and their edges one after the other */
    const circles = ([[low, narrow], [high, -narrow]] as const).map(([ring, by], end) => {
      const points = ring.map((p) => this.points.push(plus(this.at(p), way, by)) - 1);
      const curve = this.curves.push(`2 ${words(plus(end ? to : from, way, by))} ${axes} ${String(radius)}`);
      const flat = this.flatCurves.push(`1 0 ${String(end * round)} 1 0`);
      const edges = points.map((p, k) => {
        const range = numbers(k * angle, (k + 1) * angle);
        const on = `1  ${String(curve)} 0 ${range}\n2  ${String(flat)} ${String(cylinder)} 0 ${range}`;
        return this.edges.push({ from: p, to: points[(k + 1) % count] ?? p, length: angle * radius, on });
      });
      return { points, edges };
    });
    const [lower, upper] = circles;
    if (!lower || !upper) return [];
    // Where the cylinder closes, its edge lies at both ends of the first parameter.
    const seam = this.straight(lower.points[0] ?? 0, upper.points[0] ?? 0);
    const [last, first] = [2 * Math.PI, 0].map((u) => this.flatCurves.push(`1 ${String(u)} 0 0 1`));
    this.runs(seam, `3  ${String(last)} ${String(first)}CN ${String(cylinder)} 0 0 ${String(round)}`);
    const faces = [this.faces.push({ surface: cylinder, sides: [...lower.edges, seam, ...upper.edges.map((e) => -e).reverse(), -seam] })];

    const left = this.flatCurves.push('1 0 0 0 1');
    const right = this.flatCurves.push(`1 ${String(angle)} 0 0 1`);
    for (const [ring, { points, edges }, isLow] of [[low, lower, true], [high, upper, false]] as const) {
      const middle = plus(isLow ? from : to, way, isLow ? narrow : -narrow);
      const beside = ring.map((p, k) => (isLow ? this.straight(p, points[k] ?? p) : this.straight(points[k] ?? p, p)));
      for (const [k, edge] of edges.entries()) {
        const l = (k + 1) % count;
        const [a, b] = [ring[k] ?? 0, ring[l] ?? 0];
        const arc = arcBetween(middle, way, this.at(points[k] ?? 0), this.at(points[l] ?? 0), angle);
        const straight = arc.map((_, i) => plus(this.at(a), minus(this.at(b), this.at(a)), i / DEGREE));
        const [below, above] = isLow ? [straight, arc] : [arc, straight];
        const poles = below.map((p, i) => words(p, above[i] ?? p)).join(' ');
        const surface = this.surfaces.push(`9 0 0 0 0 ${String(DEGREE)} 1 ${String(DEGREE + 1)} 2 2 2 ${poles}\n0 ${String(DEGREE + 1)}\n${String(angle)} ${String(DEGREE + 1)}\n0 2\n${String(narrow)} 2\n`);
        const [atStraight, atArc] = isLow ? [0, narrow] : [narrow, 0];
        const side = this.line(a, b);
        const { length = 0 } = this.edges[Math.abs(side) - 1] ?? {};
        const [start, end] = side > 0 ? [0, angle] : [angle, 0];
        const along = this.flatCurves.push(`7 0 0 1 2 2 ${numbers(start, atStraight)} ${numbers(end, atStraight)}\n0 2\n${String(length)} 2`);
        this.runs(Math.abs(side), `2  ${String(along)} ${String(surface)} 0 0 ${String(length)}`);
        const around = this.flatCurves.push(`1 ${numbers(-k * angle, atArc)} 1 0`);
        this.runs(edge, `2  ${String(around)} ${String(surface)} 0 ${numbers(k * angle, (k + 1) * angle)}`);
        const [before, after] = [beside[k] ?? 0, beside[l] ?? 0];
        for (const [line, flat] of [[before, left], [after, right]] as const) this.runs(line, `2  ${String(flat)} ${String(surface)} 0 0 ${String(narrow)}`);
        faces.push(this.faces.push({ surface, sides: isLow ? [side, after, -edge, -before] : [edge, after, -side, -before] }));
      }
    }
    return faces;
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

/** Poles of a curve that goes from `a` to `b` around an axis as evenly as the angle grows; exact at both ends up to the third derivative. */
function arcBetween(center: Point, way: Point, a: Point, b: Point, angle: number): Point[] {
  const half = (end: Point, turn: number): Point[] => {
    const out = minus(end, center);
    const along = cross(way, out);
    const scaled = (v: Point, by: number): Point => [by * v[0], by * v[1], by * v[2]];
    const [first, second, third] = [scaled(along, turn), scaled(out, -(turn ** 2)), scaled(along, -(turn ** 3))];
    const p1 = plus(end, first, 1 / 7);
    const p2 = plus(plus(plus(p1, p1), end, -1), second, 1 / 42);
    return [end, p1, p2, plus(plus(plus(end, p2, 3), p1, -3), third, 1 / 210)];
  };
  return [...half(a, angle), ...half(b, -angle).reverse()];
}

/** Every triangle becomes a flat face, apart from those of `bars`. */
export function brepOf(surface: Surface, bodies: readonly Body[], bars: readonly Bar[] = []): string {
  const { points, triangles } = surface;
  const count = points.length / 3;
  const corner = (t: number, i: number) => triangles[3 * t + i] ?? 0;
  const brep = new Brep(Array.from({ length: count }, (_, p) => pointOf(surface, p)), count + 2 * bars.reduce((sum, { sides }) => sum + sides, 0));
  const facesOf: number[][] = [];
  for (const { first, sides } of bars) {
    const ring = (corners: (k: number) => number) => Array.from({ length: sides }, (_, k) => corners(k));
    facesOf[first] = brep.bar(ring((k) => corner(first + 2 * k, 0)), ring((k) => corner(first + 2 * k + 1, 2)));
    for (let t = first + 1; t < first + 2 * sides; t++) facesOf[t] = [];
  }
  for (let t = 0; t < triangles.length / 3; t++) facesOf[t] ??= [brep.flat([corner(t, 0), corner(t, 1), corner(t, 2)])];
  return brep.text(bodies.map(({ shells }) => shells.map((shell) => shell.flatMap((t) => facesOf[t] ?? []))));
}
