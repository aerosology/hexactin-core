/** Writes closed surfaces in OpenCascade's own text format: sewing their faces in the library takes over ten times as long. */
import { cross, dot, minus, pointOf, type Body, type Point } from './result-mesh';
import type { Surface } from '../../interface/protocol';

/** Triangles that the core found to lie on a round bar, see `Bar` in `core/topo-geom/src/struts/bars.rs`. */
export interface Bar {
  readonly first: number;
  readonly sides: number;
}

/** A curved face with four sides: a B-spline that is not rational, with evenly spaced knots, clamped at the ends. */
export interface Patch {
  /** Poles along both parameters */
  readonly count: readonly [number, number];
  /** x, y, z of each, those along the second parameter side by side. The normal, across the first and the second parameter, looks outwards. */
  readonly poles: Float64Array;
  /**
   * Edges along the first parameter at the start of the second one, along the second at the end of the first, along the first at the end of the second, and along
   * the second at the start of the first, each by its number from 1 on. Negative: it runs against the parameter.
   */
  readonly sides: readonly [number, number, number, number];
}

/** A cylinder between two circles. */
export interface Tube {
  readonly ends: readonly [Point, Point];
  readonly radius: number;
  /** Edges around each, counterclockwise as seen from the other one, negative if they run the other way. They divide it at even steps of the angle. Empty: the end is closed by a flat face. */
  readonly rings: readonly [readonly number[], readonly number[]];
}

/** A closed curve around an axis in which smooth faces meet whose edges divide it at different places. */
export interface Meeting {
  /** On the axis */
  readonly center: Point;
  readonly way: Point;
  /** Edges of the faces on both sides, as at the ends of a tube that runs along `way` and has no length. */
  readonly rings: readonly [readonly number[], readonly number[]];
}

/** Closed bodies of smooth faces. Edges meet where the coordinates of their ends are the same. */
export interface SmoothBodies {
  /** Of all curves and faces. There are as many spans as there are more poles than that. */
  readonly degree: number;
  /** The poles of each edge */
  readonly edges: readonly Float64Array[];
  readonly patches: readonly Patch[];
  readonly tubes: readonly Tube[];
  readonly meetings?: readonly Meeting[];
}

/** The usual tolerance of OpenCascade, in mm. */
const TOLERANCE = 1e-7;
/** Of the curves of the ellipses on the cylinder: over a twelfth of a turn they leave them by less than 1e-8 of its radius. */
const DEGREE = 7;
/** Corners on both sides of a closed curve that are closer to each other are one, as an angle. */
const SAME = 1e-4;

const plus = (a: Point, b: Point, times = 1): Point => [a[0] + times * b[0], a[1] + times * b[1], a[2] + times * b[2]];
const words = (...all: Point[]) => all.map((p) => p.join(' ')).join(' ');
const unit = (a: Point): Point => {
  const length = Math.hypot(...a);
  return [a[0] / length, a[1] / length, a[2] / length];
};

const TURN = 2 * Math.PI;
const pole = (poles: Float64Array, k: number): Point => [poles[3 * k] ?? NaN, poles[3 * k + 1] ?? NaN, poles[3 * k + 2] ?? NaN];

/** Knots from 0 to 1 with how often each counts */
function knotsOf(poles: number, degree: number): string {
  const spans = poles - degree;
  return Array.from({ length: spans + 1 }, (_, k) => `${String(k / spans)} ${String(k % spans === 0 ? degree + 1 : 1)}`).join('\n');
}

/** A place on such a curve, by de Boor */
function curveAt(poles: Float64Array, degree: number, t: number): Point {
  const spans = poles.length / 3 - degree;
  const span = Math.min(Math.floor(t * spans), spans - 1);
  const knot = (k: number) => Math.min(Math.max(k - degree, 0), spans) / spans;
  const nowhere: Point = [NaN, NaN, NaN];
  const at = Array.from({ length: degree + 1 }, (_, k) => pole(poles, span + k));
  for (let level = 1; level <= degree; level++) {
    for (let k = degree; k >= level; k--) {
      const [low, high] = [knot(span + k), knot(span + k + 1 + degree - level)];
      const share = (t - low) / (high - low);
      const before = at[k - 1] ?? nowhere;
      at[k] = plus(before, minus(at[k] ?? nowhere, before), share);
    }
  }
  return at[degree] ?? nowhere;
}

/** Any direction across another one */
function across(way: Point): Point {
  const steepest = way.map(Math.abs);
  const any: Point = Math.min(...steepest) === steepest[0] ? [1, 0, 0] : Math.min(...steepest) === steepest[1] ? [0, 1, 0] : [0, 0, 1];
  return unit(cross(way, any));
}

/** From 0 to a whole turn, counterclockwise around `way` from `x` on */
function angleOf(p: Point, center: Point, way: Point, x: Point): number {
  const beside = minus(p, center);
  const angle = Math.atan2(dot(beside, cross(way, x)), dot(beside, x));
  return angle < 0 ? angle + TURN : angle;
}

/** An edge in a ring around an axis. `low`, `high`: its ends, counterclockwise. `at`: its parameter so far behind the first one, as an angle */
interface Arc {
  readonly edge: number;
  readonly poles: Float64Array;
  readonly low: Point;
  readonly high: Point;
  readonly start: number;
  readonly size: number;
  readonly at: (angle: number) => number;
}

/** Curves, surfaces and shapes refer to each other by numbers from 1 on; an edge that a face has the other way around is negative. */
class Brep {
  private readonly curves: string[] = [];
  /** On surfaces, in their two parameters */
  private readonly flatCurves: string[] = [];
  private readonly surfaces: string[] = [];
  private readonly edges: { readonly from: number; readonly to: number; /** Its curve, and where it runs on the surfaces beside it */ on: string; /** How far it may be from them */ readonly off: number }[] = [];
  /** How far edges may end from a point, where that is more than usual */
  private readonly around = new Map<number, number>();
  private readonly lines = new Map<number, number>();
  private readonly faces: { readonly surface: number; readonly sides: readonly number[] }[] = [];

  constructor(private readonly points: Point[]) {}

  private readonly at = (p: number): Point => this.points[p] ?? [NaN, NaN, NaN];

  private edge(from: number, to: number, on: string, off = TOLERANCE): number {
    if (off > TOLERANCE) for (const p of [from, to]) this.around.set(p, Math.max(off, this.around.get(p) ?? 0));
    return this.edges.push({ from, to, on, off });
  }

  /** `on`: where it runs on a surface that is not flat. */
  private straight(from: number, to: number, on = ''): number {
    const way = minus(this.at(to), this.at(from));
    const length = Math.hypot(...way);
    const curve = this.curves.push(`1 ${words(this.at(from), unit(way))}`);
    return this.edge(from, to, `1  ${String(curve)} 0 0 ${String(length)}${on}`);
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
      const arc = this.edge(p, next, `1  ${String(ellipse)} 0 ${range}\n2  ${String(onCylinder)} ${String(cylinder)} 0 ${range}`);
      const normal = unit(plus(out, way, -inward / slope));
      const surface = this.surfaces.push(`1 ${words(this.at(p), normal, along, cross(normal, along))}`);
      const side = this.line(p, next);
      return { arc, flat: this.faces.push({ surface, sides: inward > 0 ? [side, -arc] : [arc, -side] }) };
    }));
    const [lower = [], upper = []] = ends.map((end) => end.map(({ arc }) => arc));
    // Where the cylinder closes, its edge lies at both ends of the first parameter.
    const [closing, opening] = [2 * Math.PI, 0].map((u) => this.flatCurves.push(`1 ${String(u)} 0 0 1`));
    const seam = this.straight(low[0] ?? 0, high[0] ?? 0, `\n3  ${String(closing)} ${String(opening)}CN ${String(cylinder)} 0 0 ${String(length)}`);
    const round = this.faces.push({ surface: cylinder, sides: [...lower, seam, ...upper.map((e) => -e).reverse(), -seam] });
    return [round, ...ends.flat().map(({ flat }) => flat)];
  }

  /** All faces of smooth bodies, and for each body its own */
  smooth({ degree, edges, patches, tubes, meetings = [] }: SmoothBodies): number[][] {
    const numbers = new Map<string, number>();
    const pointAt = (p: Point): number => {
      const key = p.join(' ');
      let number = numbers.get(key);
      if (number === undefined) {
        number = this.points.push(p) - 1;
        numbers.set(key, number);
      }
      return number;
    };
    /** What each edge became, in its own direction: a curve, or parts of a circle. `from`, `to`: of its parameter, `ends`: of the curve that was written */
    const written: { readonly edge: number; readonly from: number; readonly to: number; readonly ends: string }[][] = [];
    /** `end`: on the second circle the edges run clockwise around the axis. */
    const arcOf = (side: number, end: number, center: Point, way: Point, x: Point): Arc => {
      const poles = edges[Math.abs(side) - 1] ?? new Float64Array();
      const isRising = side > 0 === (end === 0);
      const [a, b] = [pole(poles, 0), pole(poles, poles.length / 3 - 1)];
      const [low, high] = isRising ? [a, b] : [b, a];
      const start = angleOf(low, center, way, x);
      const size = (angleOf(high, center, way, x) - start + TURN) % TURN;
      return { edge: Math.abs(side) - 1, poles, low, high, start, size, at: (angle) => (isRising ? angle : size - angle) / size };
    };
    // Faces that share an edge belong to one body.
    const groups = edges.map((_, e) => e);
    const root = (e: number): number => {
      let at = e;
      while (groups[at] !== at) {
        groups[at] = groups[groups[at] ?? 0] ?? 0;
        at = groups[at] ?? 0;
      }
      return at;
    };
    const join = (all: readonly number[]) => {
      for (const side of all) groups[root(Math.abs(side) - 1)] = root(Math.abs(all[0] ?? 1) - 1);
    };

    const made: { readonly face: number; readonly edge: number }[] = [];
    for (const { ends, radius, rings } of tubes) {
      const axis = minus(ends[1], ends[0]);
      const [way, length] = [unit(axis), Math.hypot(...axis)];
      // The cylinder closes where it is the farthest from all corners.
      const first = across(way);
      const corners = rings.flat().map((side) => angleOf(pole(edges[Math.abs(side) - 1] ?? new Float64Array(), 0), ends[0], way, first)).sort((a, b) => a - b);
      const gaps = corners.map((angle, k) => ({ angle, wide: (corners[k + 1] ?? (corners[0] ?? 0) + TURN) - angle }));
      const { angle, wide } = gaps.reduce((a, b) => (b.wide > a.wide ? b : a), { angle: 0, wide: 0 });
      const closing = angle + wide / 2;
      const x = unit(plus(plus([0, 0, 0], first, Math.cos(closing)), cross(way, first), Math.sin(closing)));
      const y = cross(way, x);
      const cylinder = this.surfaces.push(`2 ${words(ends[0], way, x, y)} ${String(radius)}`);
      const seamPoints = ends.map((end) => pointAt(plus(end, x, radius)));
      const faces: number[] = [];
      const around = rings.map((ring, end) => {
        const [center, height, seam] = [ends[end] ?? ends[0], end * length, seamPoints[end] ?? 0];
        const circle = this.curves.push(`2 ${words(center, way, x, y)} ${String(radius)}`);
        const onCylinder = this.flatCurves.push(`1 0 ${String(height)} 1 0`);
        const arc = (from: number, to: number, start: number, stop: number, off: number) => {
          const range = `${String(start)} ${String(stop)}`;
          return { edge: this.edge(from, to, `1  ${String(circle)} 0 ${range}\n2  ${String(onCylinder)} ${String(cylinder)} 0 ${range}`, off), ends: range };
        };
        if (ring.length === 0) {
          const { edge } = arc(seam, seam, 0, TURN, TOLERANCE);
          const out = end === 0 ? plus([0, 0, 0], way, -1) : way;
          const surface = this.surfaces.push(`1 ${words(center, out, x, cross(out, x))}`);
          faces.push(this.faces.push({ surface, sides: [end === 0 ? -edge : edge] }));
          return [edge];
        }
        const arcs = ring.flatMap((side) => {
          const { edge, poles, low, high, start, size, at } = arcOf(side, end, center, way, x);
          const stop = start + size;
          const isOff = Array.from({ length: 48 }, (_, k) => {
            const angle = ((k + 0.5) / 48) * size;
            const on = plus(plus(center, x, radius * Math.cos(start + angle)), y, radius * Math.sin(start + angle));
            return Math.hypot(...minus(curveAt(poles, degree, at(angle)), on));
          });
          const off = Math.max(TOLERANCE, 2 * Math.max(...isOff));
          const [from, to] = [at(0), at(size)];
          const own = stop > TURN
            ? [{ ...arc(pointAt(low), seam, start, TURN, off), from, to: at(TURN - start), angle: start },
              { ...arc(seam, pointAt(high), 0, stop - TURN, off), from: at(TURN - start), to, angle: 0 }]
            : [{ ...arc(pointAt(low), pointAt(high), start, stop, off), from, to, angle: start }];
          written[edge] = from < to ? own : own.toReversed();
          return own;
        });
        return arcs.sort((a, b) => a.angle - b.angle).map(({ edge }) => edge);
      });
      const [lower = [], upper = []] = around;
      const [closed, open] = [TURN, 0].map((u) => this.flatCurves.push(`1 ${String(u)} 0 0 1`));
      const seam = this.straight(seamPoints[0] ?? 0, seamPoints[1] ?? 0, `\n3  ${String(closed)} ${String(open)}CN ${String(cylinder)} 0 0 ${String(length)}`);
      faces.push(this.faces.push({ surface: cylinder, sides: [...lower, seam, ...upper.map((e) => -e).reverse(), -seam] }));
      const all = rings.flat();
      join(all);
      made.push(...faces.map((face) => ({ face, edge: Math.abs(all[0] ?? 1) - 1 })));
    }

    const curveOf = (poles: Float64Array): number => {
      const count = poles.length / 3;
      return this.curves.push(`7 0 0 ${String(degree)} ${String(count)} ${String(count - degree + 1)} ${poles.join(' ')}\n${knotsOf(count, degree)}`);
    };
    for (const { center, way, rings } of meetings) {
      const x = across(way);
      const [first, second] = rings.map((ring, end) => ring.map((side) => arcOf(side, end, center, way, x)));
      if (!first?.length || !second?.length) continue;
      // Both sides are divided at the corners of both.
      const corners: { readonly angle: number; readonly point: number }[] = [];
      for (const { start: angle, low } of [...first, ...second]) {
        const same = corners.find((corner) => Math.abs((corner.angle - angle + 1.5 * TURN) % TURN - TURN / 2) < SAME);
        if (!same) corners.push({ angle, point: pointAt(low) });
        else if (!numbers.has(low.join(' '))) {
          const off = Math.hypot(...minus(low, this.at(same.point)));
          this.around.set(same.point, Math.max(2 * off, TOLERANCE, this.around.get(same.point) ?? 0));
          numbers.set(low.join(' '), same.point);
        }
      }
      corners.sort((a, b) => a.angle - b.angle);
      const curves = new Map(first.map((arc) => [arc, curveOf(arc.poles)]));
      corners.forEach((low, k) => {
        const high = corners[(k + 1) % corners.length] ?? low;
        const size = (high.angle - low.angle + TURN) % TURN;
        const middle = low.angle + size / 2;
        const [one, other] = [first, second].map((ring) => {
          const arc = ring.find(({ start, size }) => (middle - start + TURN) % TURN < size);
          if (!arc) return null;
          const at = (middle - arc.start + TURN) % TURN;
          const [from = NaN, to = NaN] = [at - size / 2, at + size / 2].map((angle) => arc.at(angle < SAME ? 0 : angle > arc.size - SAME ? arc.size : angle));
          return { arc, from, to };
        });
        if (!one || !other) throw new Error('the faces do not meet all around');
        const place = ({ arc: { poles }, from, to }: typeof one, share: number) => curveAt(poles, degree, from + share * (to - from));
        const off = Math.max(...Array.from({ length: 48 }, (_, n) => Math.hypot(...minus(place(one, (n + 0.5) / 48), place(other, (n + 0.5) / 48)))));
        // The edge runs as the curve of the first side does.
        const isRising = one.from < one.to;
        const [start, stop] = isRising ? [one.from, one.to] : [one.to, one.from];
        const ends = `${String(start)} ${String(stop)}`;
        const edge = this.edge(...(isRising ? [low.point, high.point] as const : [high.point, low.point] as const), `1  ${String(curves.get(one.arc))} 0 ${ends}`, Math.max(TOLERANCE, 2 * off));
        (written[one.arc.edge] ??= []).push({ edge, from: start, to: stop, ends });
        (written[other.arc.edge] ??= []).push({ edge, from: isRising ? other.from : other.to, to: isRising ? other.to : other.from, ends });
      });
      for (const { edge } of [...first, ...second]) written[edge]?.sort((a, b) => a.from + a.to - b.from - b.to);
      join(rings.flat());
    }

    edges.forEach((poles, e) => {
      if (written[e]) return;
      const count = poles.length / 3;
      const curve = curveOf(poles);
      written[e] = [{ edge: this.edge(pointAt(pole(poles, 0)), pointAt(pole(poles, count - 1)), `1  ${String(curve)} 0 0 1`), from: 0, to: 1, ends: '0 1' }];
    });
    for (const { count: [m, n], poles, sides } of patches) {
      const surface = this.surfaces.push(`9 0 0 0 0 ${[degree, degree, m, n, m - degree + 1, n - degree + 1].join(' ')} ${poles.join(' ')}\n${knotsOf(m, degree)}\n${knotsOf(n, degree)}`);
      const wire = sides.map((side, k) => {
        const own = (written[Math.abs(side) - 1] ?? []).map(({ edge, from, to, ends }) => {
          const [low = '', high = ''] = [from, to].map((t) => {
            const at = String(side > 0 ? t : 1 - t);
            return k === 0 ? `${at} 0` : k === 1 ? `1 ${at}` : k === 2 ? `${at} 1` : `0 ${at}`;
          });
          const [start = '', stop = ''] = ends.split(' ');
          const line = this.flatCurves.push(`7 0 0 1 2 2 ${low} ${high}\n${start} 2\n${stop} 2`);
          const to3d = this.edges[edge - 1];
          if (to3d) to3d.on += `\n2  ${String(line)} ${String(surface)} 0 ${ends}`;
          // Whether the curve runs along the parameter of the edge, that along the one of the side, and that around the face
          return from < to === side > 0 === k < 2 ? edge : -edge;
        });
        return (side > 0) === (k < 2) ? own : own.toReversed();
      });
      join(sides);
      made.push({ face: this.faces.push({ surface, sides: wire.flat() }), edge: Math.abs(sides[0]) - 1 });
    }
    const bodies = new Map<number, number[]>();
    for (const { face, edge } of made) {
      const own = bodies.get(root(edge));
      if (own) own.push(face);
      else bodies.set(root(edge), [face]);
    }
    return [...bodies.values()];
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
    points.forEach((p, n) => out.push('Ve', String(this.around.get(n) ?? TOLERANCE), words(p), '0 0', '', '0101101', '*'));
    for (const { from, to, on, off } of edges) out.push('Ed', ` ${String(off)} 1 1 0`, on, '0', '', '0101000', `${shape(from)} ${shape(to, false)} *`);
    for (const { sides } of faces) out.push('Wi', '', '0101100', `${sides.map((side) => shape(edge + Math.abs(side) - 1, side > 0)).join(' ')} *`);
    faces.forEach(({ surface }, f) => out.push('Fa', `0  ${String(TOLERANCE)} ${String(surface)} 0`, '', '0101000', list([f], wire)));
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

export function brepOfSmooth(bodies: SmoothBodies): string {
  const brep = new Brep([]);
  return brep.text(brep.smooth(bodies).map((faces) => [faces]));
}
