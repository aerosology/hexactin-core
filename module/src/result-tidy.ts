/** Makes a closed surface that stays closed in a file, where points too close to tell apart fall together. */
import type { Surface } from '../../interface/protocol';
import { compact, cornersOf, cross, dot, minus, pointOf, type Point } from './result-mesh';

/**
 * Share of the diagonal; points closer than a quarter of it become one. Four times the raster of `core/topo-geom/src/weld.rs`.
 */
const RASTER = 4e-6;
/** How far edges in one place are moved apart. */
const APART = 1e-5;

const NOWHERE: Point = [NaN, NaN, NaN];
const times = (a: Point, by: number): Point => [a[0] * by, a[1] * by, a[2] * by];
const plus = (a: Point, b: Point): Point => [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
const unit = (a: Point): Point => times(a, 1 / (Math.sqrt(dot(a, a)) || 1));

function placesOf(points: readonly Point[]): { readonly placeOf: Uint32Array; readonly diagonal: number } {
  const min: [number, number, number] = [Infinity, Infinity, Infinity];
  const max: [number, number, number] = [-Infinity, -Infinity, -Infinity];
  for (const p of points) {
    for (const d of [0, 1, 2] as const) {
      min[d] = Math.min(min[d], p[d]);
      max[d] = Math.max(max[d], p[d]);
    }
  }
  const extent = minus(max, min);
  const diagonal = Math.sqrt(dot(extent, extent));
  const raster = RASTER * diagonal;
  const [ny, nz] = [Math.ceil(extent[1] / raster) + 2, Math.ceil(extent[2] / raster) + 2];
  const placeOf = Uint32Array.from(points, (_, p) => p);
  const root = (p: number): number => {
    let at = p;
    while (placeOf[at] !== at) {
      placeOf[at] = placeOf[placeOf[at] ?? at] ?? at;
      at = placeOf[at] ?? at;
    }
    return at;
  };
  // Close points are separated by at most one of the four rasters along each axis, so in one of them they share a cell.
  for (const shift of [0, 0.25, 0.5, 0.75]) {
    const cells = new Map<number, number>();
    points.forEach((p, i) => {
      const [x, y, z] = [0, 1, 2].map((d) => Math.floor(((p[d] ?? NaN) - (min[d] ?? NaN)) / raster + shift)) as [number, number, number];
      const cell = (x * ny + y) * nz + z;
      const [a, b] = [root(i), root(cells.get(cell) ?? i)];
      placeOf[Math.max(a, b)] = Math.min(a, b);
      if (!cells.has(cell)) cells.set(cell, i);
    });
  }
  return { placeOf: placeOf.map((_, p) => root(p)), diagonal };
}

type Triangle = readonly [number, number, number];

/** Two triangles in one place that face opposite ways enclose nothing and go. */
function withoutFolds(corners: readonly Triangle[]): Triangle[] {
  const there = new Map<string, Triangle[]>();
  for (const [a, b, c] of corners) {
    if (a === b || b === c || c === a) continue;
    const least = Math.min(a, b, c);
    const turned: Triangle = least === a ? [a, b, c] : least === b ? [b, c, a] : [c, a, b];
    const key = [...turned].sort((p, q) => p - q).join(' ');
    const same = there.get(key) ?? [];
    const opposite = same.findIndex(([, second]) => second === turned[2]);
    if (opposite >= 0) same.splice(opposite, 1);
    else same.push(turned);
    there.set(key, same);
  }
  return [...there.values()].flat();
}

interface Side {
  readonly triangle: number;
  readonly from: number;
  readonly to: number;
  readonly opposite: number;
}

const sidesOf = ([a, b, c]: Triangle, triangle: number): Side[] => [
  { triangle, from: a, to: b, opposite: c },
  { triangle, from: b, to: c, opposite: a },
  { triangle, from: c, to: a, opposite: b },
];

class Sides {
  private readonly at = new Map<number, Side[]>();
  constructor(
    triangles: readonly Triangle[],
    private readonly count: number,
  ) {
    triangles.forEach((triangle, t) => {
      this.add(triangle, t);
    });
  }
  readonly all = () => this.at.values();
  readonly on = (a: number, b: number): readonly Side[] => this.at.get(this.key(a, b)) ?? [];
  add(triangle: Triangle, t: number): void {
    for (const side of sidesOf(triangle, t)) {
      const key = this.key(side.from, side.to);
      const there = this.at.get(key);
      if (there) there.push(side);
      else this.at.set(key, [side]);
    }
  }
  remove(triangle: Triangle, t: number): void {
    for (const { from, to } of sidesOf(triangle, t)) this.at.set(this.key(from, to), this.on(from, to).filter((side) => side.triangle !== t));
  }
  private readonly key = (a: number, b: number): number => Math.min(a, b) * this.count + Math.max(a, b);
}

/**
 * OpenCascade refuses triangles flatter than `least`. The corner on the longest side of such a needle divides its neighbor there:
 * both become two others, where that makes them less flat.
 */
function withoutNeedles(points: readonly Point[], triangles: readonly Triangle[], least: number): Triangle[] {
  const now = [...triangles];
  const sides = new Sides(now, points.length);
  const squared = (a: number, b: number) => {
    const between = minus(points[b] ?? NOWHERE, points[a] ?? NOWHERE);
    return dot(between, between);
  };
  const height = ([a, b, c]: Triangle) => {
    const normal = cross(minus(points[b] ?? NOWHERE, points[a] ?? NOWHERE), minus(points[c] ?? NOWHERE, points[a] ?? NOWHERE));
    return Math.sqrt(dot(normal, normal) / Math.max(squared(a, b), squared(b, c), squared(c, a)));
  };
  const flat = now.flatMap((triangle, t) => (height(triangle) < least ? [t] : []));
  let turns = 10 * flat.length;
  // The flattest triangle of the two becomes less flat each time, so this ends.
  for (let t = flat.pop(); t !== undefined; t = flat.pop()) {
    const needle = now[t];
    if (!needle || height(needle) >= least) continue;
    const long = sidesOf(needle, t).reduce((r, s) => (squared(s.from, s.to) > squared(r.from, r.to) ? s : r));
    const beside = sides.on(long.from, long.to);
    const other = beside.find(({ triangle }) => triangle !== t);
    const neighbor = other && now[other.triangle];
    if (!neighbor || beside.length !== 2 || sides.on(long.opposite, other.opposite).length > 0) continue;
    const [one, two]: [Triangle, Triangle] = [[long.opposite, long.from, other.opposite], [other.opposite, long.to, long.opposite]];
    // Two flat ones on one line first change places to reach a neighbor that is not flat.
    if (Math.min(height(one), height(two)) <= height(needle) && (height(neighbor) >= least || turns-- <= 0)) continue;
    sides.remove(needle, t);
    sides.remove(neighbor, other.triangle);
    now[t] = one;
    now[other.triangle] = two;
    sides.add(one, t);
    sides.add(two, other.triangle);
    flat.push(t, other.triangle);
  }
  return now;
}

/**
 * More than two triangles meet where the surface touches itself along an edge. Each two with the part between them get a point of
 * their own there, moved by `distance` into the part. Adds these points to `points`.
 */
function dividedWhereItTouches(points: Point[], triangles: readonly Triangle[], distance: number): Triangle[] {
  /** For each triangle its new points, by the corner from which their side runs. */
  const middles = new Map<number, Map<number, number>>();
  for (const sides of new Sides(triangles, points.length).all()) {
    const [first] = sides;
    if (sides.length < 3 || !first) continue;
    // Counterclockwise around the edge. The part lies between a triangle that runs the other way and the next one that runs like
    // the first.
    const at = (p: number): Point => points[p] ?? NOWHERE;
    const [a, b] = [at(first.from), at(first.to)];
    const along = unit(minus(b, a));
    const arm = (p: number): Point => {
      const to = minus(at(p), a);
      return unit(minus(to, times(along, dot(to, along))));
    };
    const start = arm(first.opposite);
    const beside = cross(along, start);
    const angle = (side: Side) => (side === first ? 0 : (Math.atan2(dot(arm(side.opposite), beside), dot(arm(side.opposite), start)) + 2 * Math.PI) % (2 * Math.PI));
    const around = sides.map((side) => ({ side, at: angle(side), arm: arm(side.opposite) })).sort((s, t) => s.at - t.at);
    const free = new Set(around.filter(({ side }) => side.from === first.from));
    // Each a step further than the last: thin parts may point the same way.
    let moved = 0;
    around.forEach((one, i) => {
      if (one.side.from === first.from) return;
      const other = [...around.slice(i), ...around.slice(0, i)].find((s) => free.has(s));
      if (!other) return;
      free.delete(other);
      // Halves the angle between the two, also beyond half a turn.
      const half = ((other.at - one.at + 2 * Math.PI) % (2 * Math.PI)) / 2;
      const inside = plus(times(one.arm, Math.cos(half)), times(cross(along, one.arm), Math.sin(half)));
      moved += distance;
      const middle = points.push(plus(times(plus(a, b), 0.5), times(inside, moved))) - 1;
      for (const { side } of [one, other]) middles.set(side.triangle, (middles.get(side.triangle) ?? new Map<number, number>()).set(side.from, middle));
    });
  }

  return triangles.flatMap((triangle, t) => {
    const middle = middles.get(t);
    if (!middle) return [triangle];
    const outline = triangle.flatMap((p) => [p, middle.get(p) ?? []].flat());
    const start = outline.findIndex((p) => !triangle.includes(p));
    const [center = NaN, ...others] = [...outline.slice(start), ...outline.slice(0, start)];
    return others.slice(1).map((p, i): Triangle => [center, others[i] ?? NaN, p]);
  });
}

/**
 * The chosen triangles, still closed: every edge has two triangles, no two points share a place, few are flat. Empty when they
 * enclose nothing.
 */
export function tidy(surface: Surface, chosen: readonly number[]): Surface {
  const numbers = new Map<number, number>();
  const points: Point[] = [];
  const numberOf = (p: number): number => {
    const number = numbers.get(p) ?? points.push(pointOf(surface, p)) - 1;
    numbers.set(p, number);
    return number;
  };
  const corners = chosen.map((t) => cornersOf(surface, t).map(numberOf) as [number, number, number]);
  const { placeOf, diagonal } = placesOf(points);
  const joined = withoutFolds(corners.map((triangle) => triangle.map((p) => placeOf[p] ?? p) as [number, number, number]));
  const triangles = dividedWhereItTouches(points, withoutNeedles(points, joined, (RASTER / 4) * diagonal), APART * diagonal);
  return compact(Float64Array.from(points.flat()), Uint32Array.from(triangles.flat()));
}
