/** Round holes of a part of triangles, filled so that they can be cut out again as true cylinders. */
import { cornersOf, cross, dot, minus, type Point } from './result-mesh';
import type { Pocket, Surface } from '../../interface/protocol';

/** A circle has at least 12 sides, so of the radius at most this is missing at the middle of one. */
const STEEPEST = (31 * Math.PI) / 180;
const SAME_WALL = Math.cos(STEEPEST);
const LEAST = Math.cos(STEEPEST / 2);
/** As a share of the radius, or of the length of a normal. */
const ROUNDING = 1e-3;

/** Of points */
const MANY = 2 ** 26;

const unit = (a: Point): Point => {
  const length = Math.hypot(...a) || 1;
  return [a[0] / length, a[1] / length, a[2] / length];
};
const ahead = (a: Point, way: Point, by: number): Point => [a[0] + by * way[0], a[1] + by * way[1], a[2] + by * way[2]];

interface Round {
  readonly wall: readonly number[];
  readonly center: Point;
  readonly along: Point;
  readonly radius: number;
}

class Mesh {
  readonly triangles: (readonly [number, number, number] | null)[] = [];
  readonly points: number[];
  private readonly normals: Point[] = [];
  /** The triangle that has an edge in this direction */
  private readonly beside = new Map<number, number>();

  constructor(surface: Surface) {
    this.points = Array.from(surface.points);
    for (let t = 0; t < surface.triangles.length / 3; t++) this.add(cornersOf(surface, t));
  }

  readonly at = (p: number): Point => [this.points[3 * p] ?? NaN, this.points[3 * p + 1] ?? NaN, this.points[3 * p + 2] ?? NaN];
  readonly normal = (t: number): Point => this.normals[t] ?? [0, 0, 0];

  add([a, b, c]: readonly [number, number, number]): void {
    const t = this.triangles.push([a, b, c]) - 1;
    this.normals.push(unit(cross(minus(this.at(b), this.at(a)), minus(this.at(c), this.at(a)))));
    for (const [p, q] of [[a, b], [b, c], [c, a]] as const) this.beside.set(p * MANY + q, t);
  }

  remove(t: number): void {
    for (const [p, q] of this.edges(t)) if (this.beside.get(p * MANY + q) === t) this.beside.delete(p * MANY + q);
    this.triangles[t] = null;
  }

  edges(t: number): (readonly [number, number])[] {
    const [a, b, c] = this.triangles[t] ?? [];
    return a === undefined || b === undefined || c === undefined ? [] : [[a, b], [b, c], [c, a]];
  }

  across([p, q]: readonly [number, number]): number | undefined {
    return this.beside.get(q * MANY + p);
  }

  /** All that hang together with these, with no more than an angle between neighbors. */
  around(start: readonly number[], cosine: number): number[] {
    const found = new Set(start);
    for (const t of found) {
      for (const edge of this.edges(t)) {
        const other = this.across(edge);
        if (other !== undefined && dot(this.normal(t), this.normal(other)) > cosine) found.add(other);
      }
    }
    return [...found];
  }

  /** The points of each loop around these triangles, in the direction of their edges; null if they do not run simply around. */
  loops(triangles: readonly number[]): number[][] | null {
    const own = new Set(triangles);
    const next = new Map<number, number>();
    for (const t of triangles) {
      for (const [p, q] of this.edges(t)) {
        const other = this.across([p, q]);
        if (other !== undefined && own.has(other)) continue;
        if (other === undefined || next.has(p)) return null;
        next.set(p, q);
      }
    }
    const loops: number[][] = [];
    while (next.size > 0) {
      const loop: number[] = [];
      for (let p = next.keys().next().value; p !== undefined; ) {
        const to = next.get(p);
        next.delete(p);
        loop.push(p);
        p = to !== undefined && next.has(to) ? to : undefined;
      }
      loops.push(loop);
    }
    return loops;
  }
}

/** The cylinder whose inside these triangles are. */
function roundOf(mesh: Mesh, wall: readonly number[]): Round | null {
  const first = mesh.normal(wall[0] ?? 0);
  let along: Point = [0, 0, 0];
  for (const t of wall) {
    const way = cross(first, mesh.normal(t));
    if (Math.hypot(...way) > Math.hypot(...along)) along = way;
  }
  if (Math.hypot(...along) < 0.5) return null;
  along = unit(along);
  if (wall.some((t) => Math.abs(dot(mesh.normal(t), along)) > ROUNDING)) return null;
  // Within a side of the polygon the points lie inside the circle.
  const isCorner = (t: number, edge: readonly [number, number]) => {
    const other = mesh.across(edge);
    return other !== undefined && Math.hypot(...cross(mesh.normal(t), mesh.normal(other))) > ROUNDING && Math.abs(dot(mesh.normal(other), along)) < ROUNDING;
  };
  const points = [...new Set(wall.flatMap((t) => mesh.edges(t).filter((edge) => isCorner(t, edge)).flat()))].map(mesh.at);
  const [origin = [0, 0, 0]] = points;
  const flat = points.map((p) => ahead(minus(p, origin), along, -dot(minus(p, origin), along)));
  // The center is as far from the first point as from the farthest one, and from the one that is farthest from the line between them.
  const size = (p: Point) => dot(p, p);
  const farthest = flat.reduce((a, b) => (size(b) > size(a) ? b : a));
  const beside = flat.reduce((a, b) => (size(cross(b, farthest)) > size(cross(a, farthest)) ? b : a));
  const normal = cross(farthest, beside);
  const [u, v] = [cross(beside, normal), cross(normal, farthest)];
  const by = 1 / (2 * size(normal));
  const center: Point = ahead(ahead([0, 0, 0], u, by * size(farthest)), v, by * size(beside));
  const radius = Math.hypot(...center);
  if (!(radius > 0) || flat.some((p) => Math.abs(Math.hypot(...minus(p, center)) - radius) > ROUNDING * radius)) return null;
  const isInside = wall.every((t) => {
    const [p = 0] = mesh.triangles[t] ?? [];
    return dot(mesh.normal(t), minus(ahead(origin, center, 1), mesh.at(p))) > LEAST * radius;
  });
  return isInside ? { wall, center: ahead(origin, center, 1), along, radius } : null;
}

/** Fills a hole that is open at both ends, or at one and has a flat floor at the other. */
function fill(mesh: Mesh, { wall, center, along, radius }: Round, inward: number): Pocket | null {
  const loops = mesh.loops(wall);
  if (loops?.length !== 2) return null;
  const from = (p: number) => minus(mesh.at(p), center);
  const middle = loops.flat().reduce((sum, p, _, all) => sum + dot(from(p), along) / all.length, 0);
  const ends = loops.map((loop) => {
    const heights = loop.map((p) => dot(from(p), along) - middle);
    const [least, most] = [Math.min(...heights), Math.max(...heights)];
    const beyond = loop.map((p, i) => mesh.across([p, loop[(i + 1) % loop.length] ?? 0]) ?? -1);
    const isOutside = (t: number) => (mesh.triangles[t] ?? []).some((p) => Math.hypot(...ahead(from(p), along, -dot(from(p), along))) > (1 + ROUNDING) * radius);
    const isOpen = beyond.every(isOutside);
    const floor = isOpen || beyond.some(isOutside) ? [] : mesh.around(beyond, 1 - ROUNDING);
    const isFlat = most - least < ROUNDING * radius && floor.every((t) => Math.abs(dot(mesh.normal(t), along)) > 1 - ROUNDING) && mesh.loops(floor)?.length === 1;
    return { loop, floor, at: middle + (Math.abs(least) > most ? least : most), fits: isOpen || (floor.length > 0 && isFlat) };
  });
  const [a, b] = ends;
  if (!a?.fits || !b?.fits || (a.floor.length > 0 && b.floor.length > 0)) return null;
  const [low, high] = b.floor.length > 0 ? [b, a] : [a, b];
  for (const t of [...wall, ...low.floor]) mesh.remove(t);
  for (const { loop, floor } of ends) {
    if (floor.length > 0) continue;
    const inside = loop.reduce<Point>((sum, p) => ahead(sum, mesh.at(p), 1 / loop.length), [0, 0, 0]);
    // Toward a point in the mouth, so that a flat one stays flat
    for (const p of loop) mesh.points.splice(3 * p, 3, ...ahead(mesh.at(p), minus(inside, mesh.at(p)), inward));
    const number = mesh.points.push(...inside) / 3 - 1;
    loop.forEach((p, i) => { mesh.add([number, p, loop[(i + 1) % loop.length] ?? 0]); });
  }
  // Without a floor the cut begins before the hole.
  const start = low.at + (low.floor.length > 0 ? 0 : 0.01 * radius * Math.sign(low.at - high.at));
  return { from: ahead(center, along, start), to: ahead(center, along, high.at), radius };
}

/** `inward`: how far the edges around the holes move into them, so that they do not end on the cylinders, as a share of the radius. */
export function withoutRoundHoles(part: Surface, inward = 0): { readonly surface: Surface; readonly holes: readonly Pocket[] } {
  const mesh = new Mesh(part);
  const seen = new Set<number>();
  const rounds: Round[] = [];
  for (let t = 0; t < part.triangles.length / 3; t++) {
    if (seen.has(t)) continue;
    const wall = mesh.around([t], SAME_WALL);
    for (const one of wall) seen.add(one);
    const round = roundOf(mesh, wall);
    if (round) rounds.push(round);
  }
  // A narrow hole may end in the floor of a wide one.
  rounds.sort((a, b) => a.radius - b.radius);
  const holes = rounds.flatMap((round) => fill(mesh, round, inward) ?? []);
  return { surface: { points: Float64Array.from(mesh.points), triangles: Uint32Array.from(mesh.triangles.flatMap((corners) => corners ?? [])) }, holes };
}
