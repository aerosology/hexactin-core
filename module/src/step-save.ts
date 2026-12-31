import type { OcctKernel } from 'occt-wasm';
import { issue } from './issue';
import type { Pocket, Surface } from '../../interface/protocol';
import { pocketInStep } from './pockets';
import { tidy } from './result-tidy';
import { bodiesOf, cross, minus, pointOf, type Body, type CutResult, type Point } from './result-mesh';

type Shape = ReturnType<OcctKernel['importStep']>;

/** The usual tolerance of OpenCascade, in mm. */
const TOLERANCE = '1e-07';

/** Writes OpenCascade's own text format, each triangle a flat face: sewing them in the library takes over ten times as long. */
export function brepOf(surface: Surface, bodies: readonly Body[]): string {
  const { points, triangles } = surface;
  const [pointCount, faceCount] = [points.length / 3, triangles.length / 3];
  const at = (p: number) => pointOf(surface, p);
  const unit = (a: Point): Point => {
    const length = Math.hypot(...a);
    return [a[0] / length, a[1] / length, a[2] / length];
  };
  const words = (...all: Point[]) => all.map((p) => p.join(' ')).join(' ');

  /** Points per edge, smaller number first; edges per triangle, negative when it runs along them the other way. */
  const edges: [number, number][] = [];
  const numbers = new Map<number, number>();
  const sides: number[] = [];
  for (let i = 0; i < triangles.length; i++) {
    const [a, b] = [triangles[i] ?? 0, triangles[i % 3 === 2 ? i - 2 : i + 1] ?? 0];
    const ends: [number, number] = a < b ? [a, b] : [b, a];
    const key = ends[0] * pointCount + ends[1];
    let number = numbers.get(key);
    if (number === undefined) {
      number = edges.push(ends);
      numbers.set(key, number);
    }
    sides.push(a < b ? number : -number);
  }
  const lengths = edges.map(([a, b]) => Math.hypot(...minus(at(b), at(a))));

  const out = [
    'DBRep_DrawableShape\n', 'CASCADE Topology V1, (c) Matra-Datavision', 'Locations 0', 'Curve2ds 0', `Curves ${String(edges.length)}`,
    ...edges.map(([a, b]) => `1 ${words(at(a), unit(minus(at(b), at(a))))}`),
    'Polygon3D 0', 'PolygonOnTriangulations 0', `Surfaces ${String(faceCount)}`,
  ];
  for (let t = 0; t < faceCount; t++) {
    const [a, b, c] = [0, 1, 2].map((i) => at(triangles[3 * t + i] ?? 0)) as [Point, Point, Point];
    const x = unit(minus(b, a));
    const normal = unit(cross(x, minus(c, a)));
    out.push(`1 ${words(a, normal, x, cross(normal, x))}`);
  }
  // Shapes refer to each other counted from the last one, which is 1.
  const [edge, wire, face, shell] = [pointCount, pointCount + edges.length, pointCount + edges.length + faceCount, pointCount + edges.length + 2 * faceCount];
  const shellCount = bodies.reduce((n, { shells }) => n + shells.length, 0);
  const total = shell + shellCount + bodies.length + 1;
  const shape = (number: number, forward = true) => `${forward ? '+' : '-'}${String(total - number)} 0`;
  const list = (numbers: readonly number[], from: number) => `${numbers.map((n) => shape(from + n)).join(' ')} *`;
  out.push('Triangulations 0', '', `TShapes ${String(total)}`);
  for (let p = 0; p < pointCount; p++) out.push('Ve', TOLERANCE, words(at(p)), '0 0', '', '0101101', '*');
  edges.forEach(([a, b], e) => out.push('Ed', ` ${TOLERANCE} 1 1 0`, `1  ${String(e + 1)} 0 0 ${String(lengths[e])}`, '0', '', '0101000', `${shape(a)} ${shape(b, false)} *`));
  for (let t = 0; t < faceCount; t++) {
    const around = sides.slice(3 * t, 3 * t + 3).map((side) => shape(edge + Math.abs(side) - 1, side > 0));
    out.push('Wi', '', '0101100', `${around.join(' ')} *`);
  }
  for (let t = 0; t < faceCount; t++) out.push('Fa', `0  ${TOLERANCE} ${String(t + 1)} 0`, '', '0101000', list([t], wire));
  for (const { shells } of bodies) for (const triangles of shells) out.push('Sh', '', '0101100', list(triangles, face));
  let next = 0;
  for (const { shells } of bodies) out.push('So', '', '1100000', list(shells.map(() => next++), shell));
  out.push('Co', '', '1100000', list(bodies.map((_, b) => b), shell + shellCount), '', '+1 0 ');
  return out.join('\n');
}

/** Flat regions become one face where that works; round sides stay in flat pieces. */
export function solidOf(kernel: OcctKernel, surface: Surface, bodies: readonly Body[]): Shape {
  const [points, triangles]: [number[][], number[][]] = [[], []];
  let [pointCount, triangleCount] = [0, 0];
  const cleaned = bodies.map((body) => ({
    ...body,
    // Each shell for itself: bodies may touch.
    shells: body.shells.map((shell) => {
      const clean = tidy(surface, shell);
      points.push([...clean.points]);
      triangles.push([...clean.triangles].map((p) => p + pointCount));
      pointCount += clean.points.length / 3;
      const from = triangleCount;
      triangleCount += clean.triangles.length / 3;
      return Array.from({ length: triangleCount - from }, (_, t) => from + t);
    }).filter((shell) => shell.length > 0),
  })).filter(({ shells }) => shells.length > 0);
  const joined = { points: Float64Array.from(points.flat()), triangles: Uint32Array.from(triangles.flat()) };
  const solids = kernel.getSubShapes(kernel.fromBREP(brepOf(joined, cleaned)), 'solid');
  return kernel.makeCompound(solids.map((solid) => {
    // Sometimes goes wrong with very small faces: such a body keeps its triangles.
    const merged = kernel.unifySameDomain(solid);
    return kernel.isValid(merged) ? merged : solid;
  }));
}

/**
 * A larger relative difference in volume means that a cut went wrong. The expected one comes from triangles, which are slightly
 * off.
 */
const VOLUME_OFF = 0.01;

/**
 * Cuts with the original part, so that what is left of its faces stays exact. Each step may take seconds and yields how far the
 * work is.
 */
export function* cutWithOriginal(kernel: OcctKernel, original: ArrayBuffer, { uncut, kept, loose }: CutResult, pockets: readonly Pocket[]): Generator<number, Shape> {
  const read = kernel.importStep(new TextDecoder().decode(original));
  // Bodies that touch or overlap were computed as one.
  const bodies = kernel.getSubShapes(read, 'solid');
  const whole = bodies.length > 1 ? kernel.fuseAll(bodies) : read;
  const part = pockets.length ? kernel.cutAll(whole, pockets.map((pocket) => pocketInStep(kernel, pocket))) : whole;
  yield 0.2;
  const result = kernel.fromBREP(brepOf(uncut, bodiesOf(uncut)));
  yield 0.35;
  const cut = kernel.common(result, part);
  yield 0.8;
  const solids = kernel.getSubShapes(cut, 'solid');
  // The nearest body of the same cut through the triangles tells which ones are loose.
  const wanted = loose.length === 0 ? solids : solids.filter((solid) => {
    const { x, y, z } = kernel.getCenterOfMass(solid);
    const size = Math.cbrt(kernel.getVolume(solid));
    const off = ({ center, volume }: Body) => Math.hypot(center[0] - x, center[1] - y, center[2] - z) + Math.abs(Math.cbrt(volume) - size);
    return Math.min(...kept.map(off)) <= Math.min(...loose.map(off));
  });
  const shape = wanted.length === 1 && wanted[0] !== undefined ? wanted[0] : kernel.makeCompound(wanted);
  const expected = kept.reduce((sum, { volume }) => sum + volume, 0);
  if (!kernel.isValid(shape) || Math.abs(kernel.getVolume(shape) / expected - 1) > VOLUME_OFF) {
    throw issue('bad-input', 'the solid could not be cut cleanly. Another largest deviation may help');
  }
  return shape;
}
