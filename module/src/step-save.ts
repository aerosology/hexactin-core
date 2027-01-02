import type { OcctKernel } from 'occt-wasm';
import { issue } from './issue';
import type { Pocket, Surface } from '../../interface/protocol';
import { pocketInStep } from './pockets';
import { tidy } from './result-tidy';
import { bodiesOf, compact, cornersOf, type Body, type CutResult } from './result-mesh';
import { brepOf, type Bar } from './step-brep';
import { withoutRoundHoles } from './round-holes';

type Shape = ReturnType<OcctKernel['importStep']>;

/** Flat regions become one face; sometimes that goes wrong with very small faces, and the body keeps its triangles. */
function withFlatSides(kernel: OcctKernel, solid: Shape): Shape {
  const merged = kernel.unifySameDomain(solid);
  return kernel.isValid(merged) ? merged : solid;
}

/** Round sides stay in flat pieces. */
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
  return kernel.makeCompound(solids.map((solid) => withFlatSides(kernel, solid)));
}

/**
 * A larger relative difference in volume means that a cut went wrong. The expected one comes from triangles, which are slightly
 * off.
 */
const VOLUME_OFF = 0.01;
/** For struts: before the cut, as true cylinders have up to 2.7 % more than the triangles on them, and few triangles less than many; and after it. */
const STRUTS_OFF = [0.05, 0.02] as const;

/** What the core made of a part of struts */
export interface StrutFaces {
  readonly surface: Surface;
  readonly bars: readonly Bar[];
  /** Less is no body but a crumb that the cut leaves at a side of the part. */
  readonly leastVolume: number;
}

/** The bodies of a part of triangles, their round holes as true cylinders if the kernel can cut them out. */
export function roundBodiesOf(kernel: OcctKernel, part: Surface): Shape[] {
  return bodiesOf(part).flatMap(({ shells }) => {
    const body = compact(part.points, Uint32Array.from(shells.flat().flatMap((t) => cornersOf(part, t))));
    const { surface, holes } = withoutRoundHoles(body);
    if (holes.length > 0) {
      const filled = bodiesOf(surface);
      const solid = kernel.cutAll(solidOf(kernel, surface, filled), holes.map((hole) => pocketInStep(kernel, hole)));
      const expected = filled.reduce((sum, { volume }) => sum + volume, 0) - holes.reduce((sum, { volume }) => sum + volume, 0);
      const least = holes.reduce((least, { volume }) => Math.min(least, volume), Infinity);
      // No hole may be missing.
      if (kernel.isValid(solid) && Math.abs(kernel.getVolume(solid) - expected) < least / 2) return kernel.getSubShapes(solid, 'solid');
    }
    return kernel.getSubShapes(solidOf(kernel, body, bodiesOf(body)), 'solid');
  });
}

/**
 * Cuts with the original part, or with that of triangles, so that what is left of its faces stays exact. Each step may take seconds and yields
 * how far the work is. `struts`: instead of `uncut`.
 */
export function* cutWithPart(
  kernel: OcctKernel, original: ArrayBuffer | Surface, { uncut, kept, loose }: CutResult, pockets: readonly Pocket[], struts: StrutFaces | null,
): Generator<number, Shape> {
  // Bodies that touch or overlap were computed as one.
  const bodies = 'points' in original ? roundBodiesOf(kernel, original) : kernel.getSubShapes(kernel.importStep(new TextDecoder().decode(original)), 'solid');
  const whole = bodies.length > 1 ? kernel.fuseAll(bodies) : bodies[0];
  if (whole === undefined) throw issue('bad-input', 'the part has no clear inside and outside, so nothing can be cut with it');
  const part = pockets.length ? kernel.cutAll(whole, pockets.map((pocket) => pocketInStep(kernel, pocket))) : whole;
  yield 0.2;
  const surface = struts?.surface ?? uncut;
  const result = kernel.fromBREP(brepOf(surface, bodiesOf(surface), struts?.bars));
  const share = struts ? kernel.getVolume(result) / bodiesOf(uncut).reduce((sum, { volume }) => sum + volume, 0) : 1;
  yield 0.35;
  const cut = kernel.common(result, part);
  yield 0.8;
  const solids = kernel.getSubShapes(cut, 'solid').filter((solid) => !struts || kernel.getVolume(solid) > struts.leastVolume);
  // The nearest body of the same cut through the triangles tells which ones are loose.
  const wanted = loose.length === 0 ? solids : solids.filter((solid) => {
    const { x, y, z } = kernel.getCenterOfMass(solid);
    const size = Math.cbrt(kernel.getVolume(solid));
    const off = ({ center, volume }: Body) => Math.hypot(center[0] - x, center[1] - y, center[2] - z) + Math.abs(Math.cbrt(volume) - size);
    return Math.min(...kept.map(off)) <= Math.min(...loose.map(off));
  });
  const joined = struts ? wanted.map((solid) => withFlatSides(kernel, solid)) : wanted;
  const shape = joined.length === 1 && joined[0] !== undefined ? joined[0] : kernel.makeCompound(joined);
  const expected = share * kept.reduce((sum, { volume }) => sum + volume, 0);
  const isCut = Math.abs(share - 1) < STRUTS_OFF[0] && Math.abs(kernel.getVolume(shape) / expected - 1) < (struts ? STRUTS_OFF[1] : VOLUME_OFF);
  if (!isCut || !kernel.isValid(shape)) {
    throw issue('bad-input', 'the solid could not be cut cleanly. Another largest deviation may help');
  }
  return shape;
}
