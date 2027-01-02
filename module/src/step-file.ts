/** OpenCascade is large: it is loaded for each STEP file and not kept. */
import type { OcctKernel, SurfaceData, Vec3 as Point } from 'occt-wasm';
import { issue, messageOf } from './issue';

export interface StepShape {
  /** Millimeters, whatever unit the file has. */
  readonly points: Float64Array;
  readonly triangles: Uint32Array;
  /** The face of each triangle; the halves of a hole have the same. */
  readonly faces: Uint32Array;
  /** Bodies OpenCascade left out without a word. */
  readonly lostBodies: number;
}

/** In degrees: a circle becomes at least 120 sides, unless it is very small beside the part. */
const ANGLE = 3;
/** Between a triangle and the true surface, as a share of the part's diagonal. */
const DISTANCE = 5e-4;
/** Share of the part's diagonal, and angle, up to which two surfaces are the same. */
const SAME = 1e-6;

/** ISO 10303-21. */
export const isStep = (bytes: ArrayBuffer): boolean =>
  new TextDecoder('latin1').decode(bytes.slice(0, 64)).replace(/^\u00EF\u00BB\u00BF/, '').trimStart().startsWith('ISO-10303-21');

export async function loadKernel(): Promise<OcctKernel> {
  try {
    const [{ OcctKernel }, { default: wasm }] = await Promise.all([import('occt-wasm'), import('occt-wasm/dist/occt-wasm.wasm?url')]);
    return await OcctKernel.init({ wasm });
  } catch (e) {
    throw issue('unavailable', `The reader for STEP files could not be loaded (${messageOf(e)}). Check the connection and try again.`);
  }
}

/** Errors of the kernel end only the job; others stay as they are. */
export function kernelIssue(e: unknown, what: string): unknown {
  if (!(e instanceof Error && e.name === 'OcctError')) return e;
  const { code } = e as Error & { code: string };
  return code === 'OUT_OF_MEMORY' ? issue('out-of-memory', 'not enough memory for the part') : issue('bad-input', `${what}: ${e.message}`);
}

const minus = (a: Point, b: Point): Point => ({ x: a.x - b.x, y: a.y - b.y, z: a.z - b.z });
const dot = (a: Point, b: Point): number => a.x * b.x + a.y * b.y + a.z * b.z;
const cross = (a: Point, b: Point): Point => ({ x: a.y * b.z - a.z * b.y, y: a.z * b.x - a.x * b.z, z: a.x * b.y - a.y * b.x });
const length = (a: Point): number => Math.hypot(a.x, a.y, a.z);

/** CAD programs cut a cylinder lengthwise in halves. A plane in two pieces was cut on purpose. */
function sameRound(a: SurfaceData, b: SurfaceData, size: number): boolean {
  const near = (x: number, y: number) => Math.abs(x - y) <= SAME * size;
  if (a.kind === 'sphere' && b.kind === 'sphere') return near(a.radius, b.radius) && near(length(minus(a.location, b.location)), 0);
  if (!('axis' in a && 'axis' in b) || length(cross(a.axis, b.axis)) > SAME) return false;
  const between = minus(b.location, a.location);
  const beside = length(cross(between, a.axis));
  if (!near(beside, 0)) return false;
  const along = dot(between, a.axis);
  const turned = Math.sign(dot(a.axis, b.axis));
  if (a.kind === 'cylinder' && b.kind === 'cylinder') return near(a.radius, b.radius);
  if (a.kind === 'cone' && b.kind === 'cone') {
    return Math.abs(a.semiAngle - turned * b.semiAngle) <= SAME && near(a.refRadius + along * Math.tan(a.semiAngle), b.refRadius);
  }
  if (a.kind === 'torus' && b.kind === 'torus') return near(along, 0) && near(a.majorRadius, b.majorRadius) && near(a.minorRadius, b.minorRadius);
  return false;
}

/** Seams of cylinders and cones are straight. An edge around them was made on purpose. */
function isStraight(kernel: OcctKernel, edge: ReturnType<OcctKernel['importStep']>, size: number): boolean {
  const { first, last } = kernel.curveParameters(edge);
  const at = (share: number) => kernel.curvePointAtParam(edge, first + share * (last - first));
  const [start, along] = [at(0), minus(at(1), at(0))];
  const long = length(along);
  return long > SAME * size && [0.25, 0.5, 0.75].every((share) => length(cross(minus(at(share), start), along)) <= SAME * size * long);
}

function joinSeams(kernel: OcctKernel, shape: ReturnType<OcctKernel['importStep']>, size: number): Uint32Array {
  const surfaces = kernel.getSubShapes(shape, 'face').map((face) => kernel.surfaceData(face));
  const first = Uint32Array.from(surfaces, (_, f) => f);
  const root = (f: number): number => {
    let at = f;
    while (first[at] !== at) at = first[at] ?? at;
    return at;
  };
  const edges = kernel.getSubShapes(shape, 'edge');
  const { offsets, values } = kernel.ancestorsIndexed(shape, 'edge', 'face');
  for (let edge = 0; edge + 1 < offsets.length; edge++) {
    const [f, g, ...more] = values.subarray(offsets[edge], offsets[edge + 1]);
    if (f === undefined || g === undefined || more.length) continue;
    const [a, b] = [surfaces[f], surfaces[g]];
    const line = edges[edge];
    if (!a || !b || line === undefined || !sameRound(a, b, size)) continue;
    if ((a.kind === 'cylinder' || a.kind === 'cone') && !isStraight(kernel, line, size)) continue;
    const [r, s] = [root(f), root(g)];
    first[Math.max(r, s)] = Math.min(r, s);
  }
  return first.map(root);
}

export function readStep(kernel: OcctKernel, bytes: ArrayBuffer, angle = ANGLE): StepShape {
  try {
    const text = new TextDecoder().decode(bytes);
    const read = kernel.importStep(text);
    if (kernel.subShapeCount(read, 'face') === 0) throw issue('bad-input', 'the file has no surfaces');
    const box = kernel.getBoundingBox(read);
    const [x, y, z] = [(box.xmin + box.xmax) / 2, (box.ymin + box.ymax) / 2, (box.zmin + box.zmax) / 2];
    const size = Math.hypot(box.xmax - box.xmin, box.ymax - box.ymin, box.zmax - box.zmin);
    // The triangles come in single precision, which is best around the origin.
    const shape = kernel.translate(read, -x, -y, -z);
    const { positions, indices, faceGroups, faceGroupsIndexed } = kernel.meshShape(shape, { linearDeflection: DISTANCE * size, angularDeflection: (angle * Math.PI) / 180 });
    if (!faceGroups || !faceGroupsIndexed) throw new Error('the triangles came without their faces');
    const surfaces = joinSeams(kernel, shape, size);
    const faces = new Uint32Array(indices.length / 3);
    faceGroupsIndexed.forEach((face, group) => {
      // The library counts the corners here, not the triangles as it says.
      const [start = 0, corners = 0] = faceGroups.subarray(3 * group);
      faces.fill(surfaces[face] ?? 0, start / 3, (start + corners) / 3);
    });
    const center = [x, y, z];
    const described = text.match(/=\s*(MANIFOLD_SOLID_BREP|BREP_WITH_VOIDS|FACETED_BREP)\s*\(/g)?.length ?? 0;
    const lostBodies = Math.max(0, described - kernel.subShapeCount(read, 'solid'));
    return { points: Float64Array.from(positions, (p, i) => p + (center[i % 3] ?? 0)), triangles: indices, faces, lostBodies };
  } catch (e) {
    throw kernelIssue(e, 'OpenCascade cannot read this STEP file');
  }
}
