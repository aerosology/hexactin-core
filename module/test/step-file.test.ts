import { readFileSync } from 'node:fs';
import { OcctKernel } from 'occt-wasm';
import { beforeAll, describe, expect, it, vi } from 'vitest';
import { isStep, readStep, type StepShape } from '../src/step-file';

vi.setConfig({ testTimeout: 30_000 }); // OpenCascade takes over 5 s on a slow computer

const bytesOf = (text: string): ArrayBuffer => new TextEncoder().encode(text).buffer;
const fixture = (path: string): ArrayBuffer => new Uint8Array(readFileSync(new URL(`../../fixtures/${path}`, import.meta.url))).buffer;

let kernel: OcctKernel;
beforeAll(async () => {
  kernel = await OcctKernel.init();
});

type Point = [number, number, number];
const corners = ({ points, triangles }: StepShape, t: number): [Point, Point, Point] => {
  const corner = (c: number): Point => {
    const p = 3 * (triangles[3 * t + c] ?? NaN);
    return [points[p] ?? NaN, points[p + 1] ?? NaN, points[p + 2] ?? NaN];
  };
  return [corner(0), corner(1), corner(2)];
};
function volumeOf(shape: StepShape): number {
  let sum = 0;
  for (let t = 0; t < shape.triangles.length / 3; t++) {
    const [[ax, ay, az], [bx, by, bz], [cx, cy, cz]] = corners(shape, t);
    sum += (ax * (by * cz - bz * cy) + ay * (bz * cx - bx * cz) + az * (bx * cy - by * cx)) / 6;
  }
  return sum;
}
const faceCount = ({ faces }: StepShape): number => new Set(faces).size;
const written = (shape: Parameters<OcctKernel['exportStep']>[0], unit: 'mm' | 'inch' = 'mm') => bytesOf(kernel.exportStep(shape, { unit }));

describe('the test parts', () => {
  it('have the faces of their CAD model, with the seams of cylinders and cones joined', () => {
    const bracket = readStep(kernel, fixture('geometry/bracket.step'));
    expect(faceCount(bracket)).toBe(10);
    // From the dimensions in reference/bracket.py.
    expect(volumeOf(bracket) / 227_496.46).toBeCloseTo(1, 4);
  });

  it('have holes that are round to 0.04 %', () => {
    const { points, triangles, faces } = readStep(kernel, fixture('geometry/bracket.step'));
    const shape = { points, triangles, faces, lostBodies: 0 };
    // The hole of radius 5 around x = 50, y = 13.
    const from = ([x, y]: Point) => Math.hypot(x - 50, y - 13);
    let [smallest, found] = [Infinity, 0];
    faces.forEach((_, t) => {
      const c = corners(shape, t);
      if (!c.every((p) => Math.abs(from(p) - 5) < 1e-3)) return;
      found++;
      for (const [p, q] of [[c[0], c[1]], [c[1], c[2]], [c[2], c[0]]] as const) smallest = Math.min(smallest, from([(p[0] + q[0]) / 2, (p[1] + q[1]) / 2, 0]));
    });
    expect(found).toBeGreaterThan(200);
    expect(smallest).toBeGreaterThan(5 * (1 - 4e-4));
  });
});

describe('seams', () => {
  const halved = (shape: Parameters<OcctKernel['exportStep']>[0], half: Parameters<OcctKernel['exportStep']>[0]) =>
    kernel.sewAndSolidify([kernel.common(shape, half), kernel.cut(shape, half)].flatMap((s) =>
      kernel.getSubShapes(s, 'face').filter((f) => {
        const c = kernel.getSurfaceCenterOfMass(f);
        return kernel.surfaceType(f) !== 'plane' || Math.abs(c.x) > 1e-6;
      })), 1e-6);

  it.each([
    ['cylinder', () => kernel.makeCylinder(5, 10), 1],
    ['cone', () => kernel.makeCone(5, 3, 10), 1],
    ['sphere', () => kernel.makeSphere(5), 1],
    ['torus', () => kernel.makeTorus(8, 2), 1],
  ] as const)('of a %s are joined', (_, make, round) => {
    const box = kernel.makeBoxFromCorners({ x: 0, y: -50, z: -50 }, { x: 50, y: 50, z: 50 });
    const file = written(halved(make(), box));
    const read = kernel.importStep(file);
    const kinds = kernel.getSubShapes(read, 'face').map((f) => kernel.surfaceType(f));
    expect(kinds.filter((k) => k !== 'plane').length).toBeGreaterThanOrEqual(2);
    const planes = kinds.filter((k) => k === 'plane').length;
    // A plane in two pieces was cut on purpose and stays so.
    expect(faceCount(readStep(kernel, file))).toBe(round + planes);
  });

  it('are none where a cylinder or a cone was divided around its axis', () => {
    const shaft = kernel.sewAndSolidify([
      ...kernel.getSubShapes(kernel.makeCylinder(5, 4), 'face').filter((f) => kernel.getSurfaceCenterOfMass(f).z < 3.9),
      ...kernel.getSubShapes(kernel.translate(kernel.makeCylinder(5, 6), 0, 0, 4), 'face').filter((f) => kernel.getSurfaceCenterOfMass(f).z > 4.1),
    ], 1e-6);
    expect(faceCount(readStep(kernel, written(shaft)))).toBe(4);
  });

  it('are none between cylinders of different radius or cones of different angle', () => {
    const step = kernel.fuse(kernel.makeCylinder(5, 10), kernel.translate(kernel.makeCylinder(4, 20), 0, 0, 5));
    expect(faceCount(readStep(kernel, written(step)))).toBe(5);
    const cones = kernel.fuse(kernel.makeCone(5, 3, 10), kernel.translate(kernel.makeCone(3, 2, 10), 0, 0, 10));
    expect(faceCount(readStep(kernel, written(cones)))).toBe(4);
    // Two equal cones, tip to tip or base to base: the second is the first in a mirror, and its axis may point the other way.
    for (const cone of [kernel.makeCone(5, 3, 10), kernel.makeCone(3, 5, 10)]) {
      const both = kernel.fuse(cone, kernel.mirror(cone, { x: 0, y: 0, z: 0 }, { x: 0, y: 0, z: 1 }));
      expect(faceCount(readStep(kernel, written(both)))).toBe(4);
    }
  });
});

describe('a file', () => {
  it('in inches comes out in millimeters', () => {
    const box = kernel.makeBox(25.4, 50.8, 76.2);
    const [mm, inch] = [readStep(kernel, written(box)), readStep(kernel, written(box, 'inch'))];
    expect(volumeOf(mm) / (25.4 * 50.8 * 76.2)).toBeCloseTo(1, 6);
    expect(volumeOf(inch) / volumeOf(mm)).toBeCloseTo(1, 6);
  });

  it('gives the same triangles in every size, and loses nothing far from the origin', () => {
    const make = (scale: number, away: number) => {
      const plate = kernel.cut(kernel.makeBox(20 * scale, 20 * scale, 5 * scale), kernel.translate(kernel.makeCylinder(4 * scale, 9 * scale), 10 * scale, 10 * scale, -scale));
      return readStep(kernel, written(kernel.translate(plate, away, 0, 0)));
    };
    const plain = make(1, 0);
    for (const [scale, away] of [[0.1, 0], [100, 0], [1, 1e5]] as const) {
      const other = make(scale, away);
      expect(other.triangles.length).toBe(plain.triangles.length);
      const moved = { ...other, points: other.points.map((p, i) => (i % 3 === 0 ? p - away : p)) };
      expect(volumeOf(moved) / scale ** 3 / volumeOf(plain)).toBeCloseTo(1, 5);
    }
  });

  it('that is damaged or without a shape is refused with a reason', () => {
    const whole = new TextDecoder().decode(fixture('geometry/bracket.step'));
    for (const text of ['ISO-10303-21;\nHEADER;', whole.slice(0, whole.length / 2), whole.replace(/DATA;[\s\S]*/, 'DATA;\nENDSEC;\nEND-ISO-10303-21;')]) {
      let error: unknown;
      try {
        readStep(kernel, bytesOf(text));
      } catch (e) {
        error = e;
      }
      expect(error).toMatchObject({ name: 'bad-input' });
    }
    expect(faceCount(readStep(kernel, fixture('geometry/bracket.step')))).toBe(10);
  });

  it('says when a body of it is missing', () => {
    const two = kernel.makeCompound([kernel.makeBox(10, 10, 10), kernel.translate(kernel.makeBox(10, 10, 10), 30, 0, 0)]);
    const whole = kernel.exportStep(two);
    expect(readStep(kernel, bytesOf(whole)).lostBodies).toBe(0);
    const cut = whole.replace(/#\d+ = CLOSED_SHELL[^;]*;/, '');
    expect(cut).not.toBe(whole);
    const read = readStep(kernel, bytesOf(cut));
    expect([read.lostBodies, faceCount(read)]).toEqual([1, 6]);
  });

  it('is recognized by its content', () => {
    expect(isStep(fixture('geometry/bracket.step'))).toBe(true);
    expect(isStep(bytesOf('\uFEFF\n ISO-10303-21;'))).toBe(true);
    expect(isStep(fixture('geometry/bracket.stl'))).toBe(false);
    expect(isStep(new ArrayBuffer(0))).toBe(false);
  });
});
