/** A box on four feet with two loads, for the message and for the command line. */
import type { Surface, Vec3 } from '../../../interface/protocol';

const SIZE: Vec3 = [40, 40, 60];

/** Binary */
export function stl({ points, triangles }: Surface): Uint8Array {
  const bytes = new DataView(new ArrayBuffer(84 + (50 * triangles.length) / 3));
  bytes.setUint32(80, triangles.length / 3, true);
  triangles.forEach((point, i) => {
    for (let d = 0; d < 3; d++) bytes.setFloat32(84 + 50 * Math.floor(i / 3) + 12 * (1 + (i % 3)) + 4 * d, points[3 * point + d] ?? NaN, true);
  });
  return new Uint8Array(bytes.buffer);
}

/** The command line writes neither a name nor normals. */
export function pointsOf(bytes: Uint8Array): string {
  const count = (bytes.length - 84) / 50;
  return Array.from({ length: count }, (_, i) => Buffer.from(bytes.slice(96 + 50 * i, 132 + 50 * i)).toString('hex')).join('\n');
}

export const box: Surface = {
  points: Float64Array.from({ length: 24 }, (_, i) => ((Math.floor(i / 3) >> (i % 3)) & 1) * (SIZE[i % 3] ?? NaN)),
  triangles: Uint32Array.from([[0, 2, 3, 1], [4, 5, 7, 6], [0, 1, 5, 4], [2, 6, 7, 3], [0, 4, 6, 2], [1, 3, 7, 5]].flatMap(([a = 0, b = 0, c = 0, d = 0]) => [a, b, c, a, c, d])),
};
export const [bottom, top] = [{ faces: [0], triangles: Uint32Array.of(0, 1) }, { faces: [1], triangles: Uint32Array.of(2, 3) }];
export const conditions = [
  ...[[6, 6], [34, 6], [6, 34], [34, 34]].map(([x = 0, y = 0]) => ({ type: 'fixed', ...bottom, components: [true, true, true], within: { center: [x, y, 0], radius: 4 } })),
  ...[[0, 0, -100], [10, 0, 0]].map((force) => ({ type: 'force', ...top, force, per: 'total', within: { center: [20, 20, 60], radius: 4 } })),
];
/** For a job file */
export const onFaces = conditions.map((condition) => ({ ...condition, triangles: undefined }));
