/**
 * The angle bracket of the fixtures, held at its two base holes and pulled at the boss. Every kind of condition is there, so that
 * mixing any up on the way into the core changes the design.
 */
import type { GridSpec, JobSpec, OpenFileResult } from '../../../interface/protocol';

/** Mirrored in y with `symmetric`. `fixtures/jobs/` has the same for the command line: change both or none. */
export function bracketPart({ surface, faces: { ofTriangle }, mesh }: OpenFileResult, grid: GridSpec, cell: number, maxIterations: number, symmetric = false): JobSpec<'optimize-part'> {
  /** The numbers of the faces hold at 30°, and are others in the mesh file. */
  const on = (face: number) => Uint32Array.from([...ofTriangle.keys()].filter((t) => ofTriangle[t] === face));
  const mirrored: JobSpec<'optimize-part'>['conditions'] = [
    { type: 'fixed', triangles: Uint32Array.of(...on(9), ...on(10)), components: [true, true, true] },
    { type: 'force', triangles: on(11), force: [100, 0, 20], per: 'total' },
  ];
  return {
    kind: 'optimize-part',
    surface,
    grid,
    ...(mesh && { mesh: mesh.cells }),
    material: { young: 2000, poisson: 0.3 },
    symmetry: symmetric ? ['y'] : [],
    conditions: symmetric ? mirrored : [
      { type: 'fixed', triangles: on(9), components: [true, true, true] },
      { type: 'bolt', triangles: on(mesh ? 2 : 10), head: 22, ends: [true, true] },
      { type: 'force', triangles: on(11), force: [100, 0, 20], per: 'total' },
      { type: 'force', triangles: on(3), force: [0, 0, -0.1], per: 'area' },
      { type: 'spring', triangles: on(1), stiffness: [0, 5000, 0], per: 'total' },
      { type: 'spring', triangles: on(4), stiffness: [1, 0, 3], per: 'area' },
      { type: 'solid', triangles: on(5), depth: 5 },
      { type: 'void', triangles: on(8), depth: 5 },
    ],
    parameters: {
      volumeFraction: 0.4, penalty: 3, epsilon: 1e-6, filterRadius: 1.5 * cell, moveLimit: 0.05, betaInterval: 10, betaMax: 128, maxIterations, tolerance: 1e-5,
    },
  };
}
