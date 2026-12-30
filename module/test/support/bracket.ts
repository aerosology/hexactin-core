/**
 * The bracket of the fixtures, held at its two holes for screws and pulled at the one for a pin. Every kind of condition is there, so that
 * mixing any up on the way into the core changes the design.
 */
import type { GridSpec, JobSpec, OpenFileResult } from '../../../interface/protocol';

/** Mirrored in y with `symmetric`. `fixtures/jobs/` has the same for the command line: change both or none. */
export function bracketPart({ surface, faces: { ofTriangle }, mesh }: OpenFileResult, grid: GridSpec, cell: number, maxIterations: number, symmetric = false): JobSpec<'optimize-part'> {
  /** The numbers of the faces at 30°: the walls of the holes for screws and pin, the floor of the last one, and the sides across x and y. */
  const { screws, pin, floor, x, y } = mesh
    ? { screws: [1, 2], pin: 7, floor: 9, x: [8, 4], y: [5, 6] } as const
    : { screws: [8, 9], pin: 0, floor: 1, x: [2, 7], y: [3, 6] } as const;
  const on = (face: number) => Uint32Array.from([...ofTriangle.keys()].filter((t) => ofTriangle[t] === face));
  const mirrored: JobSpec<'optimize-part'>['conditions'] = [
    { type: 'fixed', triangles: Uint32Array.of(...on(screws[0]), ...on(screws[1])), components: [true, true, true] },
    { type: 'force', triangles: on(pin), force: [100, 0, 20], per: 'total' },
  ];
  return {
    kind: 'optimize-part',
    surface,
    grid,
    ...(mesh && { mesh: mesh.cells }),
    material: { young: 2000, poisson: 0.3 },
    symmetry: symmetric ? ['y'] : [],
    conditions: symmetric ? mirrored : [
      { type: 'fixed', triangles: on(screws[0]), components: [true, true, true] },
      { type: 'bolt', triangles: on(screws[1]), head: 22, ends: [true, true] },
      { type: 'force', triangles: on(pin), force: [100, 0, 20], per: 'total' },
      { type: 'force', triangles: on(x[0]), force: [0, 0, -0.1], per: 'area' },
      { type: 'spring', triangles: on(y[0]), stiffness: [0, 5000, 0], per: 'total' },
      { type: 'spring', triangles: on(y[1]), stiffness: [1, 0, 3], per: 'area' },
      { type: 'solid', triangles: on(floor), depth: 5 },
      { type: 'void', triangles: on(x[1]), depth: 5 },
    ],
    parameters: {
      volumeFraction: 0.4, penalty: 3, epsilon: 1e-6, filterRadius: 1.5 * cell, moveLimit: 0.05, betaInterval: 10, betaMax: 128, maxIterations, tolerance: 1e-5,
    },
  };
}
