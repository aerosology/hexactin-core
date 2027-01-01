/** What the core says of a part that was opened, as the messages have it. */
import type { LoadedCore } from './core-load';
import type { Faces, GridSpec, Hole, LengthUnit, OpenFileResult, PartMesh, Surface, SurfaceRepair, Vec3 } from '../../interface/protocol';

export type OpenPart = NonNullable<ReturnType<InstanceType<LoadedCore['api']['OpenFileJob']>['take']>>;
export type GridPlan = ReturnType<OpenPart['plan']>;

export function facesOf(part: OpenPart, angle: number): Faces {
  const faces = part.faces(angle);
  try {
    return { ofTriangle: faces.of_triangle(), areas: faces.areas(), edges: faces.edges() };
  } finally {
    faces.free();
  }
}

const triple = ([x = NaN, y = NaN, z = NaN]: Float64Array): Vec3 => [x, y, z];
export const gridOf = (plan: GridPlan): GridSpec => ({ cells: triple(plan.grid_cells()), size: triple(plan.size()), origin: triple(plan.origin()) });

export const holesOf = (numbers: Float64Array): Hole[] =>
  Array.from({ length: numbers.length / 19 }, (_, i) => {
    const [axis = 0, x = NaN, y = NaN, z = NaN, radius = NaN, low = NaN, high = NaN, flatLow, flatHigh, ...rest] = numbers.subarray(19 * i);
    const [wideLow = NaN, rimLow = NaN, wideHigh = NaN, rimHigh = NaN, coneLow, coneHigh, sunkLow, sunkHigh, startLow = NaN, startHigh = NaN] = rest;
    return {
      axis: axis as Hole['axis'], center: [x, y, z], radius, ends: [low, high],
      flat: [flatLow === 1, flatHigh === 1], rims: [{ radius: wideLow, at: rimLow }, { radius: wideHigh, at: rimHigh }],
      cones: [coneLow === 1, coneHigh === 1], sunk: [sunkLow === 1, sunkHigh === 1], whole: [startLow, startHigh],
    };
  });

/** `around`: the part that the grid shows. */
export function meshOf(part: OpenPart, around = part, layer = false): PartMesh {
  const plan = part.mesh_grid(around, layer);
  try {
    return {
      cells: {
        points: part.mesh_points(),
        cellSizes: part.mesh_cell_sizes(),
        nodes: part.mesh_nodes(),
        nodeOfPoint: part.node_of_point(),
        cellOfTriangle: part.cell_of_triangle(),
      },
      nodes: part.mesh_used_nodes(),
      volume: part.mesh_volume(),
      memory: part.mesh_memory(),
      grid: gridOf(plan),
    };
  } finally {
    plan.free();
  }
}

export const surfaceOf = (part: OpenPart): Surface => ({ points: part.points(), triangles: part.triangles() });

function repairOf(part: OpenPart): SurfaceRepair | undefined {
  const repair = part.repair();
  if (!repair) return undefined;
  try {
    return {
      removed: repair.removed(), joined: repair.joined(), holes: repair.holes(), holeArea: repair.hole_area(), cracks: repair.cracks(),
      separated: repair.separated(), places: repair.places(),
    };
  } finally {
    repair.free();
  }
}

export function describe(part: OpenPart, faces: Faces, lostBodies: number): OpenFileResult {
  const [x0 = NaN, y0 = NaN, z0 = NaN, x1 = NaN, y1 = NaN, z1 = NaN] = part.bounds();
  const repair = repairOf(part);
  return {
    kind: 'open-file',
    format: part.format() as OpenFileResult['format'],
    surface: surfaceOf(part),
    faces,
    report: {
      min: [x0, y0, z0],
      max: [x1, y1, z1],
      area: part.area(),
      volume: part.volume() ?? null,
      bodies: part.bodies(),
      unit: part.unit() as LengthUnit,
      dropped: part.dropped(),
      turned: part.turned(),
      openEdges: part.open_edges(),
      crowdedEdges: part.crowded_edges(),
      twistedEdges: part.twisted_edges(),
    },
    lostBodies,
    mesh: part.has_mesh() ? meshOf(part) : null,
    ...(repair && { repair }),
  };
}
