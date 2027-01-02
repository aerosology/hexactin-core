/** The supports, loads and zones of a job, as the core takes them. */
import type { LoadedCore } from './core-load';
import { issue } from './issue';
import type { CarriedMass, LoadCase } from '../../interface/cases';
import type { Block, FaceCondition, FreeMesh, GridSpec, JobSpec, OptimizePartSpec, OptimizeSpec, Vec3 } from '../../interface/protocol';

type Api = LoadedCore['api'];
type GridProblem = InstanceType<Api['GridProblem']>;
type PartProblem = InstanceType<Api['PartProblem']>;

export const badInput = (message: string): Error => issue('bad-input', message);

const place = (blocks: readonly Block[]): Float64Array => Float64Array.from(blocks.flatMap(({ min, max }) => [...min, ...max]));

/** JavaScript would silently turn -1 into 4294967295 and 2.7 into 2. */
export function whole(values: readonly number[], name: string): Uint32Array {
  const all = Uint32Array.from(values);
  if (values.some((v, i) => v !== all[i])) throw badInput(`the ${name} must be whole numbers, not ${values.join(', ')}`);
  return all;
}

export const counts = (values: Vec3): Uint32Array => whole(values, 'numbers of cells');

const ON_GRID: readonly string[] = ['fixed', 'load', 'spring', 'output', 'solid', 'void'];
const ON_PART: readonly string[] = ['fixed', 'force', 'output', 'spring', 'bolt', 'solid', 'void', 'body-force'];
const BODIES: readonly string[] = ['box', 'cylinder', 'cone', 'surface'];

/** A page may be written for a later version. */
function mustKnow(name: string, known: readonly string[]): void {
  if (!known.includes(name)) throw badInput(`this version of the core does not know "${name}", only ${known.join(', ')}`);
}

export function onGrid<T>(api: Api, { grid, material, conditions }: Pick<OptimizeSpec, 'grid' | 'material' | 'conditions'>, use: (problem: GridProblem) => T): T {
  const problem = new api.GridProblem(
    counts(grid.cells), Float64Array.from(grid.size), Float64Array.from(grid.origin), material.young, material.poisson,
  );
  try {
    for (const condition of conditions) {
      mustKnow(condition.type, ON_GRID);
      const at = place(condition.blocks);
      if (condition.type === 'fixed') problem.fix(at, ...condition.components);
      else if (condition.type === 'load') problem.load(at, Float64Array.from(condition.traction));
      else if (condition.type === 'spring') problem.spring(at, Float64Array.from(condition.stiffness));
      else if (condition.type === 'output') problem.output(at, Float64Array.from(condition.direction));
      else problem[condition.type](at);
    }
    return use(problem);
  } finally {
    problem.free();
  }
}

export function add(problem: PartProblem, condition: FaceCondition): void {
  mustKnow(condition.type, ON_PART);
  if ('body' in condition) {
    const { type, body } = condition;
    mustKnow(body.kind, BODIES);
    const isSolid = type === 'solid';
    if (body.kind === 'box') problem.zone_in_box(isSolid, Float64Array.from(body.min), Float64Array.from(body.max));
    else if (body.kind === 'surface') problem.zone_inside(isSolid, body.points, body.triangles);
    else if (body.kind === 'cone') problem.zone_in_cone(isSolid, Float64Array.from(body.from), Float64Array.from(body.to), ...body.radii);
    else problem.zone_in_cylinder(isSolid, Float64Array.from(body.from), Float64Array.from(body.to), body.radius);
    return;
  }
  if (condition.type === 'body-force') {
    problem.body_force(Float64Array.from(condition.force));
    return;
  }
  const { type, triangles } = condition;
  if (type === 'fixed') problem.fix(triangles, ...condition.components);
  else if (type === 'force') {
    const { force, per, aim, at } = condition;
    if (at && (aim || per === 'area')) throw badInput('a force with a place where it acts is a total and has no uncertain direction');
    if (at) problem.force_at(triangles, Float64Array.from(force), Float64Array.from(at));
    else if (!aim) problem.force(triangles, Float64Array.from(force), per === 'area');
    else if (aim === 'any') problem.turning_force(triangles, Float64Array.from(force), per === 'area', undefined, 0);
    else problem.turning_force(triangles, Float64Array.from(force), per === 'area', aim.normal, aim.angle);
  }
  else if (type === 'output') problem.output(triangles, Float64Array.from(condition.direction));
  else if (type === 'spring') problem.spring(triangles, Float64Array.from(condition.stiffness), condition.per === 'area');
  else if (type === 'bolt') problem.bolt(triangles, condition.head ?? undefined, ...condition.ends);
  else problem[type](triangles, condition.depth, condition.straight ?? false);
  const { within } = condition;
  if (within && 'center' in within) problem.within(Float64Array.from(within.center), within.radius);
  else if (within) problem.between(Float64Array.from(within.from), Float64Array.from(within.to));
}

/** For what does not depend on the grid. */
export function onPart<T>(api: Api, { surface, conditions, material }: Pick<OptimizePartSpec, 'surface' | 'conditions' | 'material'>, use: (problem: PartProblem) => T, grid: GridSpec = { cells: [1, 1, 1], size: [1, 1, 1], origin: [0, 0, 0] }): T {
  const problem = new api.PartProblem(surface.points, surface.triangles, counts(grid.cells), Float64Array.from(grid.size), Float64Array.from(grid.origin), material.young, material.poisson);
  try {
    for (const condition of conditions) add(problem, condition);
    return use(problem);
  } finally {
    problem.free();
  }
}

/** `use` gets mass, x, y and z of each one, and a force of 1 along x on its faces. */
export function onMasses<T>(api: Api, material: OptimizePartSpec['material'], masses: readonly CarriedMass[], use: (masses: Float64Array, pulls: PartProblem) => T): T {
  const conditions = masses.map(({ triangles, within }) => ({ type: 'force', triangles, force: [1, 0, 0], per: 'total', ...(within && { within }) }) as const);
  const none = { points: new Float64Array(), triangles: new Uint32Array() };
  return onPart(api, { surface: none, material, conditions }, (pulls) => use(Float64Array.from(masses.flatMap(({ mass, at }) => [mass, ...at])), pulls));
}

export function actTogether(problem: PartProblem, loads: readonly (Pick<LoadCase, 'forces'> & Partial<LoadCase>)[] = []): void {
  for (const { forces, weight } of loads) problem.act_together(whole(forces, 'numbers of the forces'), weight);
}
export const withoutWeight = (loads: JobSpec<'analyze-part'>['loads'] = []) => loads.map((forces) => ({ forces }));

export function onMesh(problem: PartProblem, mesh: FreeMesh): void {
  problem.on_mesh(mesh.points, mesh.cellSizes, mesh.nodes, mesh.nodeOfPoint, mesh.cellOfTriangle);
}
