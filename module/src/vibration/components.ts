/** Components that a part carries, as the engine can place them. */
import type { Engine, RunOptions } from '../../../interface/client';
import type { AnalyzePartSpec, FaceCondition } from '../../../interface/protocol';
import type { CarriedMass } from '../../../interface/cases';
import type { Component } from './masses';

type Force = Extract<FaceCondition, { type: 'force' }>;

type Loaded = Pick<AnalyzePartSpec, 'conditions' | 'loads'>;

const pullOn = ({ triangles, within }: CarriedMass): Force => ({ type: 'force', triangles, ...(within && { within }), force: [1, 0, 0], per: 'total' });

/** With a force on the faces of all components, a load of its own after those of the part, so that the part counts as carrying something there. */
export function withOnePull<Spec extends Loaded>(spec: Spec, components: readonly CarriedMass[]): Spec {
  if (!components.length) return spec;
  const { conditions, loads } = spec;
  const forces = conditions.flatMap(({ type }, i) => (type === 'force' ? [i] : []));
  const own = loads ?? (forces.length || conditions.some(({ type }) => type === 'body-force') ? [forces] : []);
  return { ...spec, conditions: [...conditions, ...components.map(pullOn)], loads: [...own, components.map((_, i) => conditions.length + i)] };
}

/**
 * With the share of each node of the grid: what a force of 1 on the faces is there. The engine has another part afterwards, without the forces and the
 * weight, which would be in the loads as well.
 */
export async function placeComponents(engine: Engine, part: Omit<AnalyzePartSpec, 'kind'>, components: readonly CarriedMass[], options: RunOptions<'analyze-part' | 'place-density'>): Promise<Component[]> {
  if (!components.length) return [];
  const held = part.conditions.filter(({ type }) => type !== 'force' && type !== 'body-force');
  await engine.run({ ...part, kind: 'analyze-part', conditions: [...held, ...components.map(pullOn)], loads: components.map((_, i) => [held.length + i]) }, options);
  const nodes = part.grid.cells.reduce((count, n) => count * (n + 1), 1);
  const { result: { loads } } = await engine.run({ kind: 'place-density', density: new Float32Array(nodes).fill(1), level: 0.5 }, options);
  return components.map(({ mass, at }, i) => {
    const own = loads[i] ?? new Float32Array();
    return { mass, at, shares: Float32Array.from({ length: own.length / 3 }, (_, node) => own[3 * node] ?? 0) };
  });
}

/** Whether each one has a node with material, of which `volumes` are around the nodes. */
export const areHeld = (components: readonly Component[], volumes: Float32Array): boolean => components.every(({ shares }) => shares.some((share, node) => share > 0 && (volumes[node] ?? 0) > 0));
