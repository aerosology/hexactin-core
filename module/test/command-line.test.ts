/** The command line and the module write the same bytes for the same job. */
import { execFile, execFileSync } from 'node:child_process';
import { mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { promisify } from 'node:util';
import { afterAll, beforeAll, beforeEach, describe, expect, it, vi } from 'vitest';
import type { CarriedMass, CasesOfPart, LoadCase } from '../../interface/cases';
import { shownFrom, type FaceCondition, type JobKind, type JobResult, type JobSpec, type OptimizeParameters, type Pocket, type Symmetry } from '../../interface/protocol';
import * as api from '../src/wasm/single/topo_wasm';
import { box, conditions as onBox, stl } from './support/box-job';
import { startEngine } from './support/start-engine';

vi.setConfig({ testTimeout: 180_000, hookTimeout: 300_000 }); // builds the command line if it is not there yet
vi.mock('manifold-3d/manifold.wasm?url', () => ({ default: `${process.cwd()}/../node_modules/manifold-3d/manifold.wasm` }));

const pathOf = (from: string) => fileURLToPath(new URL(`../../${from}`, import.meta.url));
const bytesOf = (path: string) => new Uint8Array(readFileSync(path));

/** A body of the same name in the folder of the job */
interface InFile { readonly type: 'solid' | 'void'; readonly body: { readonly kind: 'file'; readonly file: string } }
type OnFaces<C> = C extends { readonly triangles: Uint32Array } ? Omit<C, 'triangles'> & { readonly faces: readonly number[] } : C;
interface Job {
  readonly cellSize: number;
  readonly angle: number;
  readonly material: { readonly young: number; readonly poisson: number };
  readonly symmetry?: readonly Symmetry[];
  readonly conditions: readonly (OnFaces<FaceCondition> | InFile)[];
  readonly parameters: OptimizeParameters;
  readonly cases?: readonly LoadCase[];
  readonly worst?: boolean;
  readonly vibration?: Omit<NonNullable<CasesOfPart['vibration']>, 'masses'> & { readonly masses: readonly (Omit<CarriedMass, 'triangles'> & { readonly faces: readonly number[] })[] };
}

let folder: string;
let memory: WebAssembly.Memory;
let engine: Awaited<ReturnType<typeof startEngine>>;
beforeAll(() => {
  folder = mkdtempSync(join(tmpdir(), 'hexactine-'));
  execFileSync('cargo', ['build', '--quiet', '--profile', 'test', '--package', 'topo-cli'], { cwd: pathOf('core') });
  ({ memory } = api.initSync({ module: readFileSync(new URL('../src/wasm/single/topo_wasm_bg.wasm', import.meta.url)) }));
});
beforeEach(async () => {
  engine = await startEngine({ api, memory, build: 'single', threads: 1, cancelWord: null });
});
afterAll(() => {
  rmSync(folder, { recursive: true });
});

let id = 0;
async function run<K extends JobKind>(spec: JobSpec<K> & { readonly kind: K }): Promise<JobResult<K>> {
  // An optimization waits until its densities were looked at.
  engine.whilePausing(() => {
    engine.send({ type: 'density-read', id });
  });
  const end = await engine.finish(++id, { type: 'start', id, spec });
  if (end?.type !== 'done') throw new Error(JSON.stringify(end));
  return end.result;
}

const fixture = (name: string) => JSON.parse(readFileSync(pathOf(`fixtures/jobs/${name}.json`), 'utf8')) as Job;
const symmetric = fixture('bracket-symmetric');
/** Large cells, so that one thread is enough. */
const coarse = (job: Job, cellSize: number): Job => ({ ...job, cellSize, parameters: { ...job.parameters, filterRadius: 1.5 * cellSize } });
const jobs: readonly (readonly [string, Job])[] = [
  ['with a bolt, springs and zones', coarse(fixture('bracket'), 4)],
  ['with a symmetry', coarse(symmetric, 4)],
  ['under its own weight', coarse({
    ...symmetric, conditions: [...symmetric.conditions, { type: 'body-force', force: [0, 0, -1e-3] }, { type: 'solid', faces: [4], depth: 8 }],
  }, 5)],
  ['with the head of a bolt inside of its hole', coarse({
    ...symmetric, symmetry: [], parameters: { ...symmetric.parameters, volumeFraction: 0.6, solverTolerance: 1e-6 }, conditions: [
      { type: 'fixed', faces: [8], components: [true, true, true] },
      { type: 'bolt', faces: [9], head: 16, ends: [true, true], within: { from: [50, 37, 0], to: [50, 37, 40] } },
      { type: 'force', faces: [0], force: [100, 0, 20], per: 'total' },
      { type: 'solid', faces: [0, 8, 9], depth: 8 },
    ],
  }, 6)],
  ['with something heavy on two holes and with obstacles', coarse({
    ...symmetric, conditions: [
      { type: 'fixed', faces: [0], components: [true, true, true] },
      { type: 'force', faces: [8, 9], force: [0, 0, -60], per: 'total', at: [70, 25, 85] },
      { type: 'void', body: { kind: 'cone', from: [30, 25, 0], to: [30, 25, 30], radii: [12, 4] } },
      { type: 'void', body: { kind: 'file', file: 'obstacle.stl' } },
    ],
  }, 5)],
  // The plane of symmetry keeps the first and reverses the second.
  ['with load cases', coarse({
    ...symmetric, conditions: [
      { type: 'fixed', faces: [8, 9], components: [true, true, true] },
      { type: 'force', faces: [0], force: [100, 0, 20], per: 'total' },
      { type: 'force', faces: [0], force: [0, 40, 0], per: 'total' },
    ], cases: [{ weight: 1, forces: [1] }, { weight: 2, forces: [2] }],
  }, 5)],
  ['for the worst load case', coarse({
    ...symmetric, conditions: [
      { type: 'fixed', faces: [8, 9], components: [true, true, true] },
      { type: 'force', faces: [0], force: [100, 0, 20], per: 'total' },
      { type: 'force', faces: [0], force: [0, 40, 0], per: 'total' },
      { type: 'body-force', force: [0, 0, -1e-3] },
    ], cases: [{ weight: 1, forces: [1] }, { weight: 2, forces: [2] }], worst: true,
  }, 5)],
  ['light and safe in each load case', coarse({
    ...symmetric, parameters: { ...symmetric.parameters, volumeFraction: 1, maxStress: 2, betaInterval: 3, keepsBest: true }, conditions: [
      { type: 'fixed', faces: [8, 9], components: [true, true, true] },
      { type: 'force', faces: [0], force: [100, 0, 20], per: 'total' },
      { type: 'force', faces: [0], force: [0, 40, 0], per: 'total' },
    ], cases: [{ weight: 1, forces: [1] }, { weight: 2, forces: [2] }],
  }, 5)],
  ['safe in each load case and as fast as asked for with a device', coarse({
    ...symmetric, parameters: { ...symmetric.parameters, volumeFraction: 1, maxStress: 2, betaInterval: 3, keepsBest: true }, conditions: [
      { type: 'fixed', faces: [8, 9], components: [true, true, true] },
      { type: 'force', faces: [0], force: [100, 0, 20], per: 'total' },
      { type: 'force', faces: [0], force: [0, 40, 0], per: 'total' },
    ], cases: [{ weight: 1, forces: [1] }, { weight: 2, forces: [2] }],
    vibration: { massDensity: 1.2e-9, leastFrequency: 60, masses: [{ faces: [0], mass: 2e-4, at: [70, 25, 85] }] },
  }, 5)],
];

/** Of a file with values: each load case has its own */
const ofLoad = (path: string, load: number, { cases }: Job) => (cases ? path.replace('.vtu', `-${String(load + 1)}.vtu`) : path);

/** A wedge, symmetric like the bracket */
function obstacle(): string {
  const [a, b, c, d, e, f] = ['60 15 15', '90 15 15', '90 15 45', '60 35 15', '90 35 15', '90 35 45'];
  const triangles = [[a, b, c], [d, f, e], [a, d, e], [a, e, b], [b, e, f], [b, f, c], [a, c, f], [a, f, d]];
  return `solid\n${triangles.map((t) => `facet normal 0 0 0\nouter loop\n${t.map((p) => `vertex ${p}\n`).join('')}endloop\nendfacet\n`).join('')}endsolid\n`;
}

describe('a job', () => {
  it.each(jobs)('%s has the same stress and displacement in the browser and on the command line', async (name, job) => {
    const [file, stl, evaluated, recalculated] = ['json', 'stl', 'evaluated.vtu', 'recalculated.vtu'].map((end) => join(folder, `${name}.${end}`)) as [string, string, string, string];
    writeFileSync(join(folder, 'obstacle.stl'), obstacle());
    writeFileSync(file, JSON.stringify({ ...job, file: pathOf('fixtures/geometry/bracket.stl') }));
    const natively = promisify(execFile)(pathOf('core/target/debug/hexactine'), ['optimize', file, stl, '--evaluate', evaluated, '--recalculate', recalculated, '--threads', '2']);

    // Before the part, which is the one that the engine keeps
    const { surface: inFile } = await run({ kind: 'open-file', name: 'obstacle.stl', bytes: bytesOf(join(folder, 'obstacle.stl')).buffer, angle: job.angle });
    const bytes = bytesOf(pathOf('fixtures/geometry/bracket.stl')).buffer;
    const { surface, faces: { ofTriangle } } = await run({ kind: 'open-file', name: 'bracket.stl', bytes, angle: job.angle });
    const trianglesOf = (faces: readonly number[]) => Uint32Array.from([...ofTriangle.keys()].filter((t) => faces.includes(ofTriangle[t] ?? NaN)));
    const symmetry = job.symmetry ?? [];
    const { grid } = await run({ kind: 'plan-grid', cellSize: job.cellSize, symmetry });
    const conditions = job.conditions.map((c) => ('body' in c && c.body.kind === 'file' ? { ...c, body: { kind: 'surface', ...inFile } } : 'faces' in c ? (({ faces, ...rest }) => ({ ...rest, triangles: trianglesOf(faces) }))(c) : c)) as FaceCondition[];
    const { material, parameters, cases, worst } = job;
    const vibration = job.vibration && { ...job.vibration, masses: job.vibration.masses.map(({ faces, ...mass }) => ({ ...mass, triangles: trianglesOf(faces) })) };
    const { density, frequency, deformation, deformations = [deformation] } = await run({ kind: 'optimize-part', surface, grid, material, conditions, symmetry, parameters, ...(cases && { cases }), ...(cases && !vibration && { mirrorEach: true }), ...(worst && { worst }), ...(vibration && { vibration }) });
    const { stdout } = await natively;
    if (vibration) expect(stdout).toContain(`slowest natural frequency of the finished part ${frequency?.toFixed(6) ?? ''}\n`);
    expect(deformations).toHaveLength(cases?.length ?? 1);
    for (const [load, found] of deformations.entries()) {
      if (typeof found !== 'object') throw new Error(found);
      const { stress, displacement } = found;
      const onGrid = await run({ kind: 'save-mesh', format: 'vtu', surface, grid, density, stress, displacement });
      expect(Buffer.compare(onGrid.bytes, bytesOf(ofLoad(evaluated, load, job)))).toBe(0);
    }

    const pockets: Pocket[] = [];
    for (const c of conditions) {
      if (c.type !== 'bolt' || !c.within || !('from' in c.within) || c.head === null) continue;
      const { holes: [hole] } = await run({ kind: 'find-holes', surface, triangles: c.triangles, within: c.within });
      if (!hole) throw new Error('the bolt has a hole');
      const [x, y] = hole.center;
      pockets.push({ from: [x, y, hole.ends[1]], to: [x, y, hole.whole[1]], radius: c.head / 2 });
    }
    const weighs = conditions.some((c) => c.type === 'body-force');
    const on = (...types: FaceCondition['type'][]) => Uint32Array.from(conditions.flatMap((c) => ('triangles' in c && types.includes(c.type) ? [...c.triangles] : [])));
    for (const load of deformations.keys()) {
      const acting = conditions.filter((c, n) => c.type !== 'force' || !cases || cases[load]?.forces.includes(n));
      const again = await run({
        kind: 'recalculate', surface, grid, density, level: shownFrom(density), deviation: 0.025 * job.cellSize, held: on('fixed', 'spring', 'bolt'), loaded: on('force', ...(weighs ? ['solid' as const] : [])), moved: [],
        ...(pockets.length && { pockets }), material, conditions: acting, cellSize: job.cellSize,
      });
      const alongSurface = await run({ kind: 'save-mesh', format: 'vtu', mesh: again.mesh.cells, stress: again.mesh.stress, displacement: again.mesh.displacement });
      expect(Buffer.compare(alongSurface.bytes, bytesOf(ofLoad(recalculated, load, job)))).toBe(0);
    }
  });
});

it('a part under all forces together has its deformation also with an empty list of load cases', async () => {
  const { surface } = await run({ kind: 'open-file', name: 'box.stl', bytes: new Uint8Array(stl(box)).buffer, angle: 30 });
  const { grid } = await run({ kind: 'plan-grid', cellSize: 4, symmetry: [] });
  const { material, parameters } = symmetric;
  const result = await run({
    kind: 'optimize-part', surface, grid, material, conditions: onBox as unknown as FaceCondition[], symmetry: [], parameters: { ...parameters, maxIterations: 1, filterRadius: 6, maxStress: 20 },
    cases: [], vibration: { massDensity: 1e-9, masses: [], leastFrequency: 50 },
  });
  expect(result).toMatchObject({ deformation: { stress: {}, displacement: {} } });
  expect(result).not.toHaveProperty('deformations');
});
