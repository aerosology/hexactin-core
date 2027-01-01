/**
 * Natural frequencies, against rods and a plate whose frequencies are known: bending after
 * Timoshenko, stretching from the speed of sound, and the plate from Leissa, Vibration of Plates, NASA SP-160 (1969), table 4.45.
 */
import { expect, test } from '@playwright/test';
import type { JobSpec } from '../../../interface/protocol';
import type { Tools } from './page';

declare const topo: Tools;

test.beforeEach(async ({ page }) => {
  await page.goto('/test/browser/index.html');
  await expect(page).toHaveTitle('ready');
});

test('natural frequencies are those of rods and a plate, and units only scale them', { tag: '@single' }, async ({ page }) => {
  test.setTimeout(120_000);
  const seen = await page.evaluate(async () => {
    const engine = topo.client();
    /** 100 mm along x with this section, held at x = 0, of steel; `unit` in mm, so that the numbers are those of another unit. */
    const plate = async (width: number, height: number, cellSize: number, poisson: number, unit = 1) => {
      const { surface, faces: { ofTriangle } } = (await engine.run({ kind: 'open-file', name: 'plate.stl', bytes: topo.box([100 / unit, width / unit, height / unit]), angle: 30 })).result;
      const { grid } = (await engine.run({ kind: 'plan-grid', cellSize: cellSize / unit, symmetry: [] })).result;
      const at = (x: number) => Uint32Array.from([...ofTriangle.keys()].filter((t) => [0, 1, 2].every((c) => surface.points[3 * (surface.triangles[3 * t + c] ?? NaN)] === x)));
      const count = (grid.cells[0] + 1) * (grid.cells[1] + 1) * (grid.cells[2] + 1);
      const { result: { vibrations: all } } = await engine.run({
        kind: 'find-frequencies', surface, grid, material: { young: 210_000 * unit ** 2, poisson },
        conditions: [{ type: 'fixed', triangles: at(0), components: [true, true, true] }, { type: 'force', triangles: at(100 / unit), force: [0, 0, 1], per: 'total' }],
        // t/mm³. N are t mm/s², so in another unit the mass is in t mm per unit, for each cube of the unit.
        density: new Float32Array(count).fill(1), level: 0.5, load: 0, massDensity: 7.85e-9 * unit ** 4, masses: [],
      });
      return { hertz: all.map(({ frequency }) => frequency), moving: all.map(({ moving }) => moving) };
    };
    return { coarse: await plate(20, 10, 2.5, 0), fine: await plate(20, 10, 1.25, 0), square: await plate(10, 10, 2.5, 0), units: await plate(20, 10, 2.5, 0, 10), plate: await plate(100, 5, 1.25, 0.3) };
  });
  /** How far off, as a share of what is known. */
  const off = (found: readonly number[], known: readonly number[]) => Math.max(...known.map((f, i) => Math.abs((found[i] ?? NaN) / f - 1)));
  // Bending to both sides twice, torsion between them, and along the rod
  expect(off(seen.fine.hertz, [830.1, 1629, 5012, 6777, 8972, 12_930])).toBeLessThan(0.02);
  expect(off(seen.coarse.hertz, seen.fine.hertz)).toBeLessThan(0.02);
  // A square rod has each bending twice.
  expect(off(seen.square.hertz, [830.1, 830.1, 5012, 5012])).toBeLessThan(0.02);
  // The formula is for a thin plate; this one has a thickness of a twentieth and is a little softer.
  const thin = [3.494, 8.547, 21.44, 27.46, 31.17].map((lambda) => (lambda / (2 * Math.PI * 100 ** 2)) * Math.sqrt((210_000 * 5 ** 2) / (12 * (1 - 0.3 ** 2) * 7.85e-9)));
  expect(off(seen.plate.hertz, thin)).toBeLessThan(0.035);
  expect(off(seen.units.hertz, seen.coarse.hertz)).toBeLessThan(1e-3);

  // The shares of the mass of a slender rod: 0.613 and 0.188 for its first two bendings to each side, 8/π² along it, and none for torsion.
  const known = [[0, 0, 0.613], [0, 0.613, 0], [0, 0, 0.188], [0, 0, 0], [0, 0.188, 0], [8 / Math.PI ** 2, 0, 0]].flat();
  const apart = (found: readonly (readonly number[])[], shares: readonly number[]) => Math.max(...found.flat().map((x, i) => Math.abs(x - (shares[i] ?? NaN))));
  expect(seen.fine.moving.flat()).toHaveLength(18);
  expect(apart(seen.fine.moving, known)).toBeLessThan(0.02);
  expect(apart(seen.coarse.moving, seen.fine.moving.flat())).toBeLessThan(0.02);
  expect(apart(seen.units.moving, seen.coarse.moving.flat())).toBeLessThan(1e-3);
  // Which way each of two equal bendings goes is open, but not what both take along together.
  const both = [1, 2].map((c) => (seen.square.moving[0]?.[c] ?? NaN) + (seen.square.moving[1]?.[c] ?? NaN));
  expect(apart([both], [0.613, 0.613])).toBeLessThan(0.02);
});

test('without a solution, all that can be the reason is named', async ({ page }) => {
  const refusal = await page.evaluate(async () => {
    const engine = topo.client();
    const run = engine.run.bind(engine) as (spec: JobSpec, options?: object) => Promise<unknown>;
    // As the core answers when a part can turn, but also when a thin plate bends too easily for its solver. Only exact solutions tell.
    Object.assign(engine, { run: (spec: JobSpec, options?: object) => (spec.kind === 'displace' && spec.tolerance === undefined ? Promise.resolve({ result: { displacements: spec.forces.map(() => 'not-carried') } }) : run(spec, options)) });
    const { surface, faces: { ofTriangle } } = (await engine.run({ kind: 'open-file', name: 'plate.stl', bytes: topo.box([20, 10, 10]), angle: 30 })).result;
    const { grid } = (await engine.run({ kind: 'plan-grid', cellSize: 2.5, symmetry: [] })).result;
    const at = (x: number) => Uint32Array.from([...ofTriangle.keys()].filter((t) => [0, 1, 2].every((c) => surface.points[3 * (surface.triangles[3 * t + c] ?? NaN)] === x)));
    return topo.frequencies(engine, {
      kind: 'find-frequencies', surface, grid, material: { young: 210_000, poisson: 0.3 }, conditions: [{ type: 'fixed', triangles: at(0), components: [true, true, true] }, { type: 'force', triangles: at(20), force: [1, 0, 0], per: 'total' }],
      density: new Float32Array((grid.cells[0] + 1) * (grid.cells[1] + 1) * (grid.cells[2] + 1)).fill(1), level: 0.5, load: 0, massDensity: 7.85e-9, masses: [],
    }).then(() => null, (e: unknown) => String(e));
  });
  expect(refusal).toContain('move on its supports, hangs together too loosely or is too thin for its cells');
});
