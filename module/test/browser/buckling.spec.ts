/**
 * Buckling, against struts whose load is known: after Euler, with the shear after Engesser
 * (S. P. Timoshenko, J. M. Gere, Theory of Elastic Stability, 2nd ed. 1961, sections 2.1 and 2.17).
 */
import { expect, test } from '@playwright/test';
import type { FaceCondition } from '../../../interface/protocol';
import type { Tools } from './page';

declare const topo: Tools;

interface Strut {
  readonly section: readonly [number, number];
  readonly cell: number;
  /** Turned so far around z and then around y, in radians, so that no face lies along the grid. */
  readonly turned?: readonly [number, number];
  readonly poisson?: number;
  /** In mm, so that the numbers are those of another unit. */
  readonly unit?: number;
  /** Its other end is free without. */
  readonly end?: 'guided';
  readonly pulled?: boolean;
  /** Where the density ends, along the height of the section, in mm; behind it the force finds nothing. */
  readonly solidTo?: number;
}

const LENGTH = 100;
const YOUNG = 210_000;
const FORCE = 1000;

test.beforeEach(async ({ page }) => {
  await page.goto('/test/browser/index.html');
  await expect(page).toHaveTitle('ready');
});

/** Factors for struts that are held at one end and pushed at the other. */
const factors = (page: import('@playwright/test').Page, struts: readonly Strut[]) => page.evaluate(async ({ struts, length, young, push }) => {
  const engine = topo.client();
  const all: { factors: number[]; atMost: number | null; thickness: number | null; tip: number[]; strain: number[] }[] = [];
  for (const { section: [width, height], cell, turned: [a, b] = [0, 0], poisson = 0.3, unit = 1, end, pulled, solidTo } of struts) {
    const turn = ([x = 0, y = 0, z = 0]: readonly number[]) => {
      const along = Math.cos(a) * x - Math.sin(a) * y;
      return [Math.cos(b) * along - Math.sin(b) * z, Math.sin(a) * x + Math.cos(a) * y, Math.sin(b) * along + Math.cos(b) * z];
    };
    const bytes = topo.box([length / unit, width / unit, height / unit]);
    const file = new DataView(bytes);
    for (let t = 0; t < 12; t++) for (let corner = 0; corner < 3; corner++) {
      const at = 84 + 50 * t + 12 + 12 * corner;
      turn([0, 4, 8].map((c) => file.getFloat32(at + c, true))).forEach((x, c) => { file.setFloat32(at + 4 * c, x, true); });
    }
    const { surface } = (await engine.run({ kind: 'open-file', name: 'strut.stl', bytes, angle: 30 })).result;
    const { grid } = (await engine.run({ kind: 'plan-grid', cellSize: cell / unit, symmetry: [] })).result;
    const axis = turn([1, 0, 0]);
    const along = (point: number) => unit * axis.reduce((sum, d, c) => sum + d * (surface.points[3 * point + c] ?? NaN), 0);
    const face = (x: number) => Uint32Array.from([...Array(surface.triangles.length / 3).keys()].filter((t) => [0, 1, 2].every((c) => Math.abs(along(surface.triangles[3 * t + c] ?? NaN) - x) < 1e-3)));
    const [fx = 0, fy = 0, fz = 0] = axis.map((d) => (pulled ? push : -push) * d);
    const conditions: FaceCondition[] = [
      { type: 'fixed', triangles: face(0), components: [true, true, true] },
      { type: 'force', triangles: face(length), force: [fx, fy, fz], per: 'total' },
      ...(end === 'guided' ? [{ type: 'fixed' as const, triangles: face(length), components: [false, true, true] as const }] : []),
    ];
    const [nx, ny, nz] = grid.cells.map((n) => n + 1) as [number, number, number];
    const density = Float32Array.from({ length: nx * ny * nz }, (_, n) => (solidTo !== undefined && Math.floor(n / (nx * ny)) * cell > solidTo ? 0 : 1));
    const { bucklings, atMost } = (await engine.run({ kind: 'find-buckling', surface, grid, material: { young: young * unit ** 2, poisson }, conditions, density, level: 0.5, load: 0 })).result;
    const last = 3 * (nx - 1);
    // The largest in the first, the middle and the last tenth of its length
    const strain = [0, 0.45, 0.9].map((from) => (bucklings[0]?.strain ?? new Float32Array(0)).reduce((most, e, n) => ((n % nx) / (nx - 1) >= from && (n % nx) / (nx - 1) <= from + 0.1 ? Math.max(most, e) : most), 0));
    all.push({ factors: bucklings.map(({ factor }) => factor), atMost, thickness: bucklings[0]?.thickness ?? null, tip: bucklings.map(({ shape }) => Math.hypot(shape[last + 1] ?? NaN, shape[last + 2] ?? NaN)), strain });
  }
  return all;
}, { struts, length: LENGTH, young: YOUNG, push: FORCE });

/** For the bending across `height`. `times`: 1/4 with a free end, 2.0457 with one that can turn but not move aside, 9/4 for the second buckling of a free one. */
function known(width: number, height: number, times = 1 / 4, poisson = 0.3): number {
  const force = (times * Math.PI ** 2 * YOUNG * width * height ** 3) / 12 / LENGTH ** 2;
  return force / (1 + force / (((YOUNG / 2 / (1 + poisson)) * width * height * 5) / 6)) / FORCE;
}

test('struts buckle at the load of Euler, even a single layer of cells, and units only scale it', async ({ page }) => {
  const square: Strut = { section: [10, 10], cell: 2.5 };
  const [one, two, four, eight, inCm, soft, flat, guided] = await factors(page, [
    { ...square, cell: 10 }, { ...square, cell: 5 }, square, { ...square, cell: 1.25 }, { ...square, unit: 10 }, { ...square, poisson: 0 },
    { section: [20, 5], cell: 2.5 }, { ...square, end: 'guided' },
  ]);
  for (const each of [one, two, four, eight]) {
    // Both ways alike
    for (const i of [0, 1]) expect(Math.abs((each?.factors[i] ?? NaN) / known(10, 10) - 1)).toBeLessThan(0.015);
    expect(each?.tip[0]).toBeGreaterThan(0.98); // of all the farthest
    // It bends as cos(πx/2l): most where it is held, hardly at the tip.
    const [held = NaN, middle = NaN, tip = NaN] = each?.strain ?? [];
    expect(middle / held).toBeGreaterThan(0.5);
    expect(middle / held).toBeLessThan(0.9);
    expect(tip / held).toBeLessThan(0.3);
  }
  expect(four?.factors.length).toBe(3);
  expect(four?.thickness).toBeNull(); // it ends on the borders of cells
  expect(Math.abs((four?.factors[2] ?? NaN) / known(10, 10, 9 / 4) - 1)).toBeLessThan(0.02);
  four?.factors.forEach((factor, i) => { expect((inCm?.factors[i] ?? NaN) / factor).toBeCloseTo(1, 3); });
  expect(Math.abs((soft?.factors[0] ?? NaN) / known(10, 10, 1 / 4, 0) - 1)).toBeLessThan(0.01);
  [known(20, 5), known(20, 5, 9 / 4), known(5, 20)].forEach((factor, i) => { expect(Math.abs((flat?.factors[i] ?? NaN) / factor - 1)).toBeLessThan(0.02); });
  expect(Math.abs((guided?.factors[0] ?? NaN) / known(10, 10, 2.0457) - 1)).toBeLessThan(0.03);
});

test('a strut across the grid comes close with four cells through it, and is too strong with fewer', async ({ page }) => {
  const strut: Strut = { section: [10, 10], cell: 2.5, turned: [0.6, 0.4] };
  const [eight, four, two] = (await factors(page, [{ ...strut, cell: 1.25 }, strut, { ...strut, cell: 5 }])).map(({ factors: [first = NaN] }) => first / known(10, 10));
  expect(Math.abs((eight ?? NaN) - 1)).toBeLessThan(0.01);
  expect(Math.abs((four ?? NaN) - 1)).toBeLessThan(0.03);
  expect(two).toBeGreaterThan(1);
  expect(two).toBeLessThan(1.1);
});

test('nothing buckles that is pulled, and a force beside the finished part finds it', async ({ page }) => {
  const [pulled, half] = await factors(page, [{ section: [10, 10], cell: 2.5, pulled: true }, { section: [10, 10], cell: 1.25, solidTo: 5 }]);
  expect(pulled?.factors).toEqual([]);
  expect(pulled?.atMost).toBeNull();
  // The force acts beside the middle of what is left, which bends it, but it buckles as if it did not; made solid at the end it is a little shorter.
  expect(half?.factors[0]).toBeGreaterThan(known(10, 5));
  expect(half?.factors[0]).toBeLessThan(1.6 * known(10, 5));
});

test('of round struts as a design has them, the value is too high by no more than the card says', async ({ page }) => {
  test.setTimeout(120_000);
  const seen = await page.evaluate(async ({ young, push }) => {
    const engine = topo.client();
    const all = [];
    const box = [40, 34, 12] as const;
    // Of 2.4 mm radius, 40 mm along x. In every layer the density falls from 1 to 0 over `soft`.
    for (const [cell, soft, lean] of [[2, 4, 0.45], [1.6, 1.6, 0.45], [1.6, 1.6, 0], [1, 1, 0.45], [1, 2, 0.45], [1, 1, 0]] as const) {
      const radius = 2.4;
      const { surface } = (await engine.run({ kind: 'open-file', name: 'box.stl', bytes: topo.box(box), angle: 30 })).result;
      const { grid } = (await engine.run({ kind: 'plan-grid', cellSize: cell, symmetry: [] })).result;
      const [nx, ny, nz] = grid.cells.map((n) => n + 1) as [number, number, number];
      const middle = (x: number) => [6.3 + Math.tan(lean) * x, 6.2] as const;
      const density = Float32Array.from({ length: nx * ny * nz }, (_, n) => {
        const [x, y, z] = [cell * (n % nx), cell * (Math.floor(n / nx) % ny), cell * Math.floor(n / (nx * ny))];
        const [my, mz] = middle(x);
        return Math.min(1, Math.max(0, 0.5 + (radius - Math.hypot((y - my) * Math.cos(lean), z - mz)) / soft));
      });
      const face = (x: number) => Uint32Array.from([...Array(surface.triangles.length / 3).keys()].filter((t) => [0, 1, 2].every((c) => surface.points[3 * (surface.triangles[3 * t + c] ?? NaN)] === x)));
      const { bucklings } = (await engine.run({
        kind: 'find-buckling', surface, grid, material: { young, poisson: 0.3 }, density, level: 0.5, load: 0,
        conditions: [
          { type: 'fixed', triangles: face(0), components: [true, true, true] },
          { type: 'force', triangles: face(box[0]), force: [-push * Math.cos(lean), -push * Math.sin(lean), 0], per: 'total', within: { center: [box[0], ...middle(box[0])], radius: radius / 2 } },
        ],
      })).result;
      const { volume } = (await engine.run({ kind: 'save-result', format: 'stl', surface, grid, density, level: 0.5, deviation: 0, held: face(0), loaded: face(box[0]), moved: [] })).result;
      const length = box[0] / Math.cos(lean);
      // Of the part as it is saved: a round section with its volume
      const euler = (Math.PI * young * (volume / length) ** 2) / 16 / length ** 2 / push;
      all.push({ cell, soft, lean, over: (bucklings[0]?.factor ?? NaN) / euler - 1, thickness: bucklings[0]?.thickness ?? Infinity });
    }
    return all;
  }, { young: YOUNG, push: FORCE });
  for (const { over, thickness } of seen) expect(over).toBeLessThan(1 / thickness ** 2);
  // Four to five cells through it
  for (const { cell, over } of seen) if (cell === 1) expect(Math.abs(over)).toBeLessThan(0.08);
});
