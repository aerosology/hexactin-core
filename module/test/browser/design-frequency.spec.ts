/**
 * The natural frequency of a design and its derivative: against differences between designs, and
 * with a component beside the part against the formula of a beam with a mass at its end.
 */
import { expect, test } from '@playwright/test';
import type { Tools } from './page';

declare const topo: Tools;

test.beforeEach(async ({ page }) => {
  await page.goto('/test/browser/index.html');
  await expect(page).toHaveTitle('ready');
});

test('the frequency of a design with a component beside it, and its derivative', async ({ page }) => {
  test.setTimeout(120_000);
  const seen = await page.evaluate(async () => {
    const engine = topo.client();
    const signal = new AbortController().signal;
    /** A rod of 80 mm along x, held at x = 0, with a component `beyond` its end and `beside` its axis; `unit` in mm, so that the numbers are those of another unit. */
    const rod = async (cellSize: number, { kg, beyond, beside }: { kg: number; beyond: number; beside: number }, unit = 1) => {
      const { surface, faces: { ofTriangle } } = (await engine.run({ kind: 'open-file', name: 'rod.stl', bytes: topo.box([80 / unit, 10 / unit, 10 / unit]), angle: 30 })).result;
      const { grid } = (await engine.run({ kind: 'plan-grid', cellSize: cellSize / unit, symmetry: [] })).result;
      const at = (x: number) => Uint32Array.from([...ofTriangle.keys()].filter((t) => [0, 1, 2].every((c) => Math.abs((surface.points[3 * (surface.triangles[3 * t + c] ?? NaN)] ?? NaN) - x) < 1e-6)));
      const finished = {
        surface, grid, material: { young: 210_000 * unit ** 2, poisson: 0 },
        conditions: [{ type: 'fixed', triangles: at(0), components: [true, true, true] }, { type: 'force', triangles: at(80 / unit), force: [0, 0, 1], per: 'total' }],
      } as const;
      const analyzed = { ...finished, parameters: { penalty: 3, epsilon: 1e-6, filterRadius: 3 / unit } };
      // Masses as in frequencies.spec.ts
      const components = [{ mass: kg * 1e-3 * unit, at: [(80 + beyond) / unit, (5 + beside) / unit, 5 / unit], triangles: at(80 / unit) }] as const;
      const mass = 7.85e-9 * unit ** 4;
      const frequencies = await topo.designFrequencies(engine, { ...analyzed, components, density: mass });
      await engine.run({ ...analyzed, kind: 'analyze-part' });
      const of = async (design: Float64Array<ArrayBuffer>, beta: number) => {
        const { density } = (await engine.run({ kind: 'evaluate', design, beta })).result;
        return frequencies.of(density, signal);
      };
      const nodes = grid.cells.reduce((all, n) => all * (n + 1), 1);
      const whole = async () => (await engine.run({ kind: 'find-frequencies', ...finished, masses: components, massDensity: mass, load: 0, level: 0.5, density: new Float32Array(nodes).fill(1) })).result.vibrations;
      return { of, whole, cells: grid.cells[0] * grid.cells[1] * grid.cells[2], dispose: () => { frequencies.dispose(); } };
    };
    const full = async (...of: Parameters<typeof rod>) => {
      const one = await rod(...of);
      const design = await one.of(new Float64Array(one.cells).fill(1), 1);
      const finished = (await one.whole()).map(({ frequency }) => frequency);
      one.dispose();
      return { design: design.frequency, finished };
    };
    const heavy = { kg: 5, beyond: 30, beside: 0 };
    const [coarse, fine, units, aside] = [await full(2.5, heavy), await full(1.25, heavy), await full(2.5, heavy, 10), await full(2.5, { ...heavy, beside: 40 })];

    const one = await rod(2.5, { kg: 0.05, beyond: 10, beside: 15 });
    const uneven = (by: number, n: number) => Float64Array.from({ length: one.cells }, (_, i) => 0.55 + 0.35 * Math.sin(i * i) + by * Math.sin(n * i + n));
    const from = await one.of(uneven(0, 0), 2);
    const rounds = [from.rounds];
    const slopes = [];
    const step = 0.01;
    for (const n of [0.013, 0.4, 2]) {
      const [less, more] = [await one.of(uneven(-step, n), 2), await one.of(uneven(step, n), 2)];
      rounds.push(less.rounds, more.rounds);
      slopes.push([from.derivative.reduce((sum, x, i) => sum + x * Math.sin(n * i + n), 0) / from.level, (more.level - less.level) / (2 * step) / from.level]);
    }
    one.dispose();
    return { coarse, fine, units, aside, slopes, rounds, above: from.level * (2 * Math.PI * from.frequency) ** 2 };
  });
  // A mass far heavier than the rod, which bends and shears: δ = ((L + d)³ - d³) / 3 E I + L / κ G A
  const [young, area, inertia] = [210_000, 100, 10 ** 4 / 12];
  const gives = (110 ** 3 - 30 ** 3) / (3 * young * inertia) + 80 / ((5 / 6) * (young / 2) * area);
  const known = Math.sqrt(1 / (gives * (5e-3 + 0.2357 * 7.85e-9 * 8000))) / (2 * Math.PI);
  for (const { design, finished } of [seen.coarse, seen.fine]) {
    expect(Math.abs(design / known - 1)).toBeLessThan(0.02);
    expect(Math.abs((finished[0] ?? NaN) / design - 1)).toBeLessThan(2e-3);
  }
  expect(Math.abs(seen.units.design / seen.coarse.design - 1)).toBeLessThan(1e-3);
  expect(seen.aside.design).toBeLessThan(0.99 * seen.coarse.design);
  expect(seen.above).toBeGreaterThan(1);
  for (const [derivative = NaN, difference = NaN] of seen.slopes) expect(Math.abs(derivative - difference)).toBeLessThan(0.02 * Math.abs(difference) + 1e-3);
});
