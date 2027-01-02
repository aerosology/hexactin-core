import type { Manifold, ManifoldToplevel } from 'manifold-3d';
import { OcctKernel } from 'occt-wasm';
import { beforeAll, describe, expect, it, vi } from 'vitest';
import type { Surface } from '../../interface/protocol';
import { bodiesOf, compact, loadCutter } from '../src/result-mesh';
import { withoutRoundHoles } from '../src/round-holes';
import { roundBodiesOf } from '../src/step-save';

vi.setConfig({ testTimeout: 30_000 }); // OpenCascade takes over 5 s on a slow computer
vi.mock('manifold-3d/manifold.wasm?url', () => ({ default: `${process.cwd()}/../node_modules/manifold-3d/manifold.wasm` }));

let cutter: ManifoldToplevel;
beforeAll(async () => {
  cutter = await loadCutter();
});

const drill = (radius: number, from: number, to: number, sides = 48): Manifold => cutter.Manifold.cylinder(to - from, radius, radius, sides).translate(0, 0, from);
function surfaceOf(solid: Manifold): Surface {
  const mesh = solid.getMesh64();
  const same = new Map(Array.from(mesh.mergeFromVert, (p, i) => [p, mesh.mergeToVert[i] ?? p] as const));
  return compact(mesh.vertProperties, mesh.triVerts.map((p) => same.get(p) ?? p));
}
/** As an STL file has them */
const rounded = ({ points, triangles }: Surface, scale = 1): Surface => ({ points: points.map((x) => Math.fround(scale * x)), triangles });
const volumeOf = (surface: Surface): number => bodiesOf(surface).reduce((sum, { volume }) => sum + volume, 0);
const block = (): Manifold => cutter.Manifold.cube([20, 16, 6]).translate(-10, -8, 0);
/** Along y */
const pipe = (sides: number): Manifold => drill(8, -10, 10, sides).subtract(drill(6, -11, 11, sides)).rotate([90, 0, 0]);
/** From, to and radius, in hundredths, the lower end first. */
const roughly = (holes: ReturnType<typeof withoutRoundHoles>['holes']) =>
  holes.map(({ from, to, radius }) => [...[from, to].sort((a, b) => a[2] - b[2]).map((p) => p.map((x) => Math.round(100 * x) + 0)), Math.round(100 * radius)]);

describe('round holes of a part of triangles', () => {
  it('are found with their place and radius, and filled', () => {
    const through = withoutRoundHoles(surfaceOf(block().subtract(drill(3, -1, 7)).translate(1, 2, 3)));
    expect(roughly(through.holes)).toEqual([[[100, 200, 300], [100, 200, 903], 300]]);
    expect(volumeOf(through.surface)).toBeCloseTo(20 * 16 * 6, 6);
    expect(through.holes[0]?.volume).toBeCloseTo(Math.PI * 9 * 6, 6);
    const blind = withoutRoundHoles(surfaceOf(block().subtract(drill(2, 2, 7, 12))));
    expect(blind.holes).toEqual([{ from: [expect.closeTo(0, 9), expect.closeTo(0, 9), 2], to: [expect.closeTo(0, 9), expect.closeTo(0, 9), 6], radius: expect.closeTo(2, 9) as number, volume: expect.closeTo(Math.PI * 4 * 4, 6) as number }]);
    expect(volumeOf(blind.surface)).toBeCloseTo(20 * 16 * 6, 6);
  });

  it('are found in any direction, in other units and in numbers of an STL file', () => {
    const turned = surfaceOf(block().subtract(drill(3, -1, 7)).rotate([31, 47, 11]));
    for (const scale of [1 / 1024, 1, 4096]) {
      const { surface, holes } = withoutRoundHoles(rounded(turned, scale));
      expect(holes).toHaveLength(1);
      expect((holes[0]?.radius ?? NaN) / scale).toBeCloseTo(3, 5);
      expect(volumeOf(surface) / scale ** 3).toBeCloseTo(20 * 16 * 6, 3);
    }
  });

  it('may follow each other', () => {
    const { surface, holes } = withoutRoundHoles(surfaceOf(block().subtract(drill(2, -1, 7)).subtract(drill(4, 4, 7))));
    expect(roughly(holes)).toEqual([[[0, 0, -2], [0, 0, 400], 200], [[0, 0, 400], [0, 0, 600], 400]]);
    expect(volumeOf(surface)).toBeCloseTo(20 * 16 * 6, 6);
  });

  it('may end in a side that is not flat', () => {
    const { surface, holes } = withoutRoundHoles(surfaceOf(pipe(64).subtract(drill(2, 0, 10))));
    // The pipe itself has a hole in its wall.
    expect(holes.map(({ radius }) => radius)).toEqual([expect.closeTo(2, 9)]);
    const [low, high] = [holes[0]?.from, holes[0]?.to].map((p) => p?.[2] ?? NaN).sort((a, b) => a - b);
    expect(low).toBeLessThan(Math.sqrt(36 - 4));
    expect(high).toBeCloseTo(8, 1);
    expect(volumeOf(surface) / (Math.PI * (64 - 36) * 20)).toBeCloseTo(1, 2);
  });

  it('leaves everything else as it is', () => {
    const slot = cutter.Manifold.hull([drill(2, -1, 7), drill(2, -1, 7).translate(3, 0, 0)]);
    const pin = drill(1, 0, 4);
    for (const solid of [
      block(),
      drill(3, 0, 6),
      block().subtract(drill(3, -1, 7, 8)),
      block().subtract(slot),
      block().subtract(drill(2, -1, 7)).subtract(drill(2, -20, 20).rotate([90, 0, 0]).translate(0, 0, 3)),
      block().subtract(drill(3, 2, 7)).add(pin),
      block().subtract(drill(3, -1, 7).scale([1, 1.05, 1])),
      block().subtract(drill(3, 2, 4)),
      block().subtract(drill(3, -1, 7).intersect(block().translate(-7.25, 0, 0))),
      // Something of the same body stands in the hole, or is right behind its oblique mouth.
      block().subtract(drill(5, 1, 3, 8)).subtract(drill(2, 2, 7)).add(drill(0.3, 1, 5)),
      block().subtract(drill(2, 0, 7).trimByPlane([0.5, 0, Math.sqrt(0.75)], 2 * Math.sqrt(0.75)))
        .subtract(cutter.Manifold.cube([11, 10, 0.5], true).rotate([0, 30, 0]).translate(0, 0, 2)),
    ]) {
      const surface = surfaceOf(solid);
      expect(withoutRoundHoles(surface)).toEqual({ surface: { points: surface.points, triangles: surface.triangles }, holes: [] });
    }
  });

  it('become true cylinders in the kernel, also where many edges end almost on them', async () => {
    const kernel = await OcctKernel.init();
    for (const [sides, turn] of [[32, 0], [32, 1], [32, 2], [64, 4]] as const) {
      const part = surfaceOf(pipe(sides).subtract(drill(2, 0, 10).rotate([0, 0, 7 * turn])).rotate([11 * turn, 0, 3 * turn]).translate(5.657, 5.657, 5.657));
      for (const surface of [part, rounded(part, 7.3)]) {
        const [solid, ...others] = roundBodiesOf(kernel, surface);
        if (solid === undefined) throw new Error('no body');
        expect([others.length, kernel.isValid(solid)]).toEqual([0, true]);
        const radii = kernel.getSubShapes(solid, 'face').map((face) => kernel.surfaceData(face)).flatMap((side) => (side.kind === 'cylinder' ? [side.radius] : []));
        expect(radii).toEqual([expect.closeTo(surface === part ? 2 : 14.6, 4)]);
        // The hole is a little wider than its polygon.
        expect(volumeOf(surface) / kernel.getVolume(solid) - 1).toBeGreaterThan(0);
        expect(volumeOf(surface) / kernel.getVolume(solid) - 1).toBeLessThan(1e-4);
      }
    }
  });
});
