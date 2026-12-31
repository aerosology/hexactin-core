import { issue } from './issue';
import type { RunningJob } from './jobs';
import type { SaveResultResult, SaveResultSpec, Surface } from '../../interface/protocol';
import { cutResult, loadCutter, stlOf } from './result-mesh';
import { tidy } from './result-tidy';
import { kernelIssue, loadKernel } from './step-file';
import { cutWithOriginal, solidOf } from './step-save';

/** A JavaScript string ends at 512 MB. STEP takes about 2.7 kB per free face, the surface for OpenCascade 0.5 kB per triangle. */
const MOST = { faces: 170_000, triangles: 700_000 };
const tooLarge = () => issue('bad-input', 'the file would become too large. Allow a larger deviation, or save as STL');

export async function createSaving({ format, surface: part, deviation, held, loaded, moved, pockets = [], bytes: original }: SaveResultSpec, resultOf: () => Surface): Promise<RunningJob> {
  // The libraries are not kept: their memory cannot shrink.
  const [cutter, kernel] = await Promise.all([loadCutter(), format === 'step' ? loadKernel() : null]);
  let fraction = 0;
  let result: SaveResultResult | undefined;

  function* work(): Generator<number, SaveResultResult> {
    const around = resultOf();
    if (around.triangles.length === 0) throw issue('bad-input', 'nothing of the result is dense enough yet: let it compute longer');
    yield 0.05;
    const cut = cutResult(cutter, { result: around, part, deviation, held, loaded, moved, pockets });
    const { surface, kept, loose, joined, faces } = cut;
    const about = { kind: 'save-result', volume: kept.reduce((sum, { volume }) => sum + volume, 0), bodies: kept.length, loose: loose.length, joined, faces } as const;
    if (!kernel) return { ...about, bytes: new Uint8Array(stlOf(tidy(surface, kept.flatMap(({ shells }) => shells.flat())))) };
    if (faces.ofResult + (original ? 0 : faces.ofPart) > MOST.faces || cut.uncut.triangles.length / 3 > MOST.triangles) {
      throw tooLarge();
    }
    yield 0.1;
    const shape = original ? yield* cutWithOriginal(kernel, original, cut, pockets) : solidOf(kernel, surface, kept);
    // A body may have kept all its triangles.
    if (kernel.subShapeCount(shape, 'face') > MOST.faces) throw tooLarge();
    yield 0.9;
    return { ...about, bytes: new TextEncoder().encode(kernel.exportStep(shape)) };
  }

  const steps = work();
  return {
    step() {
      try {
        const { done, value } = steps.next();
        if (done) result = value;
        else fraction = value;
        return done ?? false;
      } catch (e) {
        throw kernelIssue(e, 'OpenCascade cannot make a solid of this result');
      }
    },
    progress: () => ({ fraction }),
    result() {
      if (!result) throw new Error('there is no file');
      return result;
    },
    end: () => undefined,
  };
}
