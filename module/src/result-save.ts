import { issue } from './issue';
import type { RunningJob } from './jobs';
import type { SaveResultResult, SaveResultSpec, Surface } from '../../interface/protocol';
import type { Struts } from '../../interface/struts';
import { cutResult, loadCutter, stlOf } from './result-mesh';
import { tidy } from './result-tidy';
import { kernelIssue, loadKernel } from './step-file';
import { cutWithPart, solidOf, type StrutFaces } from './step-save';

/** A JavaScript string ends at 512 MB. STEP takes about 2.7 kB per free face, the surface for OpenCascade 0.5 kB per triangle. */
const MOST = { faces: 170_000, triangles: 700_000 };
const tooLarge = () => issue('bad-input', 'the file would become too large. Allow a larger deviation, or save as STL');

export async function createSaving({ format, surface: part, deviation, held, loaded, moved, pockets = [], bytes: original, struts }: SaveResultSpec, resultOf: () => Surface, facesOf: (around: Surface, struts: Struts) => StrutFaces): Promise<RunningJob> {
  // The libraries are not kept: their memory cannot shrink.
  const [cutter, kernel] = await Promise.all([loadCutter(), format === 'step' ? loadKernel() : null]);
  let fraction = 0;
  let result: SaveResultResult | undefined;

  function* work(): Generator<number, SaveResultResult> {
    const around = resultOf();
    if (around.triangles.length === 0) throw issue('bad-input', 'nothing of the result is dense enough yet: let it compute longer');
    yield 0.05;
    const ofStruts = kernel && struts ? facesOf(around, struts) : null;
    const cut = cutResult(cutter, { result: around, part, deviation: ofStruts ? 0 : deviation, held, loaded, moved, pockets });
    const { surface, kept, loose, joined, faces } = cut;
    const about = { kind: 'save-result', volume: kept.reduce((sum, { volume }) => sum + volume, 0), bodies: kept.length, loose: loose.length, joined, faces } as const;
    if (!kernel) return { ...about, bytes: new Uint8Array(stlOf(tidy(surface, kept.flatMap(({ shells }) => shells.flat())))) };
    const ofResult = ofStruts ? ofStruts.surface.triangles.length / 3 : faces.ofResult;
    const ofPart = original ? 0 : ofStruts ? part.triangles.length / 3 : faces.ofPart;
    if (ofResult + ofPart > MOST.faces || (!ofStruts && cut.uncut.triangles.length / 3 > MOST.triangles)) throw tooLarge();
    yield 0.1;
    const shape = original || ofStruts ? yield* cutWithPart(kernel, original ?? part, cut, pockets, ofStruts) : solidOf(kernel, surface, kept);
    // A body may have kept all its triangles.
    const count = kernel.subShapeCount(shape, 'face');
    if (count > MOST.faces) throw tooLarge();
    yield 0.9;
    return { ...about, ...(ofStruts && { faces: { ofResult: count, ofPart: 0 }, bodies: kernel.subShapeCount(shape, 'solid') }), bytes: new TextEncoder().encode(kernel.exportStep(shape)) };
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
