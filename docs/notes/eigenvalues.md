# Working notes: natural frequencies and buckling

These notes supplement [Natural frequencies and buckling](../architecture/eigenvalues.md), which describes the problem, the method and its
validation. They contain what has to be known in order to change the code. Symbols are those of that page.

`module/src/vibration/` also contains what both functions share: the search (`search.ts`), the exchange with the solver (`displace.ts`) and the
computation in halves (`half.ts`, `side-by-side.ts`). For the [frequency as the goal](../architecture/frequency-goal.md) the same search exists in Rust
(`core/topo-core/src/eigen.rs`); it is meant to replace `search.ts` as soon as it covers buckling.
It needs no search of its own for each half: one goes through all ways in which the part beyond the planes may move.

## Accuracy of approximate solutions

The architecture page explains why the solver may stop each solution early. Three details are essential:

- **One exact solution is necessary.** Only an exact solution shows whether the supports hold the part. For natural frequencies this is the first
  of the initial force vectors, for buckling the displacement under the load.
- **Nodes without mass take part.** Unbalanced forces also remain at the corners of cells that contain material but contribute no mass there. If
  these nodes are left out, the search does not converge.
- **Soft springs.** On very soft supports, rounding errors in the residual forces displace the part further than the actual residual. The search
  therefore removes the components of these forces that act along the vectors it already has. In exact arithmetic they would be zero.

In all parts examined, the values agree within 0.03 % with those from exact solutions. Frequencies that are very close together are less certain:
in numerical tests with 8 to 15 frequencies within 1 to 5 % of each other, single values deviated by up to 0.5 %, but never the lowest one.

## Computation in halves

- **Both kinds of shapes are necessary.** For an angle bracket of 80 × 50 × 60 mm, the example part of the core up to version 0.19.1, the symmetric shapes alone would have given 2.2 times the correct lowest frequency and
  4 times the correct buckling factor.
- **Early termination.** The search on one half ends as soon as one of its exact eigenvalues $`\mu`$, counted from the largest, is smaller than as
  many values of all halves as are wanted. For buckling the repeated search must be completed as well. An estimate instead of an exact value is
  not sufficient; this has caused a shape to be missed.
- **Second core.** It uses half as many threads as the first one and never the graphics card. Computing the halves one after the other with all
  threads is slower. If the second core cannot start, crashes or runs out of memory, the first one takes over its halves. With a single thread
  there is no second core.
- **Buckling.** Strain and thickness are determined on the whole part. On a half, a strut that lies on the plane of symmetry would appear only
  half as thick.

## Buckling

**Correction of the bending stiffness.** The matrix $`\mathbf D`$ is part of the eigenvalue problem and not a correction of its result, because it
affects which strut buckles first. In a cell crossed by the surface, only the share common to all eight octants of the cell is applied. With the
full correction, the thin layer of material in such a cell would buckle by itself.

**End of the search.** Every search, also that for natural frequencies, gives up after 40 rounds. For natural frequencies this is an error. For
buckling, the result contains the factors found so far, and `atMost` the last estimate as an upper limit of the next one.

**Loads beside the part.** Where a load acts on a gap in the finished part, the gap is filled, as in the evaluation of the stress.

**Effect of the cell size.** The following factors belong to the same design of this angle bracket, analyzed with different cells:

| Cell size | 4 mm | 3 mm | 1.6 mm | 1.33 mm |
|---|--:|--:|--:|--:|
| Buckling factor | 1852 | 1859 | 1696 | 1649 |

The value for 4 mm is 12 % above that for 1.33 mm. The estimate from the thickness of the strut allows for 28 % there. Designs optimized
separately with these cell sizes differ by more than that.

## Display of the shapes

A surface on which a page shows a shape can lie several cells outside the part, for example after smoothing. `around.ts` therefore continues the displacement of the outermost nodes of the part to the boundary of the grid. Otherwise some
triangles of such a surface would not move.

## Computing times

Measured in Chromium in a cloud environment with 4 processors, for the same angle bracket. "Whole part" means that the symmetry was not used.

| Case | In halves | Whole part | Whole part, exact solutions |
|---|--:|--:|--:|
| Natural frequencies, cells of 1.25 mm | 3.5 s | 7 s | 23 s |
| Buckling, cells of 2.5 mm | 1.1 s | 1.3 s | 6 s |
| Buckling, cells of 1.25 mm | 15 s | 23 s | 3 min |

For a 3D beam under compression and bending with one plane of symmetry, halves reduce the time from 54 s to 38 s with 332,000 cells. With 41,000
cells they take 8 s instead of 7 s, because both cores compete for the memory.
