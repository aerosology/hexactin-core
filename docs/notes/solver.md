# Working notes: linear solvers

These notes supplement [Linear solvers](../architecture/solver.md). They contain measurements of the methods described there and details of the
computation on the graphics card. All measurements with 3 or 4 threads were made in a cloud environment.

## Multigrid cycle

Two conjugate gradient steps on the two levels below the finest one make an iteration of the solver about a third more expensive but reduce the
number of iterations. Whole runs, native, 4 threads:

| Case | Mean solver iterations, one step | Two steps | Time, one step | Two steps |
|---|--:|--:|--:|--:|
| 3D beam, 331,776 cells, 80 iterations | 32 | 12 | 206 s | 130 s |
| 3D beam, 41,472 cells, 80 iterations | 30 | 15 | 27 s | 20 s |
| 3D beam, 41,472 cells, 400 iterations | 31 | 14 | 134 s | 99 s |
| Bracket, grid of 122,880 cells (1.25 mm), 80 iterations | 32 | 24 | 54 s | 47 s |
| Bracket, cells of 1.6 mm, 80 iterations | 25 | 18 | 28 s | 27 s |

These runs had two steps on the two levels below the finest only. On all levels down to the coarsest they matter where small solid zones lie in a
part with little material: the zones are about 100,000 times stiffer than what surrounds them, and the coarser levels do not represent that. The
bracket in the table below has rings around 14 holes and 2 % material, computed as a quarter; the number of iterations grows with each finer grid.

| Case | Solver iterations, two levels | All levels |
|---|--:|--:|
| Bracket with rings, 331,000 cells (1.3 mm), first system | 113 | 62 |
| The same, 75 iterations | 3459 | 2801 |
| Bracket with rings, 2.6 million cells (0.65 mm), first system | 412 | 79 |
| Bracket with rings, 5.7 million cells (0.5 mm), first system | more than 420, stopped | 139 |
| Bracket, 122,880 cells (1.25 mm), 15 iterations | 141 | 140 |

Without the rings the first system takes 27 instead of 145 iterations (0.9 mm, two levels). In a grid of similar
extent in all directions an iteration becomes up to 10 % more expensive; on the bracket of 122,880 cells the time of the run did not change. Each
level doubles the number of visits to the next one. Where only one direction is still halved, each of these visits costs as much as one to the level
above: with 8192 × 4 × 1 cells an iteration took about 30 % longer and solving one system about 16 % (4 threads). In whole runs of long parts on
many supports, with 3000 × 8 × 8 and 6000 × 4 × 2 cells, the time did not change. On the graphics card a small level takes about as long as a large
one, so there it stays at two levels.

On a PC (32 logical processors, native) a run with small solid zones in 3 % material (712,000 cells, 40 iterations) took 171 instead of 316 s, and
the bracket of 122,880 cells 8.5 instead of 8.3 s (8 threads).

**Slender parts.** With plain matrices in single precision, the solver gave up on slender parts under bending. Parts of uniform density 0.5, held at
one end, with a load across the other end:

| Part, cells | Solver iterations, plain matrices | Now |
|---|--:|--:|
| Bar, 200 × 10 × 10 | 12 | 5 |
| Bar, 300 × 10 × 10 | more than 1000 | 5 |
| Bar, 2000 × 8 × 8 | more than 1000 | 11 |
| Plate, 200 × 120 × 2 | more than 1000 | 13 |
| Plate, 200 × 120 × 1 | more than 1000 | 41 |
| Plate, 500 × 200 × 1 | more than 1000 | 180 |
| Strip, 1000 × 20 × 1 | more than 1000 | 129 |

Two changes were necessary: the sums of the rows, and a coarsest matrix in double precision, whose smallest pivots then show whether something holds
a motion. The limit for a pivot is $`10^{-9}`$ of its diagonal entry. With $`10^{-7}`$ the bending of a bar of 1360 × 4 × 4 cells was mistaken for a
free motion, and with $`10^{-11}`$ parts that nothing holds drifted far away.

From about 750 times the thickness on, double precision reaches its limit as well. The solution for a bar of 4000 × 8 × 2 cells met the tolerance
although its displacement was 63 % too small. The comparison of the work finds such cases; in ordinary parts both values agree to
$`10^{-7}`$ or better. It does not find them if the same bar is mainly pulled: with a tension 100,000 times as large as the force across it, the
work is right and the bending is not. The comparison costs a product with the matrix, and is only made where an estimate of the rounding errors
requires it. The rough solutions of a `displace` job with a tolerance are not compared, as the caller improves them.

The matrices for the graphics card have no sums of the rows; where the card does not converge, the processor takes over. On the processor, whole runs
take about 1 % longer, and 3 % with very little material.

If there are too few levels, and on free meshes, only one step is performed. On a free mesh two steps save a quarter of the iterations but only a
tenth of the time, because most of the time is spent on assembling the matrices. If the design has come apart and a load acts on void, two steps
can require more iterations than one (120 instead of 95 in one case).

## Storage of a grid

The values of cells and nodes of a grid are stored in rows along x, divided into blocks of eight, which one vector instruction handles. Only blocks with a cell
of the part, and those with the nodes around it, have a place (`grid/layout.rs`). All others share one place that always contains 0. If the part
fills its box, this is the order of a full grid, and the results are the same bit for bit as without blocks. If it does not, sums run in
another order, and results differ in the last digits. Nothing in a loop may write to the shared place.

The coarser grids follow the same rule. Arrays outside the grid solver, such as the design, the displacement and the loads, still cover the whole
box. The graphics card also computes on the whole box: `grid/card.rs` copies the values of the blocks into it.

## Filter equation

The filter equation is solved at least three times per iteration. Its operator is evaluated plane by plane, so that neighboring cells share
partial sums. For one half of the 3D beam (82,944 cells, 4 threads, Chromium) this and the removal of [memory allocations in inner
loops](browser.md#rules-for-new-code) reduced the time of the filter from 127 to 51 ms per iteration, and that of the whole iteration from 356 to
252 ms. Parts that leave most of their grid empty benefit less.

## Plane problems

**On a grid** the direct solution requires that both planes of nodes deform alike. On curved walls, springs and forces differ by up to 0.1 %
between the planes, because they are sums over points; differences of up to 1 % are therefore accepted.

If all faces except those perpendicular to the plane are held along z, this condition is imposed at the nodes (plane strain). The compliant layer
of a [support on a face](../architecture/parts.md#loads-and-supports) is then missing. This makes the 2D disk stiffer by 1.3 % with 28,000 cells
and by 0.9 % with 230,400 cells.

**On a free mesh** `mesh/sheet.rs` finds the pairs of nodes above one another. The antisymmetric part of the displacement is only solved for once
a load requires it.

| Case | Multigrid | Direct solution |
|---|--:|--:|
| 2D beam, time per iteration, 3 threads | 93 ms | 37 ms, or 18 ms on the half permitted by the antisymmetric load |
| Half of the 2D disk on a grid, 28,000 cells, time per iteration, 3 threads | 525 ms | 33 ms |
| 2D disk on a body-fitted mesh, 26,300 cells, 400 iterations, 2 threads | 222 s | 86 s |

## Graphics card

**Distribution of the work.** The card performs the conjugate gradient iteration with its multigrid cycle (`accelerator.rs`,
`module/src/graphics-shaders.ts`). A separate worker (`graphics-worker.ts`) controls the card and accesses the shared memory of the core, while
the core waits. The solver therefore contains no asynchronous code. Without shared memory the card cannot be used.

**Data.** For a part, the card additionally receives the volume shares of the cut cells and the stiffness of springs. With a penalization exponent
other than 3 it receives the stiffness at each integration point instead of the density. These only concern the finest grid. The matrices of the
coarser grids are computed by the processor in all cases.

**Precision.**

- The iterative refinement requires 4 to 8 % more solver iterations than the processor alone, if that also takes two steps on two levels only. With
  small solid zones in little material the card needs many more, see [Multigrid cycle](#multigrid-cycle).
- The matrices of the coarser grids are stored in half precision, scaled for each node. This does not change the number of iterations and saves
  memory, which limits integrated graphics cards in particular.
- The lengths of the conjugate gradient steps on the coarser grids, however, are computed from the unrounded matrices. In a long part under
  bending, neighboring nodes move almost alike and their forces nearly cancel. With rounded values, one system of the 3D beam required 225
  iterations instead of 6.

**Memory access.** The finest grid is processed in two passes, first by cells and then by nodes. An alternative with small groups of cells in fast
local memory was 10 % faster on an Intel Iris Xe with 331,776 cells, but took twice as long with 41,472 cells and 40 times as long on the software
renderer of Chromium.

**Speed.** On an Intel Iris Xe, compared with 8 threads of its processor (i5-1235U), a whole run was 1.3 times as fast with 41,472 cells and 1.4
times as fast with 331,776 cells. With 331,776 cells, a late iteration takes 1.8 s with the card, of which about 0.7 s are spent on work that
remains on the processor. This limits the gain of any card to a factor of about 3.8 over the processor alone.

**Changing the solver.** The card is requested once when the core starts. `setGraphics` in `client.ts` therefore restarts the core. With mesh
continuation the card is transferred from the coarse to the fine grid (`Run::step` in `core/topo-geom/src/run.rs`).

**Measuring.** `npm run bench` compares processor and graphics card on the local computer, including the time of each step on the card. Chromium
on Linux only offers the card if it also uses Vulkan for drawing.
