# Notes: The solver

> **Working notes for whoever changes the code:** dense, with measurements and exceptions. For the methods read [solver.md](../architecture/solver.md).

## Grids of cubes and free meshes

**Struts and coarser grids** (`cycle_twice` in `grid/multigrid.rs`). At the end of an optimization thin struts stand in void. Cells of a coarser grid that
are as large as a strut are too stiff for it, so one cycle through the grids corrected too little, and the solver took three times as many iterations as
at the start.
- The two grids below the finest get two steps of conjugate gradients in each cycle, with the cycle below as their preconditioner. These steps scale
  each correction appropriately
  (K-cycle [[4]](../architecture/solver.md#references)). An iteration of the solver takes about a third longer.
- The preconditioner is then not exactly linear, so the conjugate gradients around it use a flexible formula [[2]](../architecture/solver.md#references).
- With one coarser grid less than that, or a free mesh, there is one step. On a free mesh two save a quarter of the iterations, but only about a tenth of the
  time, as there most of it goes into the matrices.
- Measured natively in the cloud with 4 threads, over whole runs, one step and two:

  | | Iterations of the solver, mean of the run | Whole run |
  |---|--:|--:|
  | Beam 3D, 331,776 cells, 80 iterations | 32, 12 | 206 s, 130 s |
  | Beam 3D, 41,472 cells, 80 iterations | 30, 15 | 27 s, 20 s |
  | Beam 3D, 41,472 cells, 400 iterations | 31, 14 | 134 s, 99 s |
  | A bracket in 122,880 cells, a quarter of them in the part, 80 iterations | 32, 24 | 54 s, 47 s |
  | The same in cells of 1.6 mm instead of 1.25 mm | 25, 18 | 28 s, 27 s |

- A load that hangs on void, because the design has come apart, can take more iterations than with one step (120 and 95 in one case).
- The graphics card does the same.

**The density filter** (`grid/filter.rs`) solves its equation three times per iteration, with conjugate gradients and a multigrid cycle. Its product goes
through the grid in planes of nodes, so that neighboring cells share the sums along the axes. Beam 3D by half (82,944 cells), Chromium in the cloud, 4
threads: 127 ms per iteration before, 51 ms now with that and without the lock described under "Threads" in [browser.md](browser.md#threads); the
whole iteration 356 ms and 252 ms.
Parts that leave most of their grid empty gain less: measured natively with 4 threads, a hollow box with walls of 3 cells took a fifth less time.

## A single layer of cells

**A single layer of cells** (`grid/plane.rs`, `mesh/sheet.rs`, `fronts.rs`) is what a plane problem is. Both planes of nodes then have equal
displacements along x and y and
opposite ones along z, so one of them stands for both, with two or three unknowns per node.
- It is solved by a multifrontal Cholesky factorization [[6]](../architecture/solver.md#references), ordered by nested dissection
  [[7]](../architecture/solver.md#references). It is in
  single precision and preconditions the conjugate gradients, which so need two or three iterations up to the same tolerance.
- The density filter does the same, with a matrix that stays the same during a run.
- It is not a setting, as the result is the same up to the tolerance. The multigrid method, or the graphics card, takes over where the planes differ in
  load, supports, density or share of the cells, where the matrix is not positive definite in single precision, where 30 iterations do not suffice, and
  where the factors would need more than 1 GB.
- Around a part, springs over a curved wall and forces on it differ by up to 0.1 % between the planes, as they are sums over points. Up to 1 % counts
  as the same.
- Where every face apart from upright walls is held along z, the nodes hold that exactly (`is_held_along_z` in `place.rs`), which is plane strain. The
  soft layer of a support over a face is missing then: Disk 2D is 1.3 % stiffer with 28,000 cells and 0.9 % with 230,400.
- Measured in Chromium in the cloud with 3 threads, median time per iteration: Beam 2D 93 ms before, 37 ms now, 18 ms with the half that reversed
  loads allow; Disk 2D by half 525 ms before (28,000 cells), 33 ms now.

On a free mesh `mesh/sheet.rs` finds the pairs of nodes above one another, and cuts the plane where few cells lie across. Any displacement is there
the sum of one that is equal on both planes and one that is opposite. Both are solved for, the second only from the first load that needs it, so
the planes may differ in load and supports; mostly one or two iterations are enough. Disk 2D along its outline, 26,300 cells and 400 iterations on 2
threads: 222 s with multigrid, 86 s now.

## The graphics card (a trial)

Only when the page asks for it (`graphics` in `init`), and only for grids of cubes, around a part as well. Free meshes are solved on the processor.

- **What it computes:** the conjugate gradients with their multigrid cycle, in single precision (`accelerator.rs`, `module/src/graphics-shaders.ts`). Matrices,
  filter, derivatives and update stay on the processor: about a quarter of the time of an iteration at 331,776 cells, so the whole can become four times as
  fast at most.
- **Why the result is as exact:** the processor computes the residual in double precision and passes it to the card again, usually three times, until
  the same tolerance is
  reached. That costs 4 to 8 % more iterations of the solver. If the card fails or does not converge, the processor continues alone.
- **It breaks rule 1:** each card rounds differently, so the result is the same up to the tolerance, not bit for bit. That is why it is off by default.
- **How the core waits for the card:** the card has a worker of its own (`graphics-worker.ts`), which reads and writes the shared memory of the core
  while the core sleeps. So the
  solver stays free of promises, and without shared memory there is no graphics card.
- **A part in the grid** brings the shares of its cut cells, any other penalty the stiffness at each Gauss point, and springs at nodes or over faces
  a matrix for each of their cells (`Weights` and `springs` in `accelerator.rs`). All of that concerns the finest grid alone: the coarser ones get
  their matrices from the processor anyway.
- **The finest grid** goes through memory in two passes, cells then nodes. Computing it in groups that share fast memory took 40 times as long on Chromium's
  software card and twice as long on an Intel Iris Xe at 41,472 cells; at 331,776 cells it was a tenth faster there.
- **The matrices of the coarser grids** lie on the card in half precision, scaled per node. The first of them is as much memory as everything on the
  finest grid, and memory is what limits a card built into the processor. It costs no iteration. Only the lengths of the two steps
  on them ("Struts and coarser grids") come from the matrices as the processor made them: where a long part bends, neighbors move
  nearly alike and their forces nearly cancel, so rounded numbers gave wrong lengths and a system of Beam 3D took 225 steps instead of 6.
- **Measured** on an Intel Iris Xe against 8 threads of its i5-1235U, one run each: 1.3 times as fast over a whole run at 41,472 cells and 1.4 times
  at 331,776, there 1.55 times in late iterations. About 0.7 of their 1.8 s are the processor's other work, so no card gets beyond 3.8 times. Chromium
  on Linux gives a page the card only if it draws with Vulkan itself (`module/bench/index.html`).
- **With [mesh continuation](cells.md#mesh-continuation)** the small cubes take the card over from the large ones (`Run::accelerate`).
- **A page switches between both** with `setGraphics` of `client.ts`, which starts the core anew, because the card is asked for once in `init`.
- `npm run bench` compares both on this computer, for a full box and for a part, with the time of every step on the card.
