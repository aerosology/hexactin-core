# Architecture

Every file with its task is in [structure.md](structure.md).

```
 any page                  module/src: worker.js        module/src: core-worker         pool workers
 interface/client.ts  ◀──▶ relay.ts                ◀──▶ engine.ts               ◀──▶    the same WebAssembly module,
                   messages  always answers    cancel   one job at a time, in steps     the same shared memory
                             only              word
```

| Path | What it is |
|---|---|
| `core/topo-core` | The computations. Pure Rust, no browser, no I/O. `pool.rs` threads, `job.rs` steps, cancel and errors, `check.rs` the system check; `problem.rs`, `discretization.rs` and `opt.rs` the contracts of the solver. |
| `core/topo-geom` | Reads STL and mesh files, checks their surface, groups it into faces, puts conditions onto a grid or mesh, and runs a part (`run.rs`). It may use `topo-core`, never the other way round. |
| `core/topo-wasm` | Thin `wasm-bindgen` exports, one struct per kind of job; `arrays.rs` hands arrays to JavaScript. |
| `core/topo-cli` | The command line, see [command-line.md](command-line.md). |
| `core/build.mjs` | Builds the two WebAssembly variants into `module/src/wasm/`: `threaded` (shared memory) and `single` (pages without cross-origin isolation). |
| `interface` | What a page and a core say to each other, see [its description](../interface/README.md). |
| `module` | The core for the browser. `worker.ts` is what a page loads, `relay.ts` its side of the interface; `host.ts`/`engine.ts` run in the worker of the core, `jobs.ts` has one case per kind of job. `config/delivery.ts` adds license texts and compressed files to `module/dist/`. |
| `fixtures` | Reference values and test geometry, see [fixtures/README.md](../fixtures/README.md). |
| `reference` | The Python scripts that computed them. |

## Rules that hold everywhere

1. **The same result on every machine.** Work is split into fixed items, and every sum has a fixed order. Only then are 1 and N
   threads, native and browser equal bit for bit. No relaxed SIMD, no fused multiply-add behind a feature flag, no sum over "whatever a
   thread computed". The one exception is the graphics card, below. The system check proves it for the foundation; every new kernel gets the same test. Functions of
   Rust's standard library that round differently natively and in the browser are refused by a lint (`core/clippy.toml`; use `topo_core::math`).
2. **Short steps.** A job implements `Job::step`. Inside long loops it calls `Context::check_cancelled` at least once per solver
   iteration. The relay writes the job's id into the cancel word in shared memory, so a cancel works while the core computes.
   If nothing happens within 0.9 seconds, the client replaces the whole worker.
3. **A crash is survivable.** A trap, a panic or any exception without a code of its own ends the WebAssembly instance; the
   client starts a new one and the job fails with `crashed`. Nothing of the old memory is used again.
4. **Errors are typed.** `JobError` in Rust and `IssueCode` in TypeScript carry the same names. Allocation of large arrays goes through
   `try_vec`, which returns an error instead of aborting.
5. **The page owns what it gets.** No memory is shared with it. The density of a running optimization is read from the core's memory by the relay, which copies
   it once and moves the copy to the page; until then the core does not write the next one. So nobody reads memory that was
   reused or freed.

## Threads

The pool is our own (`pool.rs`), not Rayon: the first solvers were measured with it. Threads claim small items one after another, so
fast and slow cores share the work. Waiting threads spin briefly, then sleep. A call inside a parallel region runs serially.
By default two thirds of the logical processors compute; beyond that the solver waits for memory: on 12 logical
processors 8 threads were as fast as 12.

An optimization starts with these and then looks for the best number itself (`module/src/thread-choice.ts`), unless the page asks for a
fixed one. After the first iteration it halves the number for as long as that is not slower, with a sample of 0.05 seconds each: with 32 logical
processors 21 threads took 1.4 times as long as 10. Then the present number and the next one up or down take turns for four samples of at least
0.2 seconds each, the faster one stays, and after a while it looks again, as a warm computer may want another number than a cool one. This costs no
extra work, because the result does not depend on the number of threads. Threads that are not in use sleep in the pool. The time that the core
waits for the graphics card is left out.

**No memory is taken in inner loops.** In WebAssembly all threads share one lock for it, so a buffer per row of nodes made the threads wait for each other:
the density filter was no faster with 4 threads than with 1. `Layout::node_rows_with` gives each block of rows one buffer.

**The memory grows in large steps** (`core/topo-wasm/src/memory.rs`), beyond what is asked for by an eighth and at most 64 MB. The allocator of the standard library takes
64 KB more whenever something small finds no room, and on Windows Chromium takes the longer for that the more memory there is: 0.5 ms at 400 MB, 5 ms at 1.2 GB.
Beam 2D with 480,000 cells by half did it 10,000 times up to 1.9 GB, and its first iteration took 72 s. Now it is 50 times.
Near 4 GB a single large array may find up to 64 MB less room for it.

One nightly toolchain is pinned for all builds (`core/rust-toolchain.toml`), because the threaded build needs `build-std` and the kernels
need `portable_simd`.

## The solver

```
core/topo-core/src/
  problem.rs        what is solved: material, nodal loads, fixed components, springs, zones, parameters
  discretization.rs the trait below
  grid/             cubes: matrix-free operator, geometric multigrid, filter, cut cells, springs; a direct solver for a single layer
  mesh/             free meshes: half-stored block matrix, algebraic multigrid; a direct solver for a single layer
  fronts.rs         Cholesky's method for nodes in a plane, for that of both
  gradients.rs      conjugate gradients, for the solver of both
  faces.rs          springs over faces and contacts, for both
  stress.rs         von Mises stress at the nodes, for both
  symmetry.rs       mirrorings and quarter turns: half a grid of cubes, and designs that stay symmetric
                    (the share of a free mesh: mesh/folded.rs)
  opt.rs, opt/      the loop as a Job, Heaviside, optimality criteria, MMA (`asymptotes.rs`), uncertain directions,
                    a limited displacement (`lightest.rs`)
```

The optimizer knows only one trait, `Discretization` in `discretization.rs`, so both discretizations share filter logic, projection,
update, boundary conditions and results. What it settles:

- **One numbering.** Arrays use the numbering of the problem, three values per node side by side. The cubes with their padding and the free
  mesh with its sorted nodes translate inside.
- **Several load cases** stand one after another in one `solve`, so they can share the work. `add_energy` takes pairs of
  displacements with a weight: that covers compliance, the adjoint of a mechanism, and the products an uncertain direction needs.
- **Start vectors belong to the caller,** also those of the transposed filter, one for each quantity.
- **Zones** are pinned at nodes all of whose cells lie in the zone. Only the discretization knows the neighbors: `nodes_inside`.
- **Volume** is linear in the physical density, so `volume_shares` is value and derivative at once.

**Struts and coarser grids** (`cycle_twice` in `grid/multigrid.rs`). At the end of an optimization thin struts stand in void. Cells of a coarser grid that
are as large as a strut are too stiff for it, so one cycle through the grids corrected too little, and the solver took three times as many iterations as
at the start.
- The two grids below the finest get two steps of conjugate gradients in each cycle, with the cycle below as their preconditioner. These steps find the right
  length of each correction. An iteration of the solver takes about a third longer.
- The preconditioner is then not quite linear. The conjugate gradients around it allow for that.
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
threads: 127 ms per iteration before, 51 ms now with that and without the lock described under "Threads"; the whole iteration 356 ms and 252 ms.
Parts that leave most of their grid empty gain less: measured natively with 4 threads, a hollow box with walls of 3 cells took a fifth less time.

**A single layer of cells** (`grid/plane.rs`, `mesh/sheet.rs`, `fronts.rs`) is what a plane problem is. Both planes of nodes then move alike along x and y and
opposite along z, so one of them stands for both, with two or three unknowns per node.
- Cholesky's method solves for it: a multifrontal factorization, in the order that comes from cutting the grid in halves again and again. It is in
  single precision and preconditions the conjugate gradients, which so need two or three iterations up to the same tolerance.
- The density filter does the same, with a matrix that stays the same during a run.
- It is not a setting, as the result is the same up to the tolerance. The multigrid method, or the graphics card, takes over where the planes differ in
  load, supports, density or share of the cells, where the matrix is not positive definite in single precision, where 30 iterations do not suffice, and
  where the factors would need more than 1 GB.
- Around a part, springs over a curved wall and forces on it differ by up to 0.1 % between the planes, as they are sums over points. Up to 1 % counts as the same.
- Where every face apart from upright walls is held along z, the nodes hold that exactly (`is_held_along_z` in `place.rs`), which is plane strain. The
  soft layer of a support over a face is missing then: Disk 2D is 1.3 % stiffer with 28,000 cells and 0.9 % with 230,400.
- Measured in Chromium in the cloud with 3 threads, median time per iteration: Beam 2D 93 ms before, 37 ms now, 18 ms with the half that reversed
  loads allow; Disk 2D by half 525 ms before (28,000 cells), 33 ms now.

On a free mesh `mesh/sheet.rs` finds the pairs of nodes above one another, and cuts the plane where few cells lie across. Any displacement is there the
sum of one that moves both planes alike and one the other way round. Both are solved for, the second only from the first load that needs it, so
the planes may differ in load and supports; mostly one or two iterations are enough. Disk 2D along its outline, 26,300 cells and 400 iterations on 2
threads: 222 s with multigrid, 86 s now.

**Contacts** (`Problem::contacts`) are springs over pieces of a face that hold only where the part pushes on them: the head and nut of a bolt.
The first steps of a job search which ones hold in the design it starts with; from then on each iteration sets them for the next one from
the solution it has anyway. Each takes the mean displacement of its piece only, so that nothing
jumps when it lets go.

**Bending modes** (`Parameters::bending_modes`, off unless asked for, free meshes only). A hexahedron with linear shape functions cannot take on the shape
of a bent wall and answers with shear that is not there. With the setting each gets nine displacements of its own, 1 - ξ² along each of its axes
in x, y and z (Wilson; in Taylor's form, which passes the patch test on warped cells). Neighbors do not share them, so each cell eliminates its own
(`Bending` in `mesh/cells.rs`): matrix, solver and design keep their size, and the derivative needs nothing extra.

- A strip twenty times as long as thick, cells twice as long as thick, movement of the end and stress halfway as shares of those in the book:

  | Cells through the thickness | 1 | 2 | 4 |
  |---|--:|--:|--:|
  | without | 0.37, 0.35 | 0.70, 0.67 | 0.90, 0.88 |
  | with | 0.99, 1.00 | 1.00, 1.00 | 1.00, 1.00 |

- Where the density changes inside a cell, the cell is also softer than without. So compliances of the same design differ a little, also without bending.
- The more a cell deviates from a parallelepiped, the smaller the gain. Prisms, pyramids and tetrahedra have none.
- Cubes in a grid do without: there all cells share one matrix, which with a cut or a varying density the modes would not. Asking for both is refused.

**Mechanisms.** With `Problem::output` the goal is no longer a stiff part, but a long movement: the displacements times these weights. Its
derivative needs a second solve with the weights as the load. Volume and compliance are the limits; without the second the part would only
give way. Optimality criteria cannot do that, so the update is then the method of moving asymptotes (Svanberg), written as a search for the
two multipliers of the limits: no matrix, and exact to rounding. An actuator is a force and a spring on the same faces, an effector a spring and
an output; the core knows only these three.

**As light as possible** (`Parameters::most_displacement`, `opt/lightest.rs`). The goal is then the volume, and the limit is the largest displacement
anywhere in the part. The update is that of a mechanism.

- **Its derivative.** The largest of many values has none where it goes from one node to another. So the direction comes from a mean over the volume to
  the power of 16, which takes a second solve, and the size from the largest displacement itself. Neither depends on units or mesh.
- **The start** is an even density with which the part moves about as far as allowed. It follows from one solve for the full part. If that already moves
  too far, the run is refused.
- **What counts is the finished part.** At its walls a design has densities in between, which make it softer than the part that is saved: by a tenth to a half,
  the more the larger the cells. The limit would then be met with too much material. So from β = 8 on each iteration also solves for the finished part,
  and the displacement of the design counts times the ratio of both (`State::finished`). A thin strut may be in the finished part in one iteration and be
  missing in the next. So the ratio rises at once but falls by a fifth of the way only; without that some runs swung to and fro and kept up to 40 % more
  material. While the finished part does not carry the load, the ratio rises as well, which adds material.
- **Where the design comes apart** (more than 1.5 times as far as allowed), the rest of it is not strained any more and would vanish as well. The displacement
  itself is then the goal until the part holds together again.
- **Checked:** a plate twice as long as high that may move twice as far as the full one keeps 37.9 % of its material with 16 and with 32 cells across and
  moves 1.015 and 0.999 times as far as allowed (200 iterations); the stiffest part of that weight moves 1.022 times as far. The bracket with
  solid zones, 400 iterations: 0.3997 mm of 0.4 mm with 54 % of the material.
- **Limits:** where so much displacement is allowed that struts would get thinner than cells and filter can show, the part moves less than allowed or does
  not carry the load. On coarse grids thin struts can also come and go until the end, so that single iterations move several times too far. Without solid zones around the loads a run is less steady, as for the stiffest part.
- **Time:** three solves in an iteration instead of one, two before β = 8. For a full box with p = 3 the graphics card also gets new buffers for each of the
  two parts; around a part it does not.
- When β doubles the displacement jumps by some percent. A run should not end right after that.

**Forces of uncertain direction** (`Problem::turning`, `opt/directions.rs`) keep their size and turn: anywhere, or in a plane around the entered
direction by a normally distributed angle whose ± value is two standard deviations. Each is a sum of forces along x, y and z, so the
displacement of every direction is the same sum of three solutions. The goal is √(mean² + (κ · standard deviation)²) of the compliance, after Torii, as in the
Python version. The compliance has degree two in the direction and its square degree four; twelve directions per force have
the exact means of both, so there is no sampling error. Several forces turn independently, which takes every combination, at most 12⁴.
A mechanism cannot be computed this way yet, and neither can a bolt: where it pushes depends on the direction. `Optimization::solid`
uses the directions as entered.

**Stop and resume.** `Optimization` stays alive after its end; further steps equal the uninterrupted run bit for bit. A saved `State`
(design, iterations, β, contacts that hold, asymptotes, ratio of the finished part) lacks the start vectors, so going on from it agrees up to the tolerance of the solver.

**An optimizer outside** (`Optimization::evaluate`) gives the design and gets the compliance of each load, the volume and their derivatives with
respect to it; filter, projection, zones and symmetry are those of an optimization. `Problem::load` then holds several loads one after another, each with
its contacts, displacements and a filter step for its derivative. Compared with the loop inside, an iteration costs 1 to 7 % more with one load (21,378 and
164,368 cells, Chromium in the cloud, 4 threads); the messages take 1 to 3 ms of it. The loop inside takes one load only, and a mechanism or a force of
uncertain direction cannot be combined with several.

**Any forces on a finished part** (`Optimization::place_density`, `Optimization::displace`): a density from anywhere takes the place of the design, solid
above a level as below, and any force at its nodes that of the loads. The contacts are those that hold under a load of the problem, so the displacement
is linear in the force. The volume around each node comes with it, so that a force can be spread over the material. It goes to the solid nodes only: on a
node in the void, held by hardly anything else, a force would do more work on the void than on the part. `Volumes::in_cells` has the solid share of
each Gauss point, with which the stiffness is integrated, so that one can compute the same integrals outside; `Optimization::load` has the forces of
the conditions at the nodes. For forces in balance with themselves the share of the void in the work is not looked at: small ones that act on a few nodes
move the part so little that it says nothing.

A method that asks for one displacement after the other may do with rough ones (`Optimization::displace_roughly`): the solver stops once about the given share
of the displacement is missing, and returns the forces that are left over as well. What it found is the displacement under the forces asked for without
those left over, to rounding, so nothing in it is wrong, it only belongs to other forces. These can be larger than the ones asked for: neighbors that
push against each other hardly move the part. Whether something holds the part cannot be seen from a rough displacement; an exact one says it.

Of a part that shares a mirror plane with its loads and supports, half can be placed for itself (`PartInGrid::half`, `Symmetry::moving`). Any force is the sum of
one that is mirrored at the plane and one that is mirrored and reversed. The first keeps the plane where it is, the second moves it only along its normal,
so each has a half with supports of its own. The loads of the half stay its share of those of the whole: they only say which bodies belong to the part and are what
`Optimization::load` returns. Not with a bolt: what it touches is decided by the load, which acts on one of the two halves only.

**Stress and displacement** are those of the saved part, not of the design with its partly filled cells. When a run ends or is stopped,
`Optimization::solid` solves once more: solid where the density exceeds the level at which the surface is drawn and saved, void elsewhere.
Each quadrature point gets the share of its piece of the cell that lies above that level, from the density there and how much it varies
across the cell (`stiffness_above`). Supports, springs and contacts stay as in the last iteration. This takes about as long as one
iteration, and a run that goes on afterwards is the same bit for bit.

- Checked against the same shape cut out of the grid with exact shares: once a cantilever is formed (60 iterations and more), its largest
  displacement and the median of the stress on its surface agree within 1 %; a tenth of the surface is off by more than 20 % at most. After 25
  iterations, while the shape is still blurred, the displacement is 12 % too small. The design itself had 30 to 40 % too much stress even
  after 200 iterations. On a coarse grid the highest percent of the stress is less sure: up to 23 % too high at 16 cells across.
- The void has a stiffness of its own, 1e-6, whatever ε is set for the design.
- If void takes up more than 1 % of the work of the load, the part does not carry it: it is in pieces, or the load acts beside it. Then
  there are no values.
- Where the design leaves a gap under a load, the part counts as solid there, about half a cell deep. Without that, the load on the gap would have
  nothing to act on.
- Linear cells know the strain at their quadrature points only, not at the surface where it is largest; so for each node a linear function
  is fitted to the strain at the points around it, each weighted with its stiffness (`stress.rs`). At the hole of a solid plate (Kirsch)
  the peak is then 14, 8 and 3 % too low with 4, 8 and 16 cells over the radius, where the plain mean gives 29, 17 and 9 %.

**What each condition does to that part** (`place/acts.rs`, `Run::effects`): a load or an output moves its faces by the mean of the displacement
over them, weighted as the load is spread; a support, spring or bolt holds the part with a force and a moment about the center of its faces.

- The force of a spring or contact comes from its own stiffness and the movement of its faces, that of fixed nodes from the stiffness of the
  cells around them (`Discretization::answer`) less the loads and springs there. So nothing is spread or estimated, and all
  forces and moments balance the loads within the tolerance of the solver.
- Where two conditions fix the same node in the same direction, each takes an equal share.
- With symmetry they are those of the whole part, also where the loads are reversed. Both halves of a surface are rarely triangulated alike; the
  computed one counts for both, as in the solution (`Acts::mirrored`, on a mesh `Acts::unfolded`).

## The graphics card (a trial)

Only when the page asks for it (`graphics` in `init`), and only for grids of cubes, around a part as well. Free meshes are solved on the processor.

- **What it computes:** the conjugate gradients with their multigrid cycle, in single precision (`accelerator.rs`, `module/src/graphics-shaders.ts`). Matrices,
  filter, derivatives and update stay on the processor: about a quarter of the time of an iteration at 331,776 cells, so the whole can become four times as
  fast at most.
- **Why the result is as exact:** the processor computes what is left in double precision and asks again, three times as a rule, until the same tolerance is
  reached. That costs 4 to 8 % more iterations of the solver. If the card fails or gets nowhere, the processor goes on alone.
- **It breaks rule 1:** each card rounds differently, so the result is the same up to the tolerance, not bit for bit. That is why it is off by default.
- **How the core waits:** the card has a worker of its own (`graphics-worker.ts`), which reads and writes the shared memory of the core while the core sleeps. So the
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
- **With [mesh continuation](#mesh-continuation)** the small cubes take the card over from the large ones (`Run::accelerate`).
- **A page changes its mind** with `setGraphics` of `client.ts`, which starts the core anew, because the card is asked for once in `init`.
- `npm run bench` compares both on this computer, for a full box and for a part, with the time of every step on the card.

## Symmetry

Nothing is looked for or chosen on its own. There are twelve candidates (`turns` in
`core/topo-geom/src/place/symmetry.rs`, `SYMMETRIES` in `protocol.ts`, in the same order): three mirror planes normal to the axes, six between two
axes, three quarter turns, all through the middle of the bounding box.

- **Found** by laying the image of each triangle on the surface, then the same for the faces and values of loads and supports. Places within
  0.2 % of the diagonal are the same, because the flats of a round face are not mirrored exactly. Zones do not count: the solver
  joins each with its image.
- **In a box of cubes** without a part (`optimize` in `protocol.ts`) the loads and supports on the nodes are compared, and a mirror plane has to lie
  between two cells, so a plane problem has none across its only layer.
- **Reversed loads.** Where a mirroring turns all loads into their opposite and keeps the supports, all displacements become their opposite as well, and the
  energy stays: the design is as symmetric as with loads that stay (`Loads` in `symmetry.rs`). So a cantilever with a load across it has one plane more. Not
  with a bolt, which only pushes. Of a mechanism, force and output both have to stay or both be reversed.
  `find-symmetry` marks such a plane as `reversed`.
- **A chosen symmetry is one of the design.** Where a mirroring normal to an axis keeps the supports and keeps or reverses the loads, `Optimization::on_symmetric_grid` computes
  half of the grid for each such plane, and the result is that of the whole grid up to the tolerance of the solver. In every other case the grid stays
  whole and the derivatives are averaged over the images before each update, which makes the design symmetric and nothing faster.
- **A free mesh,** from a file or along the surface, has to fall onto itself, nodes to nodes within 1e-4 of the diagonal; otherwise a chosen symmetry is
  refused. Where a mirror plane lies between cells and the loads share it or point the other way behind it, only the cells on one side are computed
  (`Folded` in `core/topo-core/src/mesh/folded.rs`), for planes between two axes as well: half of the cells for one plane, down to a sixteenth. A
  plane through cells and a quarter turn only average the derivatives. `find-symmetry` says which of these it is (`mesh` in `protocol.ts`).
- **A force of uncertain direction** shares no symmetry, because most of its directions are not symmetric: the grid stays whole.
- **The core decides which of both,** each time a run starts. The page only says what is chosen.
- **The grid** gets an even number of cells across a plane, so that the plane lies between cells, and equal numbers along axes that change places.
- On a plane the component across it is fixed, with reversed loads the two along it. Loads, outputs, springs and shares count half, and the stress takes the mirrored cells into
  account. Compliance, movement of an output, its limit on the compliance, and volume are those of the whole part.
- Measured in the cloud with 4 threads, time per iteration: 1.9 to 2.3 times as fast with one plane and 3.2 to 4 times with two at 96³ cells; 1.8 times
  with one at 331,776 cells (Beam 3D) and 1.4 times at 41,472, where the ends of the shorter rows take up more of the time.
  The second plane of Beam 3D, across which the load is reversed, makes it 2.3 times as fast again (3 threads in Chromium, 883 and 377 ms).
- Measured there with meshes along the surface and bending modes: 1.9 to 2 times as fast with one plane, 3.6 to 4.2 times with two (17,000 to 25,000 cells).
- Density, stress and displacement leave the engine for the whole grid; only `DesignState.design` has the computed cells.

## Mesh continuation

Cubes only, and only when it is asked for (`continuation` in `protocol.ts`), because it shifts the result: the first iterations are computed with cubes
twice as large, their design is the start for the small ones (mesh refinement continuation). `Run` in `core/topo-geom/src/run.rs` does it.

- **The grid** has to be planned for it: an even number of cells along each axis, a multiple of four across a plane that halves it. So every large cube is
  exactly eight small ones, and one that lies in the part has none beside it that is missing.
- **Outside of `Run`** there is only the small grid. Densities and displacements are interpolated to its nodes, a design is given out for its cells. A saved
  design whose eight small cubes are equal everywhere comes from large ones and goes on with them.
- **β, the number of the iteration and the asymptotes of a mechanism** go on. The contact of bolts is found again.
- **Where large cubes do not work** (a zone too thin for them, a solver that does not converge), the run goes on with the small ones.

## The geometry

`core/topo-geom` is a crate of its own so that geometry and solver can be written at the same time. It has the
readers (`stl.rs`, `mesh/`), the check of the surface and the face detection (`surface.rs`), and the part in a grid of cubes (`place.rs`): shares
of the cut cells, conditions on faces, thin walls; and the surface of a result (`iso.rs`).
For a plane problem `plan_layer` lays a single layer of cells as thick as the part, so that their size along x and y is free.
A mesh file is computed on its own cells: `place/on_mesh.rs` puts the same conditions on the outer sides of these. For the view and for saving,
`place/sampling.rs` reads its density off on a grid, so nothing after the solver has to know free meshes.
Its cells are 0.4 times as long as the distance between the nodes of the mesh. With more than 2 million nodes they grow, but only to 0.6 times: struts of a
cell and a half stay whole up to there and break from 0.7 on. Only a thin part in a very large box, with 16 million nodes, gets larger ones. Beyond
2 million the values reach three cells beyond the part, so that a page that computes on it can read them off on a grid of larger cells. Nodes away from the part take memory only for the value that is shown.

**Hexahedra along the surface** (`fitted/`, `body_fitted`). From a closed surface alone, without anything to choose but the size of the cells. Three kinds
of parts get rows throughout, in any position and unit:

- *Round tubes with holes across the wall* (`tube.rs`): meshed unrolled, then rolled up in layers. Lines through the wall follow the bore close to a hole.
- *Flat faces and cylinders along three directions at right angles* (`blocks.rs`): bricks between lines through the faces, and around each cylinder a block with
  even rings.

- *Flat parts with any outline* (`plate/`): see below.

`shapes.rs` finds planes and cylinders, `rows.rs` finds the numbers of cells closest to the wanted size that match around every block, exactly
the same for mirrored rows; then the points in between are evened out.

*Where the part is mirrored* across one of the directions of the rows, a border between cells follows the plane and the mesh falls onto itself (`mirror.rs`),
so that a [symmetry](#symmetry) can leave out the cells beyond. There are then at least as many cells between two faces as without the plane. In a few
cases, mostly with cells about as large as a thin wall, only a mesh without these borders works; then that one is made.

*Flat parts* (`plate/`) of the same thickness throughout, with any outline and any holes. The outline is meshed in its plane and stacked in layers: a single one
for a plane problem (`flat_fitted`, `layer` of the job `fit-mesh`), otherwise an even number. The rows follow the outline and every hole, and only a
few nodes have other than four cells around them: twelve for a disk with four holes, the fewest possible for such rows, whatever the size of the cells.

1. `pose.rs`, `outline.rs`: coordinates that hardly depend on where the part lies. Of a mirrored part a half or a quarter is meshed and unfolded.
2. `triangles.rs`: triangles between the outline and points inside (Bowyer and Watson).
3. `field.rs`: at each point the direction of the rows, all four ways equal. It is a complex number to the fourth power, smoothed and set back to length 1 by
   turns (Viertel and Osting 2019), and follows the outline for the first few rows, so that the irregular nodes keep away from the holes.
4. `map.rs`: coordinates that grow by one from row to row along these directions (Bommer, Zimmer and Kobbelt 2009). Where the directions do not close around an
   irregular point the plane is cut; the jumps across the cuts and the outline get whole numbers, one after another, the closest first.
5. `squares.rs`: the unit squares of these coordinates are the cells. The points at the rim move onto the outline, and those inside are evened out
   if that makes the worst cell better.

If coordinates fold over, other sizes are tried, also larger cells each divided into 4 to 25. Of 13 outlines in 13 sizes, 167 of 169 get a mesh; the others are
refused where a single layer is asked for, and otherwise get the next one.

*All other parts* (`overlay.rs`), and those that the ones above cannot mesh:

1. `voxels.rs`: cubes along the largest flat faces, with lines through them; those at least half inside stay. Cubes that touch only in an edge or a corner are
   joined or parted. Around a hole cubes come out, as far as nothing breaks. A wall with a slight draft keeps the same cubes over its whole height.
2. Each outer side gets the face of the part it lies on. Faces where the cubes make stairs get a layer of cells, holes two rows.
   Over a ledge up to a few cells wide (`ledges.rs`) there are no cubes at all, but rows from the wall below it to the wall beyond.
3. `smooth.rs`: the points are moved until the sides lie on their faces and the cells are close to cubes. Cells turned inside out are turned back. Where a
   cell stays bad, its points may leave the face a little. Of a mirrored part only one side is moved; the other becomes its image.
   Cells that are nearly cubes, more than six cells away from any point that has to move, stay as they are.

Faces narrower than a cell, such as chamfers, are left out. So are roundings finer than a cell that join two faces into one
(`Links::without_blends`): the mesh gets an edge there. Where walls are too thin for the rows or for these edges, the mesh is made without them.
A mesh whose volume is off by more than 3 %, that misses a face, leaves the surface in more than 1 %
of its sides, or with a corner far from a right angle is refused with the reason. For a layer that means: the cells are too large for the thin walls.
Each side of the mesh knows the triangle of the part it lies on (`liesOn` of the job `fit-mesh`): conditions and faces are carried over by it, while the
page goes on showing and cutting the part itself. Choices ignore a thousandth of a cell,
because the last digits of a file differ with its unit and place. The layer goes further: it is the same for a turned or mirrored part up to a few percent of
a cell, and bit for bit the same for any number of threads.

Walls that bend need [bending modes](#the-solver) to gain from such a mesh. Compared at the same error of a solid part, a layer gains for thin curved walls
(two parts were 2 and 3.5 times faster per iteration) and nothing for thick parts, where cubes with cut borders are as good.

**Mending a surface** (`repair.rs`, `repair` of the job `open-file`) happens only when the page asks for it, and says what it changed. It works on triangles
and their edges alone, in this order:

1. Of equal triangles one stays; two that face each other enclose nothing and go, so bodies with a common face become one.
2. Points of open edges closer than 1e-4 of the diagonal are joined, if they are each other's nearest.
3. A sheet that hangs on the surface by one side and ends in the open goes.
4. Every way around along open edges is filled with the least area, up to 1000 points. A rim inside a rim in the same plane that runs the other
   way belongs to the same missing face, so a bore stays open. A hole much larger than a gap is reported apart from cracks.
5. At an edge with more than two triangles, those with solid between them become a pair with a point of its own in the middle of the edge. The shape
   stays the same, but reading the surface from an STL again would join them again.

What stays, and stays in the report: walls inside a body, surfaces that run through each other away from their edges (never looked for), surfaces
without two sides. Two ends of a missing bore are closed one by one, because nothing tells that they belong together.

A **spot** (`place/spot.rs`) limits a condition to a ball around a point: each triangle is cut at the circle in its plane, and loads and springs are
integrated over the pieces. So neither triangles nor cells change its size or place, and several conditions share a face. On an own mesh a held spot is
a spring without give over its pieces, as for bolts, because nodes would hold more or less than the spot. A **stretch**, between two
parallel planes, does the same for some of the depth of a hole.

**A bolt with a stretch** (`place/bolts.rs`) has its band in the middle of the stretch. Where that ends inside the hole, the head sits in a pocket: a
flat ring in that plane, integrated exactly in the cells next to it, below cells that stay void as their center lies in the pocket. On an own mesh the
ring is made of the sides between emptied cells and the others, so it is off by up to a cell. A solid plate is as stiff as one with a real bore within
3 % with 12 cells per radius of the hole. A saved or recalculated result gets the exact pocket (`module/src/pockets.ts`): the density next to it goes on
into it first, as emptied cells end up to half a cell beside its floor. A head is refused if other pockets empty more than half of what lies under it.

A **zone** lies behind faces or in a body of its own (`place/zone.rs`), a box or a cylinder, and has the cells with their center in it. Behind
faces it goes around their rim as far as below them. A `straight` one (`place/straight.rs`) has
what lies behind a triangle along its normal, or between the normals of two side by side, and the cells that the triangles pass. Behind a rounding
that holds beyond its center, where the normals have crossed. Triangles about as thin as the precision of the file count for nothing, as their normals
point anywhere. Each other triangle counts for itself: looking only at the closest one would cut a notch below a face whose neighbor ends there. Forces and
outputs leave out what of their faces lies in front of a void cell: nothing would carry them there. With a symmetry the zones count for
their images first. So a part can be a plain block whose hollows
are zones. The border then follows the cells. Supports and springs are not cut, as a held void does no harm.

A **face** is a set of triangles. Boundary conditions refer to triangles, not to face numbers: the Python version learned that numbers
change whenever the merge angle does.

STEP files
are read in the module by OpenCascade (`step-file.ts`, the package `occt-wasm`, 21.5 MB), loaded when a STEP file is opened. It hands over triangles
with the numbers of their CAD faces; everything after that is the same as for an STL.

**Saving a result** (`result-save.ts`) runs in the module. The core lays a closed surface around the density as the view shows it;
beyond the last cells the density counts as zero, so the surface reaches past the sides of the part. Manifold (`result-mesh.ts`, the package
`manifold-3d`, 0.6 MB) takes away what the allowed deviation permits, cuts with the triangles of the part and says of each triangle where it
comes from: that tells which bodies join a force with a support. This is the STL file. For a STEP file OpenCascade cuts the same surface
with the original file (`step-save.ts`), so the faces of the part stay what they were. Both libraries are
loaded when they are needed, and nothing keeps them, because their memory cannot shrink.

**Saving a mesh** (`mesh/write.rs`, job `save-mesh`): that of a free mesh, or the cells of a grid that lie in the part as whole hexahedra (`cubes`), as
Gmsh 2.2 or VTK. `open-file` reads both again, coordinates bit for bit. A VTK file can hold the densities. They belong to the nodes, so a cell
gets the mean of its nodes. It can also hold stress and displacement at the nodes, as `recalculate` gives them out with its mesh. The densities at the nodes of a free mesh are `meshDensity` in the result of an optimization; `density` is what the grid
that shows it reads off.

**Calculating a result once more** (`recalculate.rs`, job `recalculate`). In cubes the surface of a result makes stairs, and stress is read off across
cells that it cuts: where it is highest it comes out 7 to 20 % too low. So the surface that would be saved gets hexahedra along it and is computed as
a solid part:

1. The module cuts it as for a file. Bodies smaller than a cell go. A triangle on the part takes over the conditions of that place, so forces and
   supports act on what is left of their faces; a total stays the same. Zones do not count any more.
2. `closely_fitted` makes the mesh. A result has thin walls and sharp edges anywhere, so holes get no rows of their own, which could break the walls
   beside them, and faces begin at 60°. A mesh is refused if it is farther than 0.6 cells from the surface, or the other way around, except for one
   in a thousand points up to 0.9 cells away, such as the tip of an edge: `body_fitted` lets a few folds and lost tips pass, which here would be a
   wrong stress. Then the next size is tried, 7 % smaller, up to nine times. Refused meshes took most of the time, so a mesh that is not close after
   nine of its turns is given up, and one that leaves the surface in the last turns stays as it was before.
   A result of more than 600,000 computed cells in its volume is refused: solving takes about 3.3 GB then, of the 4 GB that a page has.
   For the search for the hole of a bolt and the seats of its heads, the points of the surface beside them are moved exactly onto them, by less than
   a third of a cell. The mesh itself stays: with its nodes moved, cells at the rim turned inside out. Where that is not enough for the bolt, the
   next size is tried as well.
   Each mesh is solved once, by `Optimization::solid`; for bolts the job before it only searches what they push on.
3. The same with cells at least 1.4 times smaller, and at least twice as many. The stress of the first mesh is read off at the points of the second.
   The second mesh comes with the result, as `mesh`, with both values at all its nodes; `save-mesh` makes a file of it.
   Where the part, its supports and its loads are symmetric across a plane normal to x, y or z, kept or reversed, and the result is too, only a
   share of each mesh is computed: `closely_fitted` ends its cells at the known planes, `Folded` takes the share, and all values come back for the
   whole. A result is not mirrored exactly: its triangles differ from side to side, and slivers point anywhere. So `is_nearly_mirrored` asks only that it
   lies within 0.1 cells of its image, but for one in a thousand points up to 0.5 cells. The middle is that of the part: a result that lost one side
   may be symmetric about a plane of its own, where the loads are not. On the finished mesh each condition must then have exactly the sides of cells
   that its image has beyond the plane (`is_mirrored`); otherwise the plane does not count. A face may end roughly, or on one side only, and forces
   that act on one set of sides and are held on another would not balance. The largest number of cells counts the computed ones.
4. For a look inside, stress and displacement are also read off at the nodes of the grid of the density, as for a part with its own mesh (`Sampling`).

At a spherical hollow the highest stress is 12 % too low with 3 cells over the radius and 6 % with 4. Eight results of four parts, smoothed before the
cut, all got two meshes; between these the median change where stress is highest was below 1 %. At sharp inner corners and at the border of a support
the exact stress is infinite, so there it grows with each smaller cell. No second mesh is made beyond that limit, or where memory runs out: a large thin part may have
one only, and then nothing tells how exact it is.
