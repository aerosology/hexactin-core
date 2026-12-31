# Notes: Symmetry

> **Working notes for whoever changes the code:** dense, with measurements and exceptions. For the methods read [symmetry.md](../architecture/symmetry.md).

Symmetries are neither searched for nor applied automatically. There are twelve candidates (`turns` in
`core/topo-geom/src/place/symmetry.rs`, `SYMMETRIES` in `protocol.ts`, in the same order): three mirror planes normal to the axes, six between two
axes, three quarter turns, all through the middle of the bounding box.

- **Found** by comparing the image of each triangle with the surface, then the same for the faces and values of loads and supports. Places within
  0.2 % of the diagonal are the same, because the flats of a round face are not mirrored exactly. Zones do not count: the solver
  joins each with its image.
- **In a box of cubes** without a part (`optimize` in `protocol.ts`) the loads and supports on the nodes are compared, and a mirror plane has to lie
  between two cells, so a plane problem has none across its only layer.
- **Reversed loads.** Where a mirroring turns all loads into their opposite and keeps the supports, all displacements become their opposite as well, and the
  energy stays: the design is as symmetric as with loads that stay (`Loads` in `symmetry.rs`). So a cantilever with a load across it has one plane more. Not
  with a bolt, which only pushes. Of a mechanism, force and output both have to stay or both be reversed.
  `find-symmetry` marks such a plane as `reversed`.
- **A chosen symmetry is one of the design.** Where a mirroring normal to an axis keeps the supports and keeps or reverses the loads,
  `Optimization::on_symmetric_grid` computes
  half of the grid for each such plane, and the result is that of the whole grid up to the tolerance of the solver. In every other case the grid stays
  whole and the derivatives are averaged over the images before each update, which makes the design symmetric and nothing faster.
- **A free mesh,** from a file or along the surface, has to be mapped onto itself, nodes to nodes within 1e-4 of the diagonal; otherwise a chosen symmetry is
  refused. Where a mirror plane lies between cells and the loads share it or are reversed behind it, only the cells on one side are computed
  (`Folded` in `core/topo-core/src/mesh/folded.rs`), for planes between two axes as well: half of the cells for one plane, down to a sixteenth. A
  plane through cells and a quarter turn only average the derivatives. `find-symmetry` says which of these it is (`mesh` in `protocol.ts`).
- **A force of uncertain direction** shares no symmetry, because most of its directions are not symmetric: the grid stays whole.
- **The core decides which of both,** each time a run starts. The page only says what is chosen.
- **The grid** gets an even number of cells across a plane, so that the plane lies between cells, and equal numbers along axes that change places.
- On a plane the component across it is fixed, with reversed loads the two along it. Loads, outputs, springs and shares count half, and the stress
  takes the mirrored cells into
  account. Compliance, movement of an output, its limit on the compliance, and volume are those of the whole part.
- Measured in the cloud with 4 threads, time per iteration: 1.9 to 2.3 times as fast with one plane and 3.2 to 4 times with two at 96³ cells; 1.8 times
  with one at 331,776 cells (Beam 3D) and 1.4 times at 41,472, where the ends of the shorter rows take up more of the time.
  The second plane of Beam 3D, across which the load is reversed, makes it 2.3 times as fast again (3 threads in Chromium, 883 and 377 ms).
- Measured there with meshes along the surface and bending modes: 1.9 to 2 times as fast with one plane, 3.6 to 4.2 times with two (17,000 to 25,000 cells).
- Density, stress and displacement leave the engine for the whole grid; only `DesignState.design` has the computed cells.
