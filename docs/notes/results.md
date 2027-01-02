# Working notes: evaluation and export

These notes supplement [Evaluation and export](../architecture/results.md). They state the accuracy of stress and displacement and describe the
recalculation in detail.

## Accuracy of the analysis at the end of a run

This analysis uses the grid of the optimization, without a recalculation. Reference: the same shape, cut exactly out of the grid.

| State of the design | Deviation |
|---|---|
| Struts formed, 60 iterations or more | Largest displacement and median of the surface stress within 1 %; at most 10 % of the surface deviates by more than 20 % |
| 25 iterations, still blurred | Displacement 12 % too small |
| Coarse grid with 16 cells across | Stress exceeded on 1 % of the surface: up to 23 % too high |
| Evaluation of the density field instead of the solid part, after 200 iterations | Stress 30 to 40 % too high |

The last row is the reason why the solid part is analyzed separately.

**Bodies left out.** Bodies on which neither a load, the output of a mechanism nor a body force acts are left out (`around` in `bodies.rs`), even at
a support. They carry nothing, but surrounded by void they multiply the steps of the solver. On a plate of 100 × 100 × 1 mm with body-fitted cells of
0.5 mm it needed 2726 steps with such bodies and 448 without. The limit is 1000, so the analysis failed. The work of the load changed by less than
0.01 %. Three cases stay in the analysis:

- A body with a load but without a support, because otherwise its load would be ignored.
- A body with only one void node between it and a loaded body, because the cells on both sides of this node connect the two.
- A body connected by a neck in which no node exceeds the threshold. Where the density varies within a cell, the cell counts as partly solid
  from a quarter of this variation below the threshold on.

**Answers without values.** `not-carried` means that the void takes up more than 1 % of the work of the load. `not-converged` means that the solver
reached its limit, so it is unknown whether the part carries the load. This also happens to parts in several pieces. Where no cell around a node has
solid material, the stress is 0. Otherwise it would be the stress of solid material under the strain of the void.

**Stress recovery.** At a circular hole in a plate under tension, the maximum stress is below the analytical solution by:

| Cells along the radius | 4 | 8 | 16 |
|---|--:|--:|--:|
| Linear function fitted to the strains | 14 % | 8 % | 3 % |
| Simple mean of the strains | 29 % | 17 % | 9 % |

## Reactions

Forces and moments refer to the center of the faces of the condition. The force of a spring or contact follows from its stiffness and the
displacement of its faces. The force at fixed nodes follows from the stiffness of the adjacent cells (`Discretization::answer`), minus the loads
and springs that act there. If two conditions fix the same node in the same direction, each is assigned one half of the force. With a symmetry the
reactions refer to the whole part.

On a mesh of which only a share is computed, the held nodes of a support may differ from those of its image by a narrow row, because a symmetry
is accepted within 0.2 % of the diagonal of the part. A node is therefore held if one of its images is (`Folded::join_fixed`), and the added
nodes belong to the closest support (`Acts::hold_more`). Otherwise the forces of such nodes are missing in the reactions: 8 % of a load
along the plane, and several times a load across it, in the test
`supports_with_a_rough_end_hold_the_load_from_a_share_of_a_mesh`.

## Export

The isosurface is extracted from the density, with zero assumed outside the outermost cells, so it extends beyond the faces of the part. The
intersection with the original part therefore restores these faces exactly. The library Manifold performs this intersection and determines which
bodies are kept. If the original part is a STEP file and the result is saved as STEP, OpenCascade repeats the cut with the original, so that its
faces remain exact. Both libraries are unloaded afterwards, because the memory of a WebAssembly program cannot shrink.

The command line needs the same intersection for a recalculation. Manifold is linked there as a C++ library through the crate `manifold3d`, and
what surrounds it exists twice: `result-mesh.ts`, `result-tidy.ts` and `pockets.ts` in `module/src`, and `cut.rs`, `tidy.rs` and `pockets.rs` in
`core/topo-cli/src`. A change has to be made in both. `module/test/command-line.test.ts` compares the files of both programs byte for byte, so
the versions of Manifold in `package.json` and in `core/topo-cli/Cargo.toml` have to match: `manifold3d` 0.5.1 contains Manifold 4.0.0.
Sine, cosine and arctangent in these files come from the system natively and from the JavaScript engine in the browser, so their last digit can
differ. They only decide on which side of a surface something lies, move points apart by a hundred-thousandth of the size of the part, and give
the radius of the space behind the head of a bolt. No difference in a result was found on Linux; other systems have not been tested.

A mesh written as Gmsh or VTK file has the same coordinates bit for bit when it is read again. A VTK file contains the densities at the nodes and
additionally per cell, as the mean of its nodes.

## Recalculation

The course of a recalculation (`core/topo-geom/src/recalculate.rs`):

1. **Surface.** The surface is cut with the part as for the export, and bodies smaller than a cell are removed. Each triangle that lies on the
   original part takes over the conditions of that place. The total of a load remains unchanged. Solid and void zones no longer apply.
2. **First mesh.** A body-fitted mesh is generated, see [Discretization](../architecture/cells.md#body-fitted-meshes). Holes receive no additional
   layers of cells, because these could destroy thin walls beside them. The mesh must lie within 0.6 cells of the surface, and the surface within
   0.6 cells of the mesh. One in a thousand points may deviate by up to 0.9 cells. Where one mesh is enough, as
   for struts and a moved surface, one in a hundred may, and one in a thousand by up to 2 cells: otherwise a few points at the tip of a sharp edge
   would refuse the whole mesh. If the mesh is refused, the next attempt uses cells 7 %
   smaller. At most nine sizes are tried.
3. **Second mesh.** Its cells are at least 1.4 times smaller and at least twice as many. The stress of the first mesh is interpolated at the
   surface points of the second one for comparison.
4. **Section view.** Stress and displacement are also interpolated on the grid of the density, so that a page can show the interior.

**Bolts.** The points of the surface at the hole and at the contact surfaces of the head are moved exactly onto the original geometry, by less
than a third of a cell. The mesh itself is not changed, because moving its nodes inverted cells at the edge of the hole.

**Symmetry.** Only a part of the mesh is computed if part, supports, loads and result are symmetric with respect to a plane normal to an axis. A
result is never exactly symmetric, because its triangles differ from side to side. It is accepted if the surface lies within 0.1 cells of its
image; one in a thousand points may deviate by up to 0.5 cells. The center plane is that of the original part, because a result that has lost one
side could be symmetric with respect to a different plane. The conditions, in contrast, must apply to exactly corresponding sides of the mesh.
Otherwise forces and supports would not be in equilibrium.

**Limits.** At most 600,000 cells are computed, which requires about 3.3 GB of the 4 GB available to a page. With a symmetry only the computed
cells count. If already the first mesh exceeds the limit, the job is refused. If the second mesh exceeds it, the first solution is reported
without an error estimate.

**Accuracy.** At a spherical cavity the maximum stress is 12 % too low with 3 cells along the radius and 6 % with 4. For eight results of four
parts, the median difference between both meshes was below 1 % in the regions of highest stress.
