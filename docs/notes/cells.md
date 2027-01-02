# Working notes: discretization

These notes supplement [Discretization](../architecture/cells.md). They describe the generator for body-fitted meshes
(`core/topo-geom/src/fitted/`) in more detail, and the conditions under which mesh continuation is possible.

## Body-fitted meshes

### Choice of the procedure

The generator tries the procedures in the order of the table. The first two exclude each other. If the applicable one does not succeed, the
procedure for flat parts and then the general procedure are tried.

| Procedure | File | Remarks |
|---|---|---|
| Round tubes with holes through the wall | `tube.rs` | Close to a hole, the lines through the wall follow the hole. |
| Plane faces and cylinders along three orthogonal directions | `blocks.rs` | `shapes.rs` detects the faces; `rows.rs` determines numbers of cells that are compatible around every block and closest to the desired size. |
| Flat parts of constant thickness | `plate/` | See [below](#flat-parts). |
| General procedure | `overlay.rs` | See [below](#general-procedure). |

If a single layer of cells is requested, for a plane problem, only the procedure for flat parts is available.

**Symmetric parts.** If the part is symmetric with respect to a plane perpendicular to one of the directions of its rows of cells, the mesh is
made symmetric as well, with cell boundaries on the plane (`mirror.rs`). Only then can a [symmetry](../architecture/symmetry.md) reduce the number
of cells. In a few cases, mostly with cells about as large as a thin wall, no such mesh exists, and a mesh without this property is generated.

**Independence of position and unit.** Decisions of the generator ignore differences of a thousandth of a cell, because the last digits of a file
depend on its unit and on the position of the part. The mesh of a flat part changes by at most a few percent of a cell if the part is rotated or
reflected. It is bit for bit the same with any number of threads.

### Flat parts

1. **Position** (`pose.rs`, `outline.rs`). The outline is transformed to coordinates that hardly depend on the position of the part. For a
   symmetric part only a half or a quarter is meshed and then reflected.
2. **Triangulation** (`triangles.rs`) of the outline with additional points inside [[2]](../architecture/cells.md#references)
   [[3]](../architecture/cells.md#references).
3. **Cross field** (`field.rs`). At each point the field gives the directions of the cell sides. Since rotations by 90° are equivalent, the
   direction is represented by the fourth power of a complex number, which is alternately smoothed and normalized to length 1
   [[4]](../architecture/cells.md#references). The field follows the outline over the first rows of cells, which keeps irregular nodes away from
   the holes.
4. **Parametrization** (`map.rs`). Two coordinates increase by one from row to row along these directions
   [[5]](../architecture/cells.md#references). Around an irregular node the directions do not close, so the plane is cut there. The jumps across
   the cuts and the positions of the outline are rounded to integers, one after another, beginning with the value closest to an integer.
5. **Cells** (`squares.rs`). The unit squares of these coordinates become the cells. Points at the rim are moved onto the outline; inner points
   are smoothed if this improves the worst cell. The result is extruded in layers. Except for a plane problem their number is even, so that a
   symmetry across the thickness can be used.

Irregular nodes, which have a number of neighboring cells other than four, are rare: a disk with four holes has twelve, regardless of the cell
size, which is the minimum for rows that follow all outlines.

If the parametrization overlaps itself, other cell sizes are tried, including larger cells that are each divided into 4 to 25. In a test with 13
outlines and 13 cell sizes each, 167 of 169 cases yielded a mesh. In the other cases the general procedure is used, or the mesh is refused if a
single layer is requested.

### General procedure

1. **Interior** (`voxels.rs`). A grid of cubes is aligned with the largest plane faces, with grid lines on these faces. Cubes that lie at least
   half inside the part are kept. Cubes that touch only along an edge or at a corner are either connected or separated. A wall with a slight draft
   receives the same cubes over its entire height.
2. **Assignment to faces.** Each outer side of the cubes is assigned to a face of the part. Faces on which the cubes form steps receive an
   additional layer of cells, holes two layers. To make room for these, cubes around a hole are removed as long as the remaining ones stay
   connected. The floor of a blind hole is treated together with its wall, because layers on the wall alone would leave a gap at the floor. At
   narrow ledges, up to a few cells wide, the cubes end at the inner wall, and rows of cells fill the space up to the outer wall (`ledges.rs`).
3. **Smoothing** (`smooth.rs`). The points are moved until the outer sides lie on their faces and the cells are close to cubes. Inverted cells are
   corrected [[6]](../architecture/cells.md#references). If a cell remains poor, its points may leave the face slightly. Cells that are nearly
   cubes and more than six cells away from any point to be moved remain unchanged. For a symmetric part only one side is computed.

Faces narrower than about 0.6 cells and fillets with a radius below the cell size are omitted; the mesh has an edge in place of the fillet. Where
walls are too thin for the additional layers or for these edges, the mesh is generated without them.

### Transfer of conditions

For each triangle of the surface of the mesh, two per quadrilateral cell side, the result `liesOn` of the job `fit-mesh` names the triangle of the
part on which it lies. Loads, supports and faces are transferred by means of these numbers, while the page continues to display the part itself.

### When a body-fitted mesh is worthwhile

At equal error of the result, body-fitted meshes are advantageous for thin curved walls: two test parts took 2 and 3.5 times less time per
iteration. This requires incompatible modes. For solid parts they offer no advantage over a grid with cut cells.

## Incompatible modes

- **Stress.** For the bending strip of the architecture page, the incompatible modes also correct the stress. Relative to beam theory it is 0.35,
  0.67 and 0.88 without them, for 1, 2 and 4 cells through the thickness, and 1.00 with them.
- **Varying density.** Where the density varies within a cell, the modes make the cell slightly softer than without them, even if there is no
  bending. The compliances of a design with and without the modes therefore differ slightly.
- **Grids of cubes** do not offer the modes. Their solver relies on all cells sharing one matrix, which would no longer be the case with varying
  densities and cut cells. A job that requests both is refused.

## Mesh continuation

- **Grid.** The number of cells must be even along each axis, and a multiple of four across a plane of symmetry that halves the grid. Each coarse
  cell then corresponds to exactly eight fine ones. `Run` in `core/topo-geom/src/run.rs` controls the transition.
- **Output.** All results given to the page refer to the fine grid, also during the coarse phase.
- **Transition.** The projection parameter $`\beta`$, the iteration counter and the asymptotes of the method of moving asymptotes are retained.
  The active contacts of bolts are determined again.
- **Failure of the coarse grid.** If the coarse cells are unsuitable, for example because a prescribed zone is too thin or the solver does not
  converge, the run continues on the fine grid.
- **Continuation of a saved run.** A design whose values are equal in each group of eight fine cells is recognized as a design of the coarse
  phase. This phase is continued if the new job requests mesh continuation as well and the number of coarse iterations has not been reached.
  Otherwise the run starts on the fine grid.

### Small cells near the material only

- **Selection.** `opt/near.rs` starts from the cells with a physical density above 0.3, the solid zones and the cells with loads, contacts or masses of devices,
  and adds all cells within the distance, from center to center. With a threshold of one half, struts that are still forming would be lost. In a
  design with diagonal symmetry, cells that have to be equal are selected together.
- **Designs not yet formed.** The selection is used only if the material alone joins each load with supports that hold it along all axes along which
  the part is held. Without this check, a cantilever beam with 15 % material after 20 coarse iterations lost its faint struts, and its compliance
  rose two thousandfold. If the part has a weight, each connected piece of the selection must be held as well.
  This concerns the first selection. Once there is one, struts may become thin again for some iterations, because $`\beta`$ is small after the
  transition. The cells computed so far then stay in the selection, and those near the material are added. Returning to all cells would take the
  time and the memory of the whole part: in the bracket A59 with cells of 0.65 mm for 10 of 70 iterations, with a peak of 1.55 GB instead of
  0.99 GB.
- **State of a run.** The design of an omitted cell is exactly 0, that of a computed one at least $`10^{-12}`$. The saved design therefore contains
  the selection, and a continued run uses the same one. Newly selected cells start with the design 0.001 and new asymptotes, because the
  optimality criteria multiply the design and could not raise a 0.
- **Transition.** $`\beta`$ falls to 2 at most and all asymptotes are reset. In trials with a start at $`\beta = 8`$ the part became 2 % heavier.
- **Every 10 iterations** the part is placed on the grid again and a new `Optimization` is built. The start vectors of the solver are lost,
  which costs a few solver steps.
