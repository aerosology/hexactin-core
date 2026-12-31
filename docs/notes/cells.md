# Notes: Meshes

> **Working notes for whoever changes the code:** dense, with measurements and exceptions. For the methods read [cells.md](../architecture/cells.md).

## Hexahedra along the surface

**Hexahedra along the surface** (`fitted/`, `body_fitted`). From a closed surface alone, without anything to choose but the size of the cells. Three kinds
of parts get rows throughout, in any position and unit:

- *Round tubes with holes across the wall* (`tube.rs`): meshed unrolled, then rolled up in layers. Lines through the wall follow the bore close to a hole.
- *Flat faces and cylinders along three directions at right angles* (`blocks.rs`): bricks between lines through the faces, and around each cylinder a block with
  even rings.

- *Flat parts with any outline* (`plate/`): see below.

`shapes.rs` finds planes and cylinders, `rows.rs` finds the numbers of cells closest to the wanted size that match around every block, exactly
the same for mirrored rows; then the points in between are smoothed.

*Where the part is mirrored* across one of the directions of the rows, a border between cells follows the plane and the mesh is mapped onto itself
(`mirror.rs`),
so that a [symmetry](symmetry.md) can leave out the cells beyond. There are then at least as many cells between two faces as without the plane. In a few
cases, mostly with cells about as large as a thin wall, only a mesh without these borders works; then that one is made.

*Flat parts* (`plate/`) of the same thickness throughout, with any outline and any holes. The outline is meshed in its plane and stacked in layers: a single one
for a plane problem (`flat_fitted`, `layer` of the job `fit-mesh`), otherwise an even number. The rows follow the outline and every hole, and only a
few nodes have other than four cells around them: twelve for a disk with four holes, the fewest possible for such rows, whatever the size of the cells.

1. `pose.rs`, `outline.rs`: coordinates that hardly depend on where the part lies. Of a mirrored part a half or a quarter is meshed and unfolded.
2. `triangles.rs`: triangles between the outline and points inside [[2]](../architecture/cells.md#references) [[3]](../architecture/cells.md#references).
3. `field.rs`: at each point the direction of the rows, all four ways equal. It is a complex number to the fourth power, alternately smoothed and
   normalized to length 1
   [[4]](../architecture/cells.md#references), and follows the outline for the first few rows, so that the irregular nodes keep away from the holes.
4. `map.rs`: coordinates that grow by one from row to row along these directions [[5]](../architecture/cells.md#references). Where the directions do
   not close around an
   irregular point the plane is cut; the jumps across the cuts and the outline get whole numbers, one after another, the closest first.
5. `squares.rs`: the unit squares of these coordinates are the cells. The points at the rim move onto the outline, and those inside are smoothed
   if that improves the worst cell.

If the coordinates overlap, other sizes are tried, also larger cells each divided into 4 to 25. Of 13 outlines in 13 sizes, 167 of 169 get a mesh; the
others are
refused where a single layer is asked for, and otherwise get the next one.

*All other parts* (`overlay.rs`), and those that the ones above cannot mesh:

1. `voxels.rs`: cubes along the largest flat faces, with lines through them; those at least half inside stay. Cubes that touch only in an edge or a corner are
   connected or separated. Around a hole cubes are removed as long as the remaining ones stay connected. A wall with a slight draft keeps the same
   cubes over its whole height.
2. Each outer side gets the face of the part it lies on. Faces on which the cubes form steps get a layer of cells, holes two rows.
   The floor of a blind hole gets its rows together with the wall: rows on the wall alone would lie on the floor with a gap in between.
   Over a ledge up to a few cells wide (`ledges.rs`) there are no cubes at all, but rows from the wall below it to the wall beyond.
3. `smooth.rs`: the points are moved until the sides lie on their faces and the cells are close to cubes. Inverted cells are corrected
   [[6]](../architecture/cells.md#references). Where a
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

Walls loaded in bending benefit from such a mesh only with [bending modes](#bending-modes). Compared at the same error of a solid part, a layer gains
for thin curved walls
(two parts were 2 and 3.5 times faster per iteration) and nothing for thick parts, where cubes with cut borders are as good.

## Mesh continuation

Cubes only, and only when it is asked for (`continuation` in `protocol.ts`), because it shifts the result: the first iterations are computed with cubes
twice as large, their design is the start for the small ones (mesh refinement continuation). `Run` in `core/topo-geom/src/run.rs` does it.

- **The grid** has to be planned for it: an even number of cells along each axis, a multiple of four across a plane that halves it. So every large cube is
  exactly eight small ones, and one that lies in the part has none beside it that is missing.
- **Outside of `Run`** there is only the small grid. Densities and displacements are interpolated to its nodes, a design is given out for its cells. A saved
  design whose eight small cubes are equal everywhere comes from large ones and goes on with them.
- **β, the number of the iteration and the asymptotes of a mechanism** go on. The contact of bolts is found again.
- **Where large cubes do not work** (a zone too thin for them, a solver that does not converge), the run goes on with the small ones.

## Bending modes

**Bending modes** (`Parameters::bending_modes`, off unless asked for, free meshes only). A hexahedron with linear shape functions cannot represent the shape
of a bent wall and responds with spurious shear strain. With the setting each cell gets nine additional displacements, 1 - ξ² along each of its axes
in x, y and z [[7]](../architecture/cells.md#references); this form passes the patch test on warped cells. Neighbors do not share them, so each cell
eliminates its own
(`Bending` in `mesh/cells.rs`): matrix, solver and design keep their size, and the derivative needs nothing extra.

- A strip twenty times as long as thick, cells twice as long as thick, displacement of the end and stress at half the length relative to beam theory:

  | Cells through the thickness | 1 | 2 | 4 |
  |---|--:|--:|--:|
  | without | 0.37, 0.35 | 0.70, 0.67 | 0.90, 0.88 |
  | with | 0.99, 1.00 | 1.00, 1.00 | 1.00, 1.00 |

- Where the density changes inside a cell, the cell is also softer than without. So compliances of the same design differ a little, also without bending.
- The more a cell deviates from a parallelepiped, the smaller the gain. Prisms, pyramids and tetrahedra have none.
- Cubes in a grid do without: there all cells share one matrix, which with a cut or a varying density the modes would not. Asking for both is refused.
