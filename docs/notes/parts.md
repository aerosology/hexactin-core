# Working notes: geometry and boundary conditions

These notes supplement [Geometry and boundary conditions](../architecture/parts.md). They describe the repair of surfaces, bolts and zones in more
detail.

## Repair of a surface

The repair (`repair.rs`) uses only the triangles and their edges. Its steps follow a fixed order:

1. **Duplicate triangles.** Of several equal triangles one is kept. Two triangles that coincide with opposite orientation enclose no volume and
   are both removed. Bodies with a common face are thereby merged.
2. **Open edges.** Points of open edges are joined if they are closer than $`10^{-4}`$ of the diagonal of the part and each is the nearest
   neighbor of the other.
3. **Sheets** attached to the surface along one side only are removed.
4. **Holes.** Every closed loop of open edges with up to 1000 points is filled with a surface of minimal area. Loops that lie in the same plane,
   one inside the other with opposite orientation, belong to the same missing face, so the opening of a hole is not closed. Large holes are
   reported separately from narrow cracks.
5. **Edges with more than two triangles.** Triangles with material between them form pairs, and each pair receives points of its own. The shape
   remains the same. If the surface is written to an STL file and read again, however, the points coincide again.

Walls inside a body and surfaces without two distinguishable sides are reported but not corrected. Surfaces that intersect away from their edges
are not detected. If the wall of a hole is missing, its two ends are closed individually, because nothing indicates that they belong together.

An [orientation](../architecture/parts.md#surface-topology) of the part is applied after check and repair, so neither depends on it.

## Bolts

**Sideways motion.** Besides head and nut, a bolt holds the wall of the hole against motion across its axis. This support acts on a narrow band in
the middle of the hole, or of the selected section, with 20 % of its length.

**Bolt in a section of a hole** (`place/bolts.rs`). If the section ends inside the hole, head or nut rest on a ring at this depth, and the space
above it is kept empty.

- On a grid the contact ring is integrated exactly. Cells whose center lies in the emptied space are void.
- On imported and body-fitted meshes the ring consists of cell sides, so its position can deviate by up to one cell.
- With 12 cells per radius of the hole, the stiffness of a solid plate agrees within 3 % with that of a plate with a real counterbore.
- For export and recalculation the empty space is cut out exactly (`module/src/pockets.ts`).
- A head is refused if the empty spaces of other bolts remove more than half of its contact surface.

**Restricted supports on meshes.** A rigid support restricted to a region of a face is modeled as a very stiff spring on imported and body-fitted
meshes as well, because fixing nodes would hold more or less than the region.

## Solid and void zones

A zone contains the cells whose center lies in it. Its boundary therefore follows the cells. On a free mesh, a zone behind faces also contains
every cell that touches these faces.

**Zones inside a surface** (`place/enclosed.rs`). For each column of cells along z, the intersections with the surface are determined once. A center is
inside if more triangles were entered than left below it, so bodies that overlap or contain hollows are counted correctly. A center that lies
on the surface, up to the single precision of an STL file, belongs to the zone on every side alike; the columns beside it decide where a line
runs along a wall. Parts of a body that are thinner than a cell can lie between the centers and are then missed. An obstacle with 200,000 triangles takes
less than 0.1 s on a grid of 8 million cells.

**Zones behind faces.** By default a zone also extends beyond the edge of its faces, as far as it is deep. With the option `straight` it contains
only what lies perpendicular to the faces, including every cell that the triangles of the faces pass through (`place/straight.rs`):

- Each triangle is considered separately. Between neighboring triangles the region between their normals is included. Behind a convex fillet this
  also holds beyond its center, where the normals have crossed.
- Extremely thin triangles are ignored, because the direction of their normal is dominated by rounding errors of the file.

**Loads and zones.** Forces and outputs omit the parts of their faces that lie in front of void cells, since no material would carry them there.
A force beside the part
passes its whole moment to the remaining faces. Supports are not reduced, because holding void has no effect. With a symmetry the images of the zones are taken into account first.

## Density of a mesh for the display

For display and export the density of a free mesh is interpolated on a grid (`place/sampling.rs`), so all subsequent steps only have to handle
grids. The cells of this grid are normally 0.4 times as long as the distance between the nodes of the mesh. Above 2 million nodes the cells become
larger, up to 0.6 times this distance. Struts with a thickness of one and a half cells remain connected up to this value and break from 0.7 on. If
this is still not sufficient, up to 16 million nodes are allowed, or 8 million for a plane problem. Only beyond that, for thin parts in a very
large bounding box, do the cells grow further.
