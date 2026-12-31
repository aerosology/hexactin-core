# Notes: Files, faces and conditions

> **Working notes for whoever changes the code:** dense, with measurements and exceptions. For the methods read [parts.md](../architecture/parts.md).

## The geometry

`core/topo-geom` is a crate of its own so that geometry and solver can be written at the same time. It has the
readers (`stl.rs`, `mesh/`), the check of the surface and the face detection (`surface.rs`), and the part in a grid of cubes (`place.rs`): shares
of the cut cells, conditions on faces, thin walls; and the surface of a result (`iso.rs`).
For a plane problem `plan_layer` lays a single layer of cells as thick as the part, so that their size along x and y is free.
A mesh file is computed on its own cells: `place/on_mesh.rs` puts the same conditions on the outer sides of these. For the view and for saving,
`place/sampling.rs` samples its density on a grid, so nothing after the solver has to know free meshes.
Its cells are 0.4 times as long as the distance between the nodes of the mesh. With more than 2 million nodes they grow, but only to 0.6 times: struts of a
cell and a half stay whole up to there and break from 0.7 on. Only a thin part in a very large box, with 16 million nodes, gets larger ones. Beyond
2 million the values reach three cells beyond the part, so that a page that computes on it can sample them on a grid of larger cells. Nodes away from
the part take memory only for the value that is shown.

## Turning a part

`turn` of the job `open-file` (`OpenFile::turn`) swaps coordinates and signs as the last step of reading, after check and repair. So nothing in them can
decide differently for a turned part, and a page may keep its choice of triangles. The points of a mesh turn along.

## Repairing a surface

**Repairing a surface** (`repair.rs`, `repair` of the job `open-file`) happens only when the page asks for it, and says what it changed. It works on triangles
and their edges alone, in this order:

1. Of equal triangles one stays; two that face each other enclose nothing and are removed, so bodies with a common face become one.
2. Points of open edges closer than 1e-4 of the diagonal are joined, if they are each other's nearest.
3. A sheet that is attached to the surface along one side only is removed.
4. Every closed loop of open edges is filled with a surface of minimal area, up to 1000 points. A rim inside a rim in the same plane that runs the other
   way belongs to the same missing face, so a bore stays open. A hole much larger than a gap is reported apart from cracks.
5. At an edge with more than two triangles, those with solid between them become a pair with a point of its own in the middle of the edge. The shape
   stays the same, but reading the surface from an STL again would join them again.

What is not repaired, but reported: walls inside a body, surfaces that intersect each other away from their edges (not searched for), surfaces
without two sides. Two ends of a missing bore are closed one by one, because nothing tells that they belong together.

## Conditions on faces

A **spot** (`place/spot.rs`) limits a condition to a ball around a point: each triangle is cut at the circle in its plane, and loads and springs are
integrated over the pieces. So neither triangles nor cells change its size or place, and several conditions share a face. On an own mesh a held spot
is a rigid spring over its pieces, as for bolts, because nodes would hold more or less than the spot. A **stretch**, between two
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
