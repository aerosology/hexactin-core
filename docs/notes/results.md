# Notes: Results

> **Working notes for whoever changes the code:** dense, with measurements and exceptions. For the methods read [results.md](../architecture/results.md).

## Stress and displacement

**Stress and displacement** are those of the saved part, not of the design with its partly filled cells. When a run ends or is stopped,
`Optimization::solid` runs one more analysis: solid where the density exceeds the level at which the surface is drawn and saved, void elsewhere.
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
  is fitted to the strain at the points around it, each weighted with its stiffness (`stress.rs`). At a circular hole in a
  plate under tension the peak is then 14, 8 and 3 % below the analytical solution with 4, 8 and 16 cells over the radius, where the plain mean gives
  29, 17 and 9 %.

## What each condition does

**What each condition does to that part** (`place/acts.rs`, `Run::effects`): a load or an output moves its faces by the mean of the displacement
over them, weighted as the load is spread; a support, spring or bolt holds the part with a force and a moment about the center of its faces.

- The force of a spring or contact comes from its own stiffness and the movement of its faces, that of fixed nodes from the stiffness of the
  cells around them (`Discretization::answer`) less the loads and springs there. So nothing is spread or estimated, and all
  forces and moments balance the loads within the tolerance of the solver.
- Where two conditions fix the same node in the same direction, each takes an equal share.
- With symmetry they are those of the whole part, also where the loads are reversed. Both halves of a surface are rarely triangulated alike; the
  computed one counts for both, as in the solution (`Acts::mirrored`, on a mesh `Acts::unfolded`).

## Saving

**Saving a result** (`result-save.ts`) runs in the module. The core lays a closed surface around the density as the view shows it;
beyond the last cells the density counts as zero, so the surface reaches past the sides of the part. Manifold (`result-mesh.ts`, the package
`manifold-3d`, 0.6 MB) takes away what the allowed deviation permits, cuts with the triangles of the part and says of each triangle where it
comes from: that tells which bodies join a force with a support. This is the STL file. For a STEP file OpenCascade cuts the same surface
with the original file (`step-save.ts`), so the faces of the part keep their exact geometry. Both libraries are
loaded when they are needed, and nothing keeps them, because their memory cannot shrink.

**Saving a mesh** (`mesh/write.rs`, job `save-mesh`): that of a free mesh, or the cells of a grid that lie in the part as whole hexahedra (`cubes`), as
Gmsh 2.2 or VTK. `open-file` reads both again, coordinates bit for bit. A VTK file can hold the densities. They belong to the nodes, so a cell
gets the mean of its nodes. It can also hold stress and displacement at the nodes, as `recalculate` gives them out with its mesh. The densities at the
nodes of a free mesh are `meshDensity` in the result of an optimization; `density` holds the values on
the grid that displays it.

## Recalculation

**Recalculation** (`recalculate.rs`, job `recalculate`). On a grid of cubes the surface of a result cuts through
cells, and the stress is evaluated across them: the peak is 7 to 20 % too low. So the surface that would be saved is meshed with hexahedra that follow
it and computed as a solid part:

1. The module cuts it as for a file. Bodies smaller than a cell are removed. A triangle on the part takes over the conditions of that place, so forces and
   supports act on what is left of their faces; a total stays the same. Zones do not count any more.
2. `closely_fitted` makes the mesh. A result has thin walls and sharp edges anywhere, so holes get no rows of their own, which could break the walls
   beside them, and faces begin at 60°. A mesh is refused if it is farther than 0.6 cells from the surface, or the surface from the mesh, except for one
   in a thousand points up to 0.9 cells away, such as the tip of an edge: `body_fitted` lets a few folds and lost tips pass, which here would be a
   wrong stress. Then the next size is tried, 7 % smaller, up to nine times. Refused meshes took most of the time, so a mesh that is not close after
   nine of its turns is given up, and one that leaves the surface in the last turns stays as it was before.
   A result of more than 600,000 computed cells in its volume is refused: solving takes about 3.3 GB then, of the 4 GB that a page has.
   For the search for the hole of a bolt and the seats of its heads, the points of the surface beside them are moved exactly onto them, by less than
   a third of a cell. The mesh itself stays: with its nodes moved, cells at the rim were inverted. Where that is not enough for the bolt, the
   next size is tried as well.
   Each mesh is solved once, by `Optimization::solid`; for bolts the job before it only searches what they push on.
3. The same with cells at least 1.4 times smaller, and at least twice as many. The stress of the first mesh is evaluated at the points of the second.
   The second mesh comes with the result, as `mesh`, with both values at all its nodes; `save-mesh` makes a file of it.
   Where the part, its supports and its loads are symmetric across a plane normal to x, y or z, kept or reversed, and the result is too, only a
   share of each mesh is computed: `closely_fitted` ends its cells at the known planes, `Folded` takes the share, and all values come back for the
   whole. A result is not mirrored exactly: its triangles differ from side to side, and slivers point anywhere. So `is_nearly_mirrored` asks only that it
   lies within 0.1 cells of its image, but for one in a thousand points up to 0.5 cells. The middle is that of the part: a result that lost one side
   may be symmetric about a plane of its own, where the loads are not. On the finished mesh each condition must then have exactly the sides of cells
   that its image has beyond the plane (`is_mirrored`); otherwise the plane does not count. A face may end roughly, or on one side only, and forces
   that act on one set of sides and are held on another would not balance. The largest number of cells counts the computed ones.
4. For a look inside, stress and displacement are also evaluated at the nodes of the grid of the density, as for a part with its own mesh (`Sampling`).

At a spherical hollow the highest stress is 12 % too low with 3 cells over the radius and 6 % with 4. Eight results of four parts, smoothed before the
cut, all got two meshes; between these the median change where stress is highest was below 1 %. At sharp inner corners and at the border of a support
the exact stress is infinite, so there it grows with each smaller cell. No second mesh is made beyond that limit, or where memory runs out: a large
thin part may have
one only, and then nothing tells how exact it is.
