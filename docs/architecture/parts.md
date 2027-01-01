# Geometry and boundary conditions

[Overview](../ARCHITECTURE.md)

This page describes how a file becomes a design domain with loads and supports.

## File formats

| Format | Content | Remarks |
|---|---|---|
| STL (text, binary) | Triangulated surface | Contains neither faces nor a unit; faces are detected |
| STEP | Exact boundary representation | Keeps the faces of the CAD model; read by OpenCascade, in the browser only |
| Gmsh 2.2 and 4.1 (`.msh`), VTK (`.vtk`, `.vtu`), Abaqus and CalculiX (`.inp`), Nastran (`.bdf`) | Volume mesh | Used as [discretization](cells.md) without remeshing; linear cells only |

## Surface topology

Triangles are joined into a surface by their common points. The import then determines the number of bodies and their volume, orients all
triangles outwards, and reports defects: open edges (one adjacent triangle), edges with more than two triangles, and edges whose triangles are
oriented inconsistently. Cut cells and body-fitted meshes require a closed surface.

**Repair.** On request the core corrects defects with an unambiguous solution: it removes duplicate triangles and sheets attached to the surface
along one side only, joins nearly coincident points of open edges, fills holes with a surface of minimal area and separates bodies that touch
along an edge. Every change is reported. Defects without a unique solution, such as self-intersections, remain.

**Orientation.** The import can rotate the part about the origin in steps of 90°, for example so that a direction of gravity or the layer of a
plane problem fits the part. Such a rotation only exchanges coordinates and their signs. It therefore causes no rounding error, and triangles,
faces and cells keep their numbers.

## Face detection

Loads and supports refer to faces, but an STL file contains only triangles. Adjacent triangles are assigned to the same face if the angle between
their normals is below a threshold, by default 30° on the command line. A smooth cylindrical hole thus forms one face, while a sharp edge
separates two.

A boundary condition stores the triangles it applies to rather than the number of the face, because the numbering depends on the threshold.

## Loads and supports

| Condition | Mechanical model |
|---|---|
| Support | Displacement prescribed as zero, in all or selected components |
| Force | Surface traction, given as total force or per area, or as a force that acts [beside the part](#forces-beside-the-part) |
| Elastic support | Distributed springs with a given stiffness |
| Bolt | Loose bolt with clearance: head and nut as [unilateral contact](optimization.md#unilateral-contact) |
| Solid zone, void zone | Prescribed density of 1 or 0, behind a face or within a box, a cylinder, a cone or a closed surface |
| Body force | Force per volume of solid material on the whole part: mass density times acceleration, see [body forces](optimization.md#body-forces) |
| Output | Face and direction of the displacement to be maximized, see [compliant mechanisms](optimization.md#compliant-mechanisms) |

A body force belongs to no face. Every other condition can be restricted to a circular region of a face or to a section of the depth of a hole.
The triangles are cut exactly at the limits of the region, so its size does not depend on the mesh.

**Integration on grids.** The surface of the part generally runs through the interior of the cells. A traction $`\mathbf t`$ on the surface
$`\Gamma`$ is converted into equivalent nodal forces by exact integration over the triangles within each cell:

```math
\mathbf f_i = \int_{\Gamma} N_i\, \mathbf t\; \mathrm d\Gamma ,
```

with the shape function $`N_i`$ of node $`i`$. Supports act on the displacement of the surface itself instead of on the surrounding nodes, as
springs with the stiffness matrix

```math
K_{ij} = \int_{\Gamma} k\, N_i\, N_j\; \mathrm d\Gamma .
```

A rigid support corresponds to $`k \to \infty`$. In series with each of these springs lies a thin layer of the adjacent material with the
stiffness $`10\, E(\bar\rho) / h`$ per area. It prevents a support from holding void and keeps the system well conditioned. Its error vanishes
with the cell size $`h`$.

### Forces beside the part

A device mounted on the part pulls at its faces with its weight, but its center of gravity usually lies beside them. Such a force $`\mathbf F`$ with
the point of application $`\mathbf p`$ also exerts the moment

```math
\mathbf M = (\mathbf p - \mathbf c) \times \mathbf F , \qquad \mathbf c = \sum_i w_i\, \mathbf x_i ,
```

where $`\mathbf x_i`$ are the nodes at the faces and $`w_i`$ their shares in a uniform traction, with $`\sum_i w_i = 1`$. Among all nodal forces with
this resultant and this moment, those with the smallest sum $`\sum_i \lVert \mathbf f_i \rVert^2 / w_i`$ are applied:

```math
\mathbf f_i = w_i \left( \mathbf F + \boldsymbol\theta \times \mathbf r_i \right) , \qquad
\mathbf r_i = \mathbf x_i - \mathbf c , \qquad
\sum_i w_i \left( \lVert \mathbf r_i \rVert^2\, \mathbf I - \mathbf r_i \mathbf r_i^{\mathsf T} \right) \boldsymbol\theta = \mathbf M .
```

The sum of the forces and their moment are thus exact on every mesh. The device does not stiffen the faces: they can deform freely, and the
force does its work on the rigid motion that fits the displacements of the faces best. Finite element programs call this a distributing coupling.
A device that in reality stiffens its mounting faces is therefore represented somewhat too flexibly.

For a cantilever with a force on an arm of its own length, the deflection agrees with beam theory within about 3 % for 4 cells across its height and within
1 % for 8.

### Plane problems and meshes

In a plane problem in which all faces are held along z except those perpendicular to the plane, the nodes are held along z exactly, which
corresponds to plane strain.

On imported and body-fitted meshes the same integrals are evaluated on the cell sides, and rigid supports of whole faces are applied to the nodes.

---

Repair, bolts and zones in detail: [working notes](../notes/parts.md)
