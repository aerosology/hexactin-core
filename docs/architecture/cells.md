# Discretization

[Overview](../ARCHITECTURE.md)

The design domain is discretized either by a regular grid of cubes, whose boundary cells are cut by the surface of the part, or by a body-fitted
mesh, whose cell sides lie on that surface.

![A plate with three holes, discretized by a grid whose cells are cut by the outline, and by a mesh that follows the outline](../images/cubes-or-contour.png)

| | Grid of cubes | Body-fitted mesh |
|---|---|---|
| Applicability | Any closed surface | Most closed surfaces; others are refused with a reason |
| Boundary | Cells weighted by their volume share | Cell sides on the surface |
| Solver | Matrix-free, geometric multigrid | Sparse matrix, algebraic multigrid |
| Computing time per cell | Lower | Higher |
| Preferred for | Solid parts, general use | Thin curved walls, plane problems with curved outlines |

[Mesh files](parts.md#file-formats) bring a discretization of their own, which is used unchanged. It may consist of linear tetrahedra, pyramids,
prisms and hexahedra.

## Finite elements

All cells have linear shape functions (trilinear in hexahedra) for displacements and densities. The stiffness of a hexahedron is integrated at
$`2 \times 2 \times 2`$ Gauss points, that of a tetrahedron at 4, of a pyramid at 8 and of a prism at 12 points. The density is interpolated to
each integration point, so the stiffness varies within a cell.

## Grids with cut cells

The grid covers the bounding box of the part. Cells outside the part do not take part in the computation. For a cell on the boundary, the volume
share inside the part is computed exactly from the triangles of the surface, separately for each of its eight octants. The share of an octant
weights the Gauss point that lies in it:

```math
\mathbf K_e \approx \sum_{q=1}^{8} s_q\, w_q\, E(\bar\rho_q)\; \mathbf B_q^{\mathsf T}\, \mathbf C\, \mathbf B_q , \qquad 0 \le s_q \le 1 ,
```

with the share $`s_q`$, the integration weight $`w_q`$, the strain matrix $`\mathbf B_q`$ and the elasticity matrix $`\mathbf C`$ for unit
stiffness. The method belongs to the family of fictitious domain methods, like the finite cell method [[1]](#references). A curved boundary thus
enters by its true volume and not as a staircase. Loads and supports are integrated over the actual surface, see [Loads and
supports](parts.md#loads-and-supports).

## Body-fitted meshes

The input is a closed surface that bounds a single body without internal cavities, and the desired cell size. At most 3 million cells are
generated. The generator chooses a procedure by the shape of the part:

| Shape | Procedure |
|---|---|
| Round tubes with holes through the wall | Structured mesh of the unrolled wall, mapped back onto the cylinder |
| Plane faces and cylinders along three orthogonal directions | Blocks between the planes, with concentric rings around each cylinder |
| Flat parts of constant thickness | Quadrilateral mesh of the outline, extruded in layers |
| All others | Cubes in the interior, joined to the surface by an adapted layer of hexahedra |

For flat parts the outline is first triangulated [[2]](#references) [[3]](#references). On the triangles a cross field is computed that is aligned
with the outline [[4]](#references); it gives the directions of the cell sides. A parametrization with integer jumps [[5]](#references) turns the
field into rows of cells with few irregular nodes.

In the general procedure the points of the layer are projected onto the faces of the part and smoothed until the cells are well shaped; inverted
cells are corrected in the process [[6]](#references). Regular cells far from the surface stay unchanged. Faces narrower than about 0.6 cells,
such as small chamfers, are omitted. A mesh is refused if its volume deviates by more than 3 % from that of the part, if it misses a face, if more
than 1 % of its sides are farther than half a cell from the surface, or if a cell is nearly degenerate.

## Incompatible modes

Linear hexahedra cannot represent bending: they respond with spurious shear strain and are far too stiff if a wall has only a few cells through
its thickness (*shear locking*). The option `bendingModes` adds the quadratic displacement modes $`1 - \xi_i^2`$ along each local axis $`\xi_i`$,
nine unknowns per cell, in a formulation [[7]](#references) that passes the patch test. These unknowns are internal to a cell and eliminated
before assembly, so the size of the system does not change.

For a bending strip twenty times as long as thick, the end displacement relative to beam theory is:

| Cells through the thickness | 1 | 2 | 4 |
|---|--:|--:|--:|
| Without incompatible modes | 0.37 | 0.70 | 0.90 |
| With incompatible modes | 0.99 | 1.00 | 1.00 |

The option applies to hexahedra of free meshes. The gain decreases with the distortion of the cells.

## Mesh continuation

With the option `continuation` the optimization starts on a grid with cells of twice the edge length, one eighth of the number. The resulting
design is transferred to the fine grid, where the optimization goes on. This shortens the computation but may lead to a different local optimum.
It is therefore off by default. It is available for grids of cubes only.

### Small cells near the material only

In a light part most of the small cells stay empty. With `nearMaterial` only those up to this distance from the material of the coarse design are
computed. All others are left out of the computation as if they did not belong to the part. Volume fraction and volume still refer to the
whole part. The set of cells is determined anew every 10 iterations, so it follows struts that move, become thicker or disappear. The distance
must be at least the filter radius; on a cantilever, twice the filter radius cost 0.7 to 1.2 % of the
stiffness after 120 iterations, three times at most 0.5 %.

| Property | Consequence |
|---|---|
| A strut that the coarse design does not show is not found later. | The coarse phase needs enough iterations to form all struts. |
| As long as the material does not join each load with a support, the design does not yet show where material is needed. | All cells are computed until it does, which is checked every 10 iterations. If a strut becomes thin later, the cells computed so far stay selected. |
| A design with a steep projection hardly changes any more. | The small cells start with $`\beta \le 2`$, and the run needs enough iterations to reach the largest $`\beta`$ again. |

---

Mesh generator and mesh continuation in detail: [working notes](../notes/cells.md)

## References

1. J. Parvizian, A. Düster, E. Rank: Finite cell method. *Computational Mechanics* 41 (2007), 121–133.
   [doi:10.1007/s00466-007-0173-y](https://doi.org/10.1007/s00466-007-0173-y)
2. A. Bowyer: Computing Dirichlet tessellations. *The Computer Journal* 24 (1981), 162–166.
   [doi:10.1093/comjnl/24.2.162](https://doi.org/10.1093/comjnl/24.2.162)
3. D. F. Watson: Computing the n-dimensional Delaunay tessellation with application to Voronoi polytopes. *The Computer Journal* 24 (1981),
   167–172. [doi:10.1093/comjnl/24.2.167](https://doi.org/10.1093/comjnl/24.2.167)
4. R. Viertel, B. Osting: An approach to quad meshing based on harmonic cross-valued maps and the Ginzburg–Landau theory. *SIAM Journal on
   Scientific Computing* 41 (2019), A452–A479. [doi:10.1137/17M1142703](https://doi.org/10.1137/17M1142703)
5. D. Bommes, H. Zimmer, L. Kobbelt: Mixed-integer quadrangulation. *ACM Transactions on Graphics* 28 (2009).
   [doi:10.1145/1531326.1531383](https://doi.org/10.1145/1531326.1531383)
6. V. Garanzha, I. Kaporin, L. Kudryavtseva, F. Protais, N. Ray, D. Sokolov: Foldover-free maps in 50 lines of code. *ACM Transactions on
   Graphics* 40 (2021). [doi:10.1145/3450626.3459847](https://doi.org/10.1145/3450626.3459847)
7. R. L. Taylor, P. J. Beresford, E. L. Wilson: A non-conforming element for stress analysis. *International Journal for Numerical Methods in
   Engineering* 10 (1976), 1211–1219. [doi:10.1002/nme.1620100602](https://doi.org/10.1002/nme.1620100602)
