# Evaluation and export

[Overview](../ARCHITECTURE.md)

The optimization yields a continuous density field. This page describes how a solid part is derived from it, how stress and displacement are
determined, and which files can be written.

## Solid part

The surface of the part is the isosurface $`\bar\rho = 0.5`$ of the physical density, extracted by marching cubes [[1]](#references). As long as a
run has not yet produced densities near 1, half of the largest density is used instead.

## Stress and displacement

At the end of a run the solid part, not the density field, is analyzed under the same loads: material above the threshold has the full stiffness,
everything else a relative stiffness of $`10^{-6}`$. Places where loads act count as solid to a depth of about half a cell, so that a gap in the
design does not leave a load without material. [Body forces](optimization.md#body-forces) act on the solid material only. In cells crossed by the
isosurface, each integration point is weighted with the share of material around it. Bodies on which neither a load nor a body force acts are left
out. The analysis takes about as long as one iteration.

**Stress recovery.** In linear elements the strain is most accurate at the integration points, whereas the largest stress usually occurs at the
surface. For each node a linear function is therefore fitted to the strains at the surrounding integration points by weighted least squares and
evaluated at the node, similar to superconvergent patch recovery [[2]](#references). The weights are the stiffnesses, so void has practically no
influence. The result is the von Mises stress

```math
\sigma_{\mathrm v} = \sqrt{\tfrac12 \left[ (\sigma_{xx} - \sigma_{yy})^2 + (\sigma_{yy} - \sigma_{zz})^2 + (\sigma_{zz} - \sigma_{xx})^2 \right]
+ 3 \left( \sigma_{xy}^2 + \sigma_{yz}^2 + \sigma_{zx}^2 \right)} .
```

**Reactions.** For each condition the core reports the mean displacement of its faces, or the force and moment by which it holds the part. All
reactions balance the loads, including body forces, within the tolerance of the solver.

**Unconnected bodies.** Bodies of the solid part that are connected to no support have no weight, since they are not part of the structure.

**Parts that carry no load.** If the void accounts for more than 1 % of the work of the loads, no continuous load path exists, for example because
the run was stopped too early. No values are reported in this case.

## Recalculation on a body-fitted mesh

On a grid of cubes the isosurface cuts the cells, and the peak stress is typically underestimated by 7 to 20 %. A recalculation provides more
accurate values and an estimate of the discretization error:

```mermaid
flowchart LR
    A["Surface of<br>the result"] --> B["Body-fitted<br>mesh"] --> C["Analysis"]
    C --> D["Mesh with cells at least<br>1.4 times smaller"] --> E["Analysis"] --> F["Comparison at<br>the same points"]
```

The difference between the two solutions indicates the remaining error. If the second mesh cannot be generated or exceeds the available memory,
only the first solution is reported, without an error estimate.

At re-entrant sharp corners and at the edges of rigid supports the exact solution of linear elasticity is singular. The computed stress there
grows without limit as the mesh is refined and has no physical significance.

### Finished parts

`check-part` applies the same method to a part whose surface is given, for example a STEP file that was saved before. Three things differ:

- **Cell size.** No optimization has set one. The search starts with 55 % of the mean thickness $`2V/A`$, and with at least 30,000 cells, and takes up to
  25 sizes, each 7 % smaller than the one before. The second mesh gets three attempts, since each takes longer than the whole first analysis.
- **Tolerance.** 1 % of the points of a mesh may be farther than 0.6 cells from the surface, and 0.1 % farther than 0.9 cells. For results these limits are
  0.1 % and no point at all. They refuse nearly every mesh of a smooth STEP part, although the values hardly differ.
- **Sharp edges.** The result marks the points within two cells of a re-entrant edge of 30° or more. The stress there has no final value.

| Part | Cells | Time, 4 threads | Natural frequency | Highest stress |
|---|--:|--:|--:|--:|
| Bracket with a smooth free surface | 49,366 and 130,699 | 33 s | 101.5 Hz (101.2) | 17.6 (17.0) |
| Struts with a mean thickness of 0.76 mm, one mesh | 195,914 | 61 s | 84.6 Hz (85.9) | 650 at a sharp edge (945) |

In parentheses: quadratic tetrahedra with 0.5 mm edges at the sharp edge. Stresses are in N/mm².

## Export

| Format | Content |
|---|---|
| STL | Triangulated surface |
| STEP | Solid for CAD systems. If the original part was a STEP file, its remaining faces keep their exact geometry; otherwise all faces are plane facets. A [part made of struts](struts.md#step-file) has true cylinders, and on request a result has [curved faces](smooth.md). |
| Gmsh 2.2, VTK | Mesh; in VTK with densities, stress and displacements where available |

For STL and STEP the isosurface is intersected with the original part, so faces such as bores keep their shape, and bodies that connect no load
with a support are removed.

The command line writes STL, Gmsh and VTK files. Its STL file is not intersected with the original part and retains unconnected bodies; for a
recalculation it performs the same intersection as the browser. See [Stress and displacement](../command-line.md#stress-and-displacement).

---

Accuracy and recalculation in detail: [working notes](../notes/results.md)

## References

1. W. E. Lorensen, H. E. Cline: Marching cubes: A high resolution 3D surface construction algorithm. *Proceedings of SIGGRAPH '87*, 163–169.
   [doi:10.1145/37401.37422](https://doi.org/10.1145/37401.37422)
2. O. C. Zienkiewicz, J. Z. Zhu: The superconvergent patch recovery and a posteriori error estimates. Part 1: The recovery technique.
   *International Journal for Numerical Methods in Engineering* 33 (1992), 1331–1364.
   [doi:10.1002/nme.1620330702](https://doi.org/10.1002/nme.1620330702)
