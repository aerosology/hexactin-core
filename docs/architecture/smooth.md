# Curved faces for STEP

The surface of a result consists of triangles that still show the cells of the optimization. In a STEP file each of them would be a plane face. With `smooth`
the job `save-result` writes few curved faces instead: smooth patches over the surface that the optimization has made, and the exact planes, bores and
other faces of the part where the result touches them.

```mermaid
flowchart LR
    A["Surface of<br>the result"] --> B["Continue beyond<br>the part"] --> C["Layout of<br>quadrilaterals"] --> D["Fit curved<br>patches"]
    D --> E["Cut with the<br>original part"] --> F["STEP file"]
```

The code is in `core/topo-geom/src/smooth/`, the STEP file is written by OpenCascade in the module. The command line does not write STEP files.

## Steps

**Continue beyond the part.** Only the free surface is smoothed, that is, the triangles that do not lie on a side of the part. At the sides it continues
outwards in the direction of their normals, for five cells. The patches therefore have no edge at the sides, and the later cut is exact.
Technically the surface is the zero level of a distance field and is extracted again by marching cubes. The field is computed layer by layer, so it needs no
memory for the whole grid, and far from the surface most nodes are skipped.

**Layout of quadrilaterals.** A field of crosses and a field of grid points are smoothed over the surface from coarse to fine levels [1]. Points that belong to the
same grid point form a region, and where three regions meet there is a triangle. In contrast to [1] the layout is therefore always closed, and it
is used only if it has as many holes as the surface. Pairs of triangles become quadrilaterals, and each face is divided at its center. About 95 % of the
corners then have four faces around them.

**Fit curved patches.** The corners are control points of a Catmull-Clark surface, which is represented by one bicubic Bézier patch per quadrilateral [2]. Where four
patches meet, the curvature is continuous. At the other corners the patches meet along the same curve with a small angle between them. The control points
minimize the squared distance to the surface plus a price for an uneven control mesh, which removes the steps of the cells. Places farther off than
`deviation` gain weight from round to round. A place is only drawn to triangles that face the same way, since otherwise both sides of a thin wall would
collapse.

**Choice.** A side of a patch is about two cells long. The result is accepted if no patch is folded and no place inside the part is farther off than twice
`deviation`. Otherwise layouts of slightly different size are tried, then patches with 0.7 and 0.5 times the length. Parts that are thinner than that and would
be lost are found by measuring in both directions; a result that is more than half a cell off is refused.

**Cut.** OpenCascade joins the patches to a solid, subtracts hollows, and intersects the solid with the original part. Round bores of a part of triangles
become true cylinders beforehand.

## Measurements

In the cloud with four threads, native; `deviation` 0.2 cells:

| Result | Cells | Patches | Farthest off | Time |
|---|---|---|---|---|
| Bracket of the test job, 20 iterations | 2.5 mm | 1,176 | 0.70 mm | 0.9 s |
| Thin-walled bracket, 42 × 44 × 32 mm | 0.5 mm | 3,314 | 0.16 mm | 3.0 s |
| Tube of the test job, strips 2 cells thick | 0.5 mm | 5,394 | 0.22 mm | 11 s |

OpenCascade then takes between 5 and 12 s, in one thread. Results are the same bit for bit with any number of threads.

## Limits

- A mirror-symmetric result yields a file that is symmetric only within the deviation, because the layout is not mirrored. Neither does the
  smoothing use the symmetry to compute less.
- Rounding can decide between two equally good layouts. In other units the file can therefore have other patches, which follow the same surface within the
  deviation.
- Patches at corners with other than four faces meet at angles of up to about 20° at sharp features, typically 2°.
- Plane regions that come from the optimization itself stay slightly curved. Only sides of the part are exact planes.
- Smoothing changes stress, mass and frequency a little. The recalculation uses the triangles, not the curved faces.

## References

1. W. Jakob, M. Tarini, D. Panozzo, O. Sorkine-Hornung: Instant field-aligned meshes. ACM Transactions on Graphics 34 (2015).
2. C. Loop, S. Schaefer: Approximating Catmull-Clark subdivision surfaces with bicubic patches. ACM Transactions on Graphics 27 (2008).
