# Rebuilding a result as struts

[Overview](../ARCHITECTURE.md)

With little material an optimization yields a framework of struts that are only a few cells thick. Such struts are rough, thicker than necessary,
and their stress and buckling can hardly be calculated on the same cells. This function replaces them by round struts: it reads their layout from the
result, determines their diameters and the positions of their joints, adds cross braces against buckling, and returns a smooth part that has been
recalculated as a solid.

```mermaid
flowchart LR
    A["Result of the<br>optimization"] --> B["Read the<br>struts"] --> C["Diameters and<br>joints"] --> D["Search for<br>other struts"]
    D --> E["Smooth<br>solid"] --> F["Recalculation"] -- "stress too high" --> G["Thicker joints<br>and struts"] --> E
    F -- "limits kept" --> H["Part"]
```

The job `read-struts` performs the first step, `design-struts` all of them. On the command line both are part of
[`--struts`](../command-line.md#a-part-made-of-struts).

## Reading the struts

The density is sampled on cubes with half the cell size, or with the whole cell size above 60 million cubes. Cubes on supports and loads and in solid
zones are fixed. The others are removed one after another from the outside, as long as the connection of the remaining ones does not change
[[1]](#references), until only lines through the middle of the material are left. Dead ends vanish in this step.

Lines between two branches become struts. A line that leaves the straight connection by more than half a strut diameter is divided at the farthest
point. Joints closer to each other than 1.3 diameters are merged, and joints near a plane of symmetry are moved onto it.

Fixed cubes that touch each other form a *pad*, a rigid body to which the struts are attached. A pad on a support is held, a pad on a load receives its
force and moment. Solid zones are pads as well, so struts can end anywhere on them. Their weight acts under body forces. In a solid zone or under a
load a strut ends away from the sides of the part. Otherwise a strut along a side would be cut off lengthwise.

A support holds a rotation if the faces that hold the movement belonging to it are wide enough together. A bolt holds the wall across its axis, and
along its axis and against tilting where a head or nut lies on the part. In the model it holds in both directions, although it only pushes in reality.

Three numbers describe how well struts represent the result:

| Number | Meaning | Limit |
|---|---|---|
| Covered share | Share of the material outside of the pads that lies within the struts | At least 80 % |
| Slenderness | Length in diameters, averaged over the volume of the struts | At least 3 |
| Thickness in cells | Median diameter along all struts | Above 2 recommended |

Below one of the first two limits the result hardly consists of struts (`suitable` is `false`). With two cells or less the optimization has often
omitted struts that would have made the part lighter.

## Model

The struts are modeled as a frame of Euler-Bernoulli beams that are rigidly connected at the joints, with two beams per strut. The unknowns of the
design are the positions of all joints that are not on a pad and the diameter $`d_b`$ of each strut $`b`$. The problem is

```math
\begin{aligned}
\min_{\mathbf x,\, \mathbf d} \quad & V = \sum_b \tfrac{\pi}{4}\, d_b^2\, \ell_b \\
\text{subject to} \quad & \sigma_{\mathrm v,\,b} \le \sigma_{\max}, \qquad \lambda_{\min} \ge \lambda^*, \qquad d_b \ge d_{\min}
\end{aligned}
```

where $`\sigma_{\mathrm v,\,b}`$ is the von Mises stress at both ends of every beam from axial force, bending and torsion, and $`\lambda_{\min}`$ the lowest
buckling factor from

```math
\left( \mathbf K + \lambda\, \mathbf K_\sigma \right) \boldsymbol\varphi = \mathbf 0 .
```

Both limits apply to every load. The struts also have to stay inside the original part and outside of empty zones. At the end on a pad the sides of
the part at this pad do not count, over a length of two diameters: there a strut has to reach the side.

**Symmetry.** Only the share of the part between its mirror planes is computed. A plane counts if the supports and each load permit it and if at least
97 % of the result has its mirror image. A zone then counts for its image as well, as in the optimization. Buckling shapes need not have the symmetry of
the part: they are computed for every combination of symmetric and antisymmetric movement, so no shape is missed. A quarter of a part needs four small
eigenvalue problems instead of a large one.

## Diameters and joints

The problem is solved by a sequence of linear programs. Each step linearizes volume and limits with analytic derivatives and is restricted to a trust
region. A limit may be exceeded at a price, so the method can start from a design that violates it. The linear programs are solved by an interior-point
method.

## Search for other struts

An optimization on coarse cells does not notice buckling and omits thin braces. The search therefore modifies the layout at random and determines the
diameters and joints again after each modification:

- adding a strut between two joints, or between a joint and the mirror image of another one,
- holding a slender strut at its middle,
- removing a strut, replacing two struts in a row by one, merging two joints.

A modification that makes the part heavier is accepted with a probability that decreases during the search (simulated annealing
[[2]](#references), [[3]](#references)). Eight searches with 60 modifications each run side by side. After half and after three quarters of the
modifications the four worse searches continue from the designs of the four better ones. A design that keeps all limits always counts as better than one
that does not. The random numbers are fixed, so the same input yields the same struts with any number of threads. In another unit of length, rounding
can lead the search to another layout.

`stop` ends the search with the best struts found so far.

## Smooth solid

The surface is an isosurface of a distance function. The distances to all struts, solid zones and load plates are combined by a smooth minimum

```math
s(\mathbf p) = -r \ln \sum_i \exp \left( -\frac{s_i(\mathbf p)}{r} \right),
```

which rounds the transitions at the joints. Zones and plates enter with one common distance, that of the nearest. The radius $`r`$ is proportional to the
smallest diameter. Empty zones are subtracted, and the result is intersected with the original part, as for [saving a result](results.md#export). Where
a zone or a side cuts a strut, a rim thinner than about a third of the smallest diameter is left out: it would be sharp, and no mesh could follow it. Under
each load the part receives a plate, at first of the least thickness, which distributes the force. It lies straight behind the loaded face and ends where the
load ends. Where zones overlap, the last one counts, as in the optimization.

## Recalculation and strengthening

The part is analyzed on a [body-fitted mesh](cells.md#body-fitted-meshes) with about three cells across the thinnest strut. At the joints the stress is
up to twice that of the frame model. Where it exceeds the limit, the joint is made thicker with a smooth transition into the struts, up to 1.9 times the
diameter of its thickest strut. If this is not sufficient, or if the stress occurs along a strut, the strut is designed for a lower stress. Joints that
are thicker than necessary become thinner again. A plate under a load becomes up to 30 % thicker in each round where the stress in it is too high, and
stays so. The diameters are then determined anew.

This is repeated until a part keeps the limit and the next one is not lighter, at most eight times. The result is the lightest part that keeps the limit,
or the one with the lowest stress if none does; `holds` states which case applies. If no mesh fits a part, all joints become 5 % thicker and the
recalculation is repeated.

`holds` also states whether the buckling factor is reached, and whether struts are cut off at the sides of the part or at empty zones. In the latter
case the stress belongs to the cut shape, and the buckling factor to whole struts.

The stress directly at supports and within solid zones is not evaluated: at the edge of a rigid support it depends on the mesh.

## STEP file

As plane facets the smooth surface would yield a STEP file of 70 to 240 MB, in which no strut can be selected or measured. For
[saving a STEP file](results.md#export) the part is therefore composed anew:

1. **Struts.** In each strut the longest section in which the surface lies within 2 % of the diameter from the ideal cylinder becomes a true cylinder with
   exactly the designed diameter. It has to be at least 1.8 diameters long.
2. **Joints.** The remaining surface is reduced to fewer, larger triangles by shrinking its edges to points, beginning where the enclosed volume changes
   least [[4]](#references). No point of the old surface lies farther than `deviation` from the new one, and no new point farther than that from the old
   one. Each triangle becomes a plane facet.
3. **Transitions.** A facet needs a straight edge, a cylinder has none. Flat faces lead from these edges outward at an angle of 3.8° or less, and the
   cylinder ends in the arcs of ellipses in which they meet it.
4. **Sides of the part.** The solid is intersected with the original part. If that was a STEP file, its faces keep their exact geometry. In a part of
   triangles the round holes are recognized and become true cylinders again: holes with at least 12 sides that are open at both ends or have a flat
   floor. A hole keeps its plane sides if its wall is interrupted or something else of the part stands in it, and all do if the CAD kernel cannot cut
   them out.

A thirtieth of the thinnest diameter is a good value for `deviation`. Two parts computed with it:

| Part | Triangles of the smooth surface | Faces in the STEP file | File size | Struts with a true cylinder |
|---|---|---|---|---|
| Frame, thinnest strut 5 mm | 104,000 | 6,900 | 18 MB | 16 of 28 |
| Bracket, thinnest strut 1 mm | 585,000 | 12,500 | 36 MB | 74 of 82 |

Struts without a cylinder are too short between the roundings of their joints. A strut that a side of the part cuts lengthwise does have one, which is cut as
well.

The file differs from the recalculated part in two respects. The cylinders are round, while the triangles on them lie within the circle; the STEP file is
therefore up to 3 % heavier than the STL file. The joints have blunt edges between the facets, which raise the stress there by about a tenth: the bracket
was analyzed from its STEP file with another program and had at most 607 N/mm² instead of 546 N/mm², above its limit of 587 N/mm². For a part that is
made from the STEP file, `maxStress` should leave this reserve. The value does not include the screw seats and the sharp inner edges of the original
part, where the stress grows without limit as the mesh is refined. They remain in the file, and `design-struts` does not evaluate the stress in the solid
zones around them either.

## Accuracy and limits

- **Buckling** is calculated for the frame, not for the solid. The factor of the solid was 10 to 15 % lower on the brackets that were compared. Two
  beams per strut contribute up to 2.5 % of this.
- **Weight of the struts.** Under body forces the weight of a strut acts at its ends and its middle. The bending stress caused by its own weight is thus
  up to a quarter too low in the frame model. The recalculation contains it completely.
- **Stress** varies by a few percent from one mesh to another. For a part that is to be manufactured, a recalculation with two meshes is recommended,
  which also estimates the error.
- The search finds a good layout, not necessarily the lightest one. Searches with other random numbers differed by about 3 % in volume.
- Mechanisms, elastic supports and forces of uncertain direction are refused.
- Time depends above all on the ratio of part size to least thickness, since the cells of the recalculation are about a third of this thickness.

## References

1. G. Bertrand, G. Malandain: A new characterization of three-dimensional simple points. *Pattern Recognition Letters* 15 (1994), 169–175.
   [doi:10.1016/0167-8655(94)90046-9](https://doi.org/10.1016/0167-8655(94)90046-9)
2. S. Kirkpatrick, C. D. Gelatt, M. P. Vecchi: Optimization by simulated annealing. *Science* 220 (1983), 671–680.
   [doi:10.1126/science.220.4598.671](https://doi.org/10.1126/science.220.4598.671)
3. K. Shea, J. Cagan, S. J. Fenves: A shape annealing approach to optimal truss design with dynamic grouping of members. *Journal of Mechanical Design*
   119 (1997), 388–394. [doi:10.1115/1.2826360](https://doi.org/10.1115/1.2826360)
4. P. Lindstrom, G. Turk: Fast and memory efficient polygonal simplification. *IEEE Visualization* (1998), 279–286.
   [doi:10.1109/VISUAL.1998.745314](https://doi.org/10.1109/VISUAL.1998.745314)
