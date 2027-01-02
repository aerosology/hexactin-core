# Symmetry

[Overview](../ARCHITECTURE.md)

If geometry, supports and loads are symmetric, the design can be required to be symmetric as well. In many cases it then suffices to analyze a
half or a quarter of the part. Symmetries are detected on request and only applied if they are selected explicitly.

## Candidates and detection

Twelve operations through the center of the bounding box are examined:

- three reflections across the planes normal to x, y and z,
- six reflections across the diagonal planes between two axes,
- three rotations by 90° about x, y and z.

An operation is a symmetry if it maps the surface, the faces and the values of all supports and loads onto themselves. Deviations of up to 0.2 %
of the diagonal of the bounding box are accepted, because triangulations of curved faces are rarely exactly symmetric. Solid and void zones are
not compared; they are united with their images.

## Reduced models

```mermaid
flowchart TD
    A["Selected symmetry"] --> B{"Reflection across a plane<br>between cells, compatible<br>with supports and loads?"}
    B -->|yes| C["Analysis of one side,<br>symmetry conditions on the plane"]
    B -->|no| D["Analysis of the whole part,<br>sensitivities averaged over all images"]
    C --> E["Symmetric design,<br>lower computing time"]
    D --> F["Symmetric design,<br>unchanged computing time"]
```

| Operation | Grid of cubes | Free mesh that is itself symmetric |
|---|---|---|
| Reflection normal to an axis | Reduced model | Reduced model |
| Diagonal reflection | Averaged sensitivities | Reduced model |
| Rotation by 90° | Averaged sensitivities | Averaged sensitivities |

**Position of the plane.** On a grid, the number of cells across the plane is made even, so that the plane lies between cells. For rotations and
diagonal reflections the axes that are exchanged receive equal numbers of cells. The grid of a box without a part (job `optimize`) is not adapted.
A symmetry across the only layer of a plane problem cannot be used.

On a free mesh, a reflection plane that passes through cells leads to averaged sensitivities. A free mesh whose nodes are not mapped onto each
other within $`10^{-4}`$ of the diagonal is refused for the selected symmetry.

**Computing time.** Time per iteration of the whole part relative to that of the reduced model, with 4 threads:

| Case | One plane | Two planes |
|---|--:|--:|
| Grid of 96³ cells | 1.9 to 2.3 | 3.2 to 4 |
| 3D beam, 331,776 cells | 1.8 | – |
| 3D beam, 41,472 cells | 1.4 | – |
| Body-fitted meshes with incompatible modes, 17,000 to 25,000 cells | 1.9 to 2 | 3.6 to 4.2 |

## Symmetric and antisymmetric loads

Loads and, for mechanisms, the output may both be symmetric or both antisymmetric, but not one of each. Several loads that are analyzed
separately can differ, see [below](#several-loads).

Let $`\mathbf n`$ be the normal of the plane and $`\mathbf u`$ the displacement on it.

| Load under reflection | Condition on the plane |
|---|---|
| Unchanged (symmetric) | $`\mathbf u \cdot \mathbf n = 0`$; tangential displacements free |
| Reversed (antisymmetric) | Tangential displacements zero; $`\mathbf u \cdot \mathbf n`$ free |

With a [natural frequency as the goal](frequency-goal.md#course-of-an-iteration) the reduced model is analyzed with both conditions, since a symmetric
part also has antisymmetric shapes. The same applies to [natural frequencies and buckling](eigenvalues.md#solution-method) of a finished part.
Diagonal reflections then lead to averaged sensitivities on free meshes as well.

Loads, outputs and nodal springs on the plane enter the reduced model with half their value. The stress at the nodes of the plane takes the
mirrored cells into account.

The second case is admissible because the strain energy is quadratic in the displacement: reversing the load changes the sign of $`\mathbf u`$ but
not the sensitivities, so the optimal design remains symmetric. An example is a cantilever with a transverse force at its end, with respect to its
horizontal center plane. A [body force](optimization.md#body-forces) is reflected like any other force: the weight is symmetric with respect to
vertical planes and antisymmetric with respect to horizontal ones. Bolts exclude this case, since unilateral contact is not invariant under load
reversal.

### Loads of uncertain direction

Most directions of a [load of uncertain direction](optimization.md#loads-of-uncertain-direction) are neither symmetric nor antisymmetric. But the
analysis solves for one force along each axis, and a reflection at a plane normal to an axis reverses the force along this axis and keeps the other
two. Each of these solutions therefore has its own condition on the plane, and the reduced model is used from version 1.6.0 on. The work of a
symmetric load on an antisymmetric displacement is zero on the whole part and is left out.

The condition is that the nominal direction, the fixed loads and the supports are symmetric or antisymmetric as above, and that each uncertain force
acts on faces that the reflection maps onto themselves. Two uncertain forces that are images of each other vary independently, so they do not permit a
reduced model. Diagonal reflections lead to averaged sensitivities, because they exchange the axes.

Bracket in a grid of 60,800 cells with one force of any direction, one plane, 60 iterations, 2 threads on the command line:

| | Whole part | Half |
|---|--:|--:|
| Computing time | 47 s | 28 s |
| Highest memory use | 79 MB | 47 MB |

The compliances of both differ by $`2 \cdot 10^{-6}`$ at most. An optimizer of the page still receives the whole part from `analyze-part`, since its
designs have as many values as the whole part has cells. A design of the whole part that an earlier version saved is continued on the reduced model.

### Several loads

With several [load cases](load-cases.md) or [loads for an optimizer of the page](../../interface/README.md#using-an-optimizer-of-the-page), each one
has its own solution. A reflection can therefore keep one load and reverse another: the design is symmetric under all of them, and only the condition
on the plane differs from load to load. On the command line, and on request (`mirrorEach`) in the browser, the reduced model is used in this case as
well, each load with the conditions on the planes that belong to it. Without the request the whole part is analyzed and the sensitivities are
averaged. `find-symmetry` reports such a reflection with `each`.

An example is a bracket with one load along each axis:

| Load along | Plane normal to x | Plane normal to z |
|---|---|---|
| x | Antisymmetric | Symmetric |
| y | Symmetric | Symmetric |
| z | Symmetric | Antisymmetric |

Each single load has to be symmetric or antisymmetric by itself, together with its body force. A body force that belongs to no single load acts together
with all of them, so all loads have to behave as it does.
Bolts only permit symmetric loads.

Another condition on the plane is another stiffness matrix, so the matrix is set up once per load and iteration. Without this, loads share it unless
bolts are present. Measured with a bracket in a grid of 331,240 cells, two planes and one load along each axis, 4 threads on the command line:

| | Whole part | Quarter |
|---|--:|--:|
| Processor time of the first four evaluations | 117 s | 27 s |
| Highest memory use | 324 MB | 106 MB |

The compliances of both agree within $`2 \cdot 10^{-7}`$, as do their sum and the compliance of the three forces acting at once on the whole part.
With an acceleration along the axis of each load in addition, the whole part takes 127 s and 338 MB, the quarter 30 s and 109 MB.

Compliance, volume and output displacement always refer to the whole part. Density, stress and displacement are returned for the whole grid as
well; only the saved design (`DesignState.design`) contains the computed cells alone.
