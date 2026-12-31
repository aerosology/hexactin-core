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

On a free mesh, a reflection plane that passes through cells also leads to averaged sensitivities. A free mesh that is not mapped onto itself is
refused for the selected symmetry.

On large models, one plane reduces the time per iteration by a factor of about 2, two planes by a factor of 3 to 4.

## Symmetric and antisymmetric loads

Let $`\mathbf n`$ be the normal of the plane and $`\mathbf u`$ the displacement on it.

| Load under reflection | Condition on the plane |
|---|---|
| Unchanged (symmetric) | $`\mathbf u \cdot \mathbf n = 0`$; tangential displacements free |
| Reversed (antisymmetric) | Tangential displacements zero; $`\mathbf u \cdot \mathbf n`$ free |

The second case is admissible because the strain energy is quadratic in the displacement: reversing the load changes the sign of $`\mathbf u`$ but
not the sensitivities, so the optimal design remains symmetric. An example is a cantilever with a transverse force at its end, with respect to its
horizontal center plane. A [body force](optimization.md#body-forces) is reflected like any other force: the weight is symmetric with respect to
vertical planes and antisymmetric with respect to horizontal ones. Bolts exclude this case, since unilateral contact is not invariant under load reversal.

Loads of [uncertain direction](optimization.md#loads-of-uncertain-direction) do not permit a reduced model, as most of their directions are not
symmetric.

Compliance, volume and output displacement always refer to the whole part.

---

Implementation details and measurements: [working notes](../notes/symmetry.md)
