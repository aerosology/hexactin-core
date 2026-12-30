# From the densities to a finished part

[Overview](../ARCHITECTURE.md)

At the end of a run every place in the part has a density between 0 and 1. A real part has only "material" or "no material". So the core draws a
surface around everything above a certain density. Everything inside is solid, everything outside is empty. This is the shape you see and save.

## Stress and movement

The core then computes this solid shape once more under the same forces. That takes about as long as one round of the optimization and says:

- how far each place moves
- how high the stress is, where the material is strained the most
- what force each support has to hold

If the shape does not hold together yet, for example because the run was stopped too early, there are no such values.

## Recalculating more exactly

The first values are an estimate: the shape cuts through the cubes, and the highest stress comes out about 7 to 20 % too low. For a better answer the core
can do more work on request:

```mermaid
flowchart LR
    A["The surface<br>of the result"] --> B["Cells that follow it"] --> C["Compute"]
    C --> D["Smaller cells"] --> E["Compute again"] --> F["Compare both"]
```

If both computations nearly agree, the values can be trusted. For some parts only the first one is possible. Then there is nothing to compare, and the
core says so.

At a sharp inner corner the stress has no final value. It keeps growing with smaller cells, whatever the method. That is a property of the
corner, not an error.

## Saving

| Format | What for |
|---|---|
| STL | The shape as triangles, for example for 3D printing |
| STEP | The shape for CAD programs. Needs a STEP file as input. What is left of the original faces stays exact. |
| Gmsh and VTK | The cells for other computing programs, in VTK with density, stress and movement |

Loose pieces that connect no force with a support are left out of an STL or STEP file.

The command line writes STL, Gmsh and VTK. It does not compute stress, does not cut the shape exactly at the sides of the original
part, and keeps loose pieces.

---

Details: [notes on results](../notes/results.md)
