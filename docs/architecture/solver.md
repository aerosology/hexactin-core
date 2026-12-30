# Computing how the part bends

[Overview](../ARCHITECTURE.md)

In every round the core has to find out how far each node of the mesh moves under the forces. Every node has up to three unknowns: its movement
along x, y and z. A part with a million cells therefore has about three million unknowns, and all of them depend on each other.

This is where most of the computing time goes. The core has a method for each kind of problem:

| Problem | Method |
|---|---|
| Parts in 3D | Improve a guess step by step, with the help of coarser grids |
| Flat parts with a single layer of cells | Solve directly |

## Step by step, with coarser grids

The core starts with a guess, looks at how wrong it is, and improves it. It repeats this until the error is small enough. The guess is the
solution of the round before, because the shape has changed only a little since then.

On a fine grid alone this would take very long: each step passes information only from a node to its neighbors, so it crawls through the part.
On a coarser grid the same information arrives in a few steps. So the core uses several grids, each coarser than the one before:

```mermaid
flowchart LR
    A["Fine grid<br>corrects small errors"] --> B["Coarser grid"] --> C["Coarsest grid<br>corrects the bending<br>of the whole part"]
    C --> D["Coarser grid"] --> E["Fine grid<br>much better guess"]
```

This method is called *multigrid*.

## Solving directly

A flat problem has far fewer connections between its nodes. There a direct method is faster: it works through the equations once, in a clever
order. A few steps as above then bring the solution to the same accuracy.

## The graphics card

A page may ask the core to let the graphics card do the step-by-step part. This is still a trial, and it is off by default for one reason: every
graphics card rounds a little differently. The result is just as accurate but no longer the same to the last bit.

The processor checks the accuracy at the end of each solution. If the card fails, the processor takes over and the run continues.

The gain is limited, because the rest of each round stays on the processor. The card only works with cubes.

---

Details: [notes on the solver and the graphics card](../notes/solver.md)
