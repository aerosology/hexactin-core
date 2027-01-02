# Adjusting the surface

[Overview](../ARCHITECTURE.md)

The smooth part made from a density is not exactly the body that the optimization has calculated: it usually keeps a limit with some reserve or
violates it slightly. This function moves its whole surface evenly, inwards where there is a reserve and outwards where a limit is violated, and
recalculates the part each time, until the strictest limit just holds.

```mermaid
flowchart LR
    A["Surface of<br>the result"] --> B["Recalculation"] --> C{"Strictest limit<br>just kept?"}
    C -- no --> D["Next shift"] --> E["Move the<br>original surface"] --> F["Cut with<br>the part"] --> B
    C -- yes --> G["Part"]
```

The job is `adjust-surface`, the option of the command line [`--adjust`](../command-line.md#a-surface-moved-to-the-limits).

## What moves

Only surface that the optimization has made moves. The following stays:

- what the result shares with the sides of the part and with the pockets of its bolts,
- solid zones, while empty zones stay empty.

Holes and the faces of supports and loads are sides of the part, so they keep their place and shape.

With a least thickness, moving inwards stops where a wall reaches it. If both sides of a wall move, each of them may take half of the room that is left.
What is thinner already stays as it is.

## Moving the surface

Moving the points of the triangles along their normals would make the surface intersect itself at inner edges, even with small shifts. Instead the
program calculates the signed distance $`\phi(\mathbf x)`$ to the free surface on a grid, and the moved surface is where

```math
\phi(\mathbf x) = s ,
```

with $`\phi < 0`$ in the material and the shift $`s`$, which is positive outwards. The edge of the grid cells is half of that of the optimization, or the
same above 60 million nodes. Distances are stored only in blocks of 8³ nodes close to the surface, so memory grows with the surface and not
with the volume. The center of the grid is that of the part, so a symmetric result remains symmetric, and its recalculation can use the symmetry. The
surface is extended beyond the sides of the part and then cut with them, which keeps those exact.

Every shift starts from the original surface. Errors do not add up over the rounds.

## Finding the shift

For each limit the program determines the used share $`u`$, for a frequency the limit divided by the value and otherwise the value divided by the
limit. The goal is a share slightly below 1, because the values of two meshes of the same part scatter:

| Limit | Goal for the used share | Where it counts |
|---|---|---|
| Highest von Mises stress | 0.97 | Under each load, not close to supports and loads (filter radius) |
| Largest displacement | 0.99 | Under each load, everywhere |
| Lowest natural frequency | 0.995 | The whole part with the masses it carries |

The strictest limit is the one whose share is farthest above its goal. The logarithm of its share divided by the goal is brought to between -1 % and 0
with the secant method, bounded by the shifts known to be too thin and too thick. The first step estimates that the share changes as much as the volume.
Usually three to six rounds are enough, at most ten are done.

The surface moves by at most 1.5 cells of the optimization. Larger changes are better left to another optimization with more or less material, because it
can also change the layout. The result states in this case whether the limits are violated or leave a reserve.

If the part falls apart or no mesh follows it, the program goes back halfway to the last shift that kept the limits, or to the one that was too thin if
none has kept them yet. A part without a mesh has either become too thin, or a mesh fits again a little farther on. The program therefore tries at most
twice to get past such a shift. It stops a tenth of a cell before a shift that failed. If the best part then uses clearly less than the limits allow,
the result states that they leave a reserve. The result is the lightest part that keeps all limits, or the one that violates them least.

## Recalculation

Each round uses the [recalculation](results.md) on a body-fitted mesh, with one size of cells for all rounds. They are as large as
those of the optimization, but the part has between about 20,000 and 100,000 of them. With fewer, thin places are too stiff and often no mesh follows
them; more multiply the time and hardly change the values. If the mesh is refused, up to eight smaller sizes are tried, and only two as soon as a part
that keeps the limits is known. Pieces that are not connected with the part and smaller than a cell of the optimization are left out.

The natural frequency is calculated on the same mesh, as cells of a grid make thin walls too stiff. Mass is lumped at the nodes, and carried masses follow
the mean movement of their faces as described for [natural frequencies](eigenvalues.md). Lowest eigenvalues are found with the block Davidson method,
preconditioned with an approximate solution of the static problem. In a symmetric part only the share is calculated, once for each combination of
symmetric and antisymmetric movement. Parts with bolts are calculated as a whole, with the contact of the first load.

## Accuracy

- **Clamped bar.** The lowest frequency agrees with beam theory within 1 %, also with a carried mass beyond the end, and within 2 % with a mass beside
  the axis that twists the bar.
- **Thin-walled bracket of aluminum, 30 g, 100 Hz.** Against a fine mesh of quadratic tetrahedra the frequency is 0.3 to 0.8 % too high, depending on the
  number of cells. This is the reason for the goal of 0.995; where a frequency is essential, the final part should be checked with finer cells.
- **Displacement** differs by about 0.6 % and **stress** by about 5 % between meshes of the same part.

## Limits

- Buckling is not checked.
- Mechanisms and forces of uncertain direction are refused.
- The shift is the same everywhere. Where only one place violates the stress, the whole surface moves nevertheless; another optimization with a limited
  stress gives a lighter part then.
