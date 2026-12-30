# Dividing the part into cells

[Overview](../ARCHITECTURE.md)

A computer cannot compute the bending of a whole part at once. So the part is divided into many small cells. Each cell is simple, and together
they behave almost like the real part. Smaller cells are more exact but take longer.

There are two ways to divide a part:

![A plate with three holes, once divided into squares and once into cells that follow the holes](../images/cubes-or-contour.png)

| | Cubes | Cells that follow the shape |
|---|---|---|
| Works for | Every closed part | Most parts. Others are refused with a reason. |
| Speed | Faster, because all cells are alike | Slower for the same number of cells |
| Best for | Thick parts, and most cases | Thin, curved walls |

## Cubes

A box of equal cubes is laid around the part. At a curved side the surface cuts through some of them. The core works out how much of each cube
lies inside the part and counts it only that much. So a round hole does not turn into a staircase in the computation.

## Cells that follow the shape

Here the sides of the cells lie on the surface of the part. The core makes this mesh by itself; you only choose the size of the cells. How it
does that depends on the part:

- Round tubes, blocks with holes and flat plates get tidy rows of cells.
- All other parts are filled with cubes, and a layer of adapted cells connects these with the surface.

Simple cells are too stiff when a thin wall bends. For such walls there is a setting that lets each cell bend by itself (`bendingModes`). One
or two layers of cells are then more exact than eight without it.

## Starting with large cubes

As an option, the core finds the rough shape with cubes twice as large, which is much faster, and then continues with the small ones. This
changes the result a little, so it is off unless somebody turns it on (`continuation`).

---

Details: [notes on meshes](../notes/cells.md)
