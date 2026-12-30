# Using symmetry

[Overview](../ARCHITECTURE.md)

Many parts are the same on the left and on the right. If their supports and forces are too, the best shape is usually wanted symmetric as well.
The core can guarantee that, and often save half of the work.

Nothing happens on its own: the core finds the symmetries of a part, and somebody chooses which of them to use.

## What it looks for

- Mirror planes across x, y or z
- Diagonal mirror planes, between two of these directions
- Quarter turns, as in a square plate with four equal holes

All of them go through the middle of the part. Supports and forces have to fit as well, not only the shape.

## What it gains

```mermaid
flowchart TD
    A["A symmetry is chosen"] --> B{"Can one side stand<br>for the whole part?"}
    B -->|yes| C["Compute one side only<br>and mirror the result"]
    B -->|no| D["Compute the whole part<br>and make the result symmetric"]
    C --> E["Symmetric and about<br>twice as fast"]
    D --> F["Symmetric, same speed"]
```

With cubes, one side is enough for the mirror planes across x, y and z. Two such planes leave a quarter, which is about 3 to 4 times as fast on
large grids. Diagonal planes only work this way with cells that follow the shape, not with cubes. For quarter turns the whole part is always computed.

## Forces that point the other way

Sometimes the mirror image of a force is exactly its opposite. Picture a beam that is pressed down at its end, and a mirror plane between its top and bottom.
The best shape is still symmetric, because a part is equally stiff in both directions. The core recognizes this and uses such a plane too.
The exception is a bolt, because it can only push.

---

Details: [notes on symmetry](../notes/symmetry.md)
