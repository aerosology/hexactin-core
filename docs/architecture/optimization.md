# Finding the shape

[Overview](../ARCHITECTURE.md)

The core does not cut material away in one go. It starts with material spread evenly over the whole part and moves it a little in every round,
until a clear shape remains.

![A beam held on the left and loaded on the right: evenly gray at first, then clearer from round to round until black struts remain](../images/iterations.png)

*A beam, held on the left side and pressed down on the right. Black is solid, white is empty. Half of the material may stay.*

## One round

```mermaid
flowchart TD
    A["1. Smooth the densities<br>and sharpen them"] --> B["2. Compute how the<br>part bends"]
    B --> C["3. Ask for each cell:<br>how much would more material help?"]
    C --> D["4. Give useful cells more,<br>the others less"]
    D -->|next round| A
```

1. **Smooth and sharpen.** Smoothing mixes each cell with its neighbors. Without it the result would have struts as thin as a single cell.
   Sharpening then pushes every density towards empty or solid. It starts gently and gets stronger during the run.
2. **Compute the bending.** This is the work of the [solver](solver.md).
3. **Ask what helps.** The core computes for all cells at once how much stiffer the part would get with a bit more material there.
4. **Move material.** The total stays at the amount you allowed. Each density may change only a little per round, so that the shape does not
   jump back and forth.

The run ends when hardly anything changes any more, or after the number of rounds you set.

## Half-filled cells

During the run a cell may be half full, which no real part can be. So the core makes half-filled cells a bad deal: with the usual setting, half
of the material gives only an eighth of the stiffness. It pays off to fill a cell completely or not at all.

## Other goals

"As stiff as possible" is the usual goal. The core knows three more:

| Goal | What you give | What you get |
|---|---|---|
| As light as possible | How far the part may move | The least material that keeps to it |
| A mechanism | Where it is pushed, and which face is to move | A part that passes the movement on by bending |
| Uncertain direction of a force | How far the direction may vary | A part that is stiff for all these directions, not only for one |

## Bolts

A bolt head only holds where the part presses against it. Where that is depends on the shape, and the shape changes all the time. So the core
finds the places that touch before the first round and updates them after each one.

## Stopping and continuing

You can stop a run, look at the shape and let it go on. A saved run can also be continued later. The result then agrees with that of an
uninterrupted run except for tiny differences.

---

Details: [notes on the optimizer](../notes/optimization.md)
