# How Hexactine Core works

Hexactine Core takes a solid part and removes the material it does not need. You say where the part is held, where forces act on it, and
how much material may stay. The core then looks for the stiffest shape with that amount of material. This is called *topology optimization*.

![A bracket, where it is held and loaded, the same bracket divided into cubes, and the lighter result](images/from-part-to-result.png)

*The bracket from this repository, with a quarter of its material left.*

This page gives the overview. Each step has a short page of its own.

## From the file to the result

```mermaid
flowchart TD
    A["Read the file<br>and find its faces"] --> B["Put supports and forces<br>on the faces"]
    B --> C["Divide the part<br>into small cells"]
    C --> D["Compute how the part<br>bends under the forces"]
    D --> E["Move material to<br>where it helps most"]
    E -->|"again, often 100 times or more"| D
    E --> F["Compute stress and<br>save the new shape"]
```

| Step | What happens | Read more |
|---|---|---|
| Read the file | The core reads the surface of the part and groups its triangles into faces, so that you can choose "this hole" or "that side". | [Parts](architecture/parts.md) |
| Supports and forces | Each one belongs to one or more faces. Supports, forces, springs and bolts are possible. | [Parts](architecture/parts.md) |
| Divide into cells | Cubes, or cells that follow the shape of the part. | [Cells](architecture/cells.md) |
| Compute the bending | A large system of equations, solved anew in every round. This takes most of the time. | [Solver](architecture/solver.md) |
| Move the material | Every cell gets a little more or a little less material. | [Optimization](architecture/optimization.md) |
| Stress and saving | The finished shape is computed once more and saved as a file. | [Results](architecture/results.md) |

If the part and its forces are symmetric, the core can compute half of it and mirror the rest: [Symmetry](architecture/symmetry.md).

## The building blocks

The same computations run in two places: on the command line and in the browser.

```mermaid
flowchart TD
    page["A web page"] <-->|messages| module["module<br>runs the core in the browser"]
    cli["topo-cli<br>the command line"] --> geom
    module --> wasm["topo-wasm<br>makes the Rust code callable"]
    wasm --> geom["topo-geom<br>files, faces, cells"]
    geom --> core["topo-core<br>solver and optimization"]
```

- **`topo-core`** does the mathematics. It knows nothing about files or browsers.
- **`topo-geom`** knows parts: it reads files, finds faces and prepares everything for `topo-core`.
- **`topo-wasm`** and **`module`** bring both into the browser, see [How it runs](architecture/how-it-runs.md).
- **`topo-cli`** is the program for the command line, see [its description](command-line.md).
- **`interface`** describes the messages between a page and the core, see [its description](../interface/README.md).

## Four decisions that shape everything

**The same input gives the same result, to the last bit.** It does not matter which computer, which browser or how many processor cores are
used. So a changed result always has a reason that can be found. The one exception is the graphics card, which a page has to ask for.

**A page and the core only exchange messages.** They share no memory, and neither has to know how the other is built. So a page can use another core, and the core can serve
other pages.

**Your data stays on your computer.** The browser itself does the computing. There is no server that receives the part.

**Nothing changes a result silently.** If a shortcut makes the core faster but shifts the result, it is a setting that somebody has to turn on.

## Words used on these pages

| Word | Meaning |
|---|---|
| Cell | One of the many small pieces that the part is divided into for computing. |
| Node | A corner of a cell. The core computes how far each node moves. |
| Mesh | All cells together. If they are equal cubes in rows, it is also called a grid. |
| Density | How much material a place has: 0 is empty, 1 is solid. |
| Compliance | How much the part gives way under its forces. Less is stiffer. The command line prints it for every iteration. |
| Iteration | One round of computing the bending and moving the material. |

## If you want to change the code

- [structure.md](structure.md) lists every file and says where a change starts.
- The [notes](notes/) have the details: exact methods, measurements and exceptions, one file for each page here. They are working notes, dense
  and meant for looking things up.
