# The command line

```bash
cd core
cargo build --release -p topo-cli        # makes target/release/hexactine
```

## `hexactine faces <file> [--angle A]`

Lists the faces of an STL or mesh file (`.msh`, `.vtu`, `.vtk`, `.inp`, `.bdf`): number, area, triangles and bounding box. Neighboring triangles
belong to one face while their normals differ by less than the angle, 30 degrees if none is given. The numbers hold for this angle.

## `hexactine optimize <job.json> <result.stl> [--threads N]`

Computes a job, prints a line per iteration and writes the surface around everything denser than one half as a binary STL file. The result is the same
bit for bit on every number of threads, and the same design as in the browser.

```json
{
  "file": "bracket.stl",
  "angle": 30,
  "cell": 2.5,
  "material": { "young": 2000, "poisson": 0.3 },
  "symmetry": ["y"],
  "conditions": [
    { "type": "fixed", "faces": [8, 9], "components": [true, true, true] },
    { "type": "force", "faces": [0], "force": [100, 0, 20], "per": "total" }
  ],
  "parameters": {
    "volumeFraction": 0.4, "penalty": 3, "epsilon": 1e-6, "filterRadius": 3.75, "moveLimit": 0.05,
    "betaInterval": 10, "betaMax": 128, "maxIterations": 100, "tolerance": 1e-5
  }
}
```

- `file` is relative to the job file. `cell` is the edge of the cubes the part is divided into; a mesh file is computed on its own cells, without
  `cell`.
- No unit is assumed: force, material and stiffness have to fit the length of the file. With millimeters and newtons, stiffness is in N/mm².
- `symmetry` may be left out. It keeps the design symmetric: `x`, `y`, `z`, `x=y`, `x=-y`, `y=z`, `y=-z`, `z=x`, `z=-x`, `turn-x`, `turn-y`, `turn-z`.
  A mesh file has to be symmetric itself.
- `"continuation": { "coarseIterations": 60 }` may be left out. So many iterations are then computed with cubes twice as large, which is faster and
  changes the result a little; see [Mesh continuation](architecture/cells.md#mesh-continuation).
- `"mostDisplacement": 0.5` among the parameters makes the part as light as possible, while no point of it is displaced by more than this length.
  `volumeFraction`
  then has to be 1. See "As light as possible" in [the notes](notes/optimization.md#goals).
- Every other parameter is needed, except `mostCompliance` for a mechanism and `conservatism` for forces of uncertain direction, which are needed there and
  only there. What they mean is in `OptimizeParameters` in [interface/protocol.ts](../interface/protocol.ts).
- `"bendingModes": true` among the parameters is for mesh files only and may be left out. Thin walls then need fewer hexahedra; see
  ["Bending modes"](notes/cells.md#bending-modes).
- A misspelled name is refused.

| Condition | Fields beside `faces` |
|---|---|
| `fixed` | `components`: which of x, y, z are held |
| `force` | `force`, `per`: `"total"` or `"area"`; `aim`, optional: `"any"` or `{ "normal": 2, "angle": 15 }` for an uncertain direction |
| `spring` | `stiffness` along x, y, z, `per` |
| `bolt` | `head`: diameter or `null`, `ends`: `[true, true]` |
| `output` | `direction`: what a mechanism is to move |
| `body-force` | `force` along x, y, z per volume of solid material, on the whole part, without `faces` |
| `solid`, `void` | `depth`; `straight`, optional: `true` for only what lies along the normals of the faces, not beside their rim; or, without `faces`, `body`: `{"kind": "box", "min": [0, 0, 0], "max": [5, 5, 5]}` or `{"kind": "cylinder", "from": [0, 0, 0], "to": [0, 0, 5], "radius": 2}` |

All but `bolt` and `body-force` take `"within": { "center": [20, 25, 10], "radius": 6 }` as well: the condition then acts only on what lies that close to the center, on a
flat face a circle. Several can lie on one face.

All but `body-force` take `"within": { "from": [50, 13, 0], "to": [50, 13, 10] }`, then only what lies between the planes through both points, across the line between
them, counts: in a hole, some of its depth. For a `bolt` the line has to run along the hole. Where the stretch ends inside of it, head or nut sit
there, and the room for them up to the end of the hole stays empty.

[fixtures/jobs/](../fixtures/jobs) has seven complete jobs.

**What only the module for the browser does:** it reads and writes STEP files (OpenCascade), cuts the result exactly at the sides of the part (Manifold),
computes stress and deformation, and recalculates a result on a mesh that follows its surface. The surface from the command line may reach up to one
cell beyond the part where material lies at its sides.

**Weight.** `body-force` is the density of the material times the acceleration, in the units of the file: with millimeters and newtons in N/mm³. Steel with
7.85 g/cm³ under gravity along −z has `"force": [0, 0, -7.7e-5]`.

## `hexactine mesh <file> <size> <result.msh|result.vtu>`

Writes hexahedra of about this size that follow the faces of a part, for Gmsh (2.2) or ParaView as the ending of the result says, and prints how well
they fit. Parts it cannot mesh are refused with the reason, see
["Hexahedra along the surface"](notes/cells.md#hexahedra-along-the-surface). `--layer` makes a single layer of cells
in a flat part, for a plane problem. `--angle` is that between faces, 30 if left out. Use `hexactine faces` on the result for the numbers of its faces, and
`"bendingModes": true` in the job for thin walls.

## `hexactine check`, `hexactine run <case.json>`

The system check and the reference cases of `fixtures/reference/`, for tests and speed comparisons; see the head of `core/topo-cli/src/main.rs`.
