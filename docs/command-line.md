# Command line

[Overview](ARCHITECTURE.md)

The program `hexactine` optimizes parts without a browser, for example in scripts or on a computer without a display. It computes the same design
as the browser, bit for bit, on any number of threads.

## Installation

The program is built from the source code with [rustup](https://rustup.rs), [CMake](https://cmake.org), Git and a C++ compiler. The first
build downloads the C++ library Manifold from GitHub, which trims the result for a [recalculation](#stress-and-displacement).

```bash
cd core
cargo build --release -p topo-cli        # creates core/target/release/hexactine
```

| Command | Purpose |
|---|---|
| [`hexactine faces`](#listing-the-faces-of-a-part) | Lists the faces of a part with their numbers |
| [`hexactine optimize`](#running-an-optimization) | Runs an optimization, writes the result as STL, and on request its stress and displacement |
| [`hexactine mesh`](#creating-a-body-fitted-mesh) | Creates a body-fitted mesh |
| [`hexactine check`, `hexactine run`](#tests-and-reference-cases) | Tests and speed comparisons |

## Example

From the main folder of the repository:

```bash
core/target/release/hexactine faces fixtures/geometry/bracket.stl
core/target/release/hexactine optimize fixtures/jobs/bracket.json result.stl
```

The first command shows which number belongs to which face. These numbers are used in the job file of the second command.
[fixtures/jobs/](../fixtures/jobs) contains eight complete job files.

## Listing the faces of a part

```
hexactine faces <file> [--angle A]
```

Reads an STL file or a mesh file (`.msh`, `.vtu`, `.vtk`, `.inp`, `.bdf`) and prints number, area, number of triangles and bounding box of each
face. Adjacent triangles belong to the same face if the angle between their normals is smaller than `A` (default: 30 degrees). The numbers of the
faces are only valid for this angle.

## Running an optimization

```
hexactine optimize <job.json> <result.stl> [--evaluate <values.vtu>] [--recalculate <values.vtu>] [--struts <struts.stl>]
                                 [--adjust <adjusted.stl>] [--threads N]
```

Prints one line per iteration and writes the surface of the result as a binary STL file. The surface encloses the region with a density above 0.5.

| Option | Meaning |
|---|---|
| `--evaluate` | Writes stress and displacement of the result on the cells of the run, see [Stress and displacement](#stress-and-displacement) |
| `--recalculate` | Calculates the result again on a body-fitted mesh and writes its stress and displacement |
| `--struts` | Rebuilds the result from round struts and writes the part, see [A part made of struts](#a-part-made-of-struts). Requires version 1.9.0. |
| `--adjust` | Moves the surface of the result until the limits just hold and writes the part, see [A surface moved to the limits](#a-surface-moved-to-the-limits). Requires version 1.10.0. |
| `--threads` | Number of threads. Without it the fastest number is searched during the first iterations, starting with all logical processors. The result does not depend on it. |

### Job file

```json
{
  "file": "bracket.stl",
  "angle": 30,
  "cellSize": 2.5,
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

| Entry | Required | Meaning |
|---|---|---|
| `file` | Yes | File of the part, relative to the job file |
| `angle` | Yes | Angle between faces in degrees, as in `hexactine faces` |
| `cellSize` | For STL files | Edge length of the cubes. A mesh file is computed on its own cells and must not have this entry. |
| `material` | Yes | Young's modulus and Poisson's ratio |
| `conditions` | Yes | Loads, supports and zones, see [Conditions](#conditions) |
| `parameters` | Yes | Parameters of the optimization, see [Parameters](#parameters) |
| `symmetry` | No | Symmetries that the design has to keep, see [Symmetry](#symmetry) |
| `cases` | No | Groups of forces that do not act at the same time, see [Load cases](#load-cases) |
| `worst` | No | `true`: the worst of the `cases` counts instead of their mean |
| `vibration` | No | A natural frequency becomes the goal or a limit, see [Natural frequency](#natural-frequency) |
| `continuation` | No | `{ "coarseIterations": 60 }`: computes at most this number of iterations with cubes twice as large first, not available for mesh files, see [Mesh continuation](architecture/cells.md#mesh-continuation). This is faster and changes the result slightly. With `"nearMaterial": 3` the small cubes are then computed only up to this distance from the material, see [Small cells near the material only](architecture/cells.md#small-cells-near-the-material-only); requires version 1.13.0. |
| `struts` | For `--struts` | What the struts have to keep, see [A part made of struts](#a-part-made-of-struts) |
| `adjust` | For `--adjust` | The limits for the surface, see [A surface moved to the limits](#a-surface-moved-to-the-limits) |

**Units.** The program does not assume any units. Force, material and stiffness have to be consistent with the length unit of the file. With
millimeters and newtons, Young's modulus is given in N/mm².

An unknown name in the job file causes an error message.

### Conditions

| `type` | Entries in addition to `faces` | Effect |
|---|---|---|
| `fixed` | `components`: three values `true` or `false` for x, y, z | Holds the marked components |
| `force` | `force`: vector; `per`: `"total"` or `"area"`; optional `aim` or `at` | Force on the faces, in total or per area |
| `spring` | `stiffness`: values along x, y, z; `per`: `"total"` or `"area"` | Elastic support |
| `bolt` | Optional `head`: diameter, without it or with `null` twice the diameter of the hole or the width of its countersink; `ends`: whether a head or nut is at the end with the smaller coordinate and at the other end | Loose bolt in a round hole along x, y or z, whose head and nut transmit only pressure. `faces` are the walls of the hole. |
| `output` | `direction`: unit vector | Output of a compliant mechanism, to be moved in this direction |
| `body-force` | `force`: vector per volume of solid material; no `faces` | Weight of the part or another uniform acceleration, see below |
| `solid`, `void` | `depth`; optional `straight`; or `body` instead of `faces` | Region that always keeps its material or always stays empty |

**Uncertain direction.** `aim` states that the direction of a force is not known exactly: `"any"` stands for all directions, `{ "normal": 1,
"angle": 15 }` for a rotation in the plane normal to y (0, 1, 2 = x, y, z), in which the force has to lie. The angle is normally distributed, and
`angle` is two standard deviations: about 95 % of the directions lie within ±15 degrees. See [Loads of uncertain
direction](architecture/optimization.md#loads-of-uncertain-direction).

**Force beside the part.** `at` is the point where a force acts if it does not lie on the faces, for example the center of gravity of a device that is
mounted on them. The weight of a device of 1.5 kg on two screw holes is, with millimeters and newtons and gravity along −z:

```json
{ "type": "force", "faces": [8, 9], "force": [0, 0, -14.7], "per": "total", "at": [50, 25, 90] }
```

The force acts on all these faces together, including its moment, without stiffening them. It requires `"per": "total"` and cannot be combined with
`aim`. See [Forces beside the part](architecture/parts.md#forces-beside-the-part). This entry requires version 1.4.0.

**Body forces.** `body-force` acts on the material of the whole part. Its `force` is the density of the material times the acceleration, in the units
of the file: with millimeters and newtons in N/mm³. For steel with 7.85 g/cm³ under gravity along −z it is `[0, 0, -7.7e-5]`. See [Body
forces](architecture/optimization.md#body-forces).

**Zones.** A zone extends from its faces to the given `depth`. With `"straight": true` it contains only the region along the normals of the faces,
not the region beside their edges. A zone without `faces` is a body in space:

```json
{ "type": "void", "body": { "kind": "box", "min": [0, 0, 0], "max": [5, 5, 5] } }
{ "type": "solid", "body": { "kind": "cylinder", "from": [0, 0, 0], "to": [0, 0, 5], "radius": 2 } }
{ "type": "void", "body": { "kind": "cone", "from": [0, 0, 0], "to": [0, 0, 5], "radii": [2, 0] } }
{ "type": "void", "body": { "kind": "file", "file": "neighbor.stl" } }
```

| `kind` | Body |
|---|---|
| `box` | Between two opposite corners, with edges along x, y and z |
| `cylinder` | Round, between the centers of its two ends |
| `cone` | The same with the radii at `from` and `to`, one of which may be 0. Requires version 1.4.0. |
| `file` | The interior of the surface in a file, for example a neighboring part that needs its space. The path is relative to the job file, the coordinates are those of the part, and all formats of `hexactine faces` can be read. The surface has to be closed. Requires version 1.4.0. |

A body may extend beyond the part, but it has to contain the center of at least one cell of the part.

**Part of a face.** The optional entry `within` restricts a condition on faces to a region:

| Form | Region | Available for |
|---|---|---|
| `{ "center": [20, 25, 10], "radius": 6 }` | Points within this distance of the center, on a flat face a circle | All except `bolt` |
| `{ "from": [50, 13, 0], "to": [50, 13, 10] }` | Points between the two planes through `from` and `to`, normal to the line between them, for example part of the depth of a hole | All |

Several conditions can thus act on one face. For a `bolt` the line has to run along the hole. If the region ends inside the hole, the head or nut
is located there, and the space from there to the end of the hole stays empty.

### Load cases

Without `cases` all forces act at the same time. With it they act in groups, one after the other:

```json
"cases": [
  { "weight": 1, "forces": [1] },
  { "weight": 2, "forces": [2, 3] }
]
```

| Entry | Meaning |
|---|---|
| `forces` | The numbers of the forces of this load case in `conditions`, counted from 0. A force can be in several load cases and has to be in one. |
| `weight` | Above 0. The optimization minimizes the weighted mean of the compliances; only the ratios of the weights matter. Without effect with a limit (`maxDisplacement`, `maxStress`, `leastFrequency`) and with `vibration`. |

With `"worst": true` beside `cases` the optimization minimizes the highest compliance instead, each multiplied by its weight. The mean can hide a load
case in which the part is much less stiff than in the others. The program prints the compliance of the worst load case without its weight. With
different weights this value jumps when another load case becomes the worst; that does not mean that the optimization diverges.

With the parameter `maxStress` the part becomes as light as possible and keeps the limit in every load case. The program prints the highest stress of
all of them.

Supports and zones belong to every load case, and so does a body force unless one of the load cases names it: then it acts only in those that do.
Twice the force already counts four times as much at equal weight, because the compliance is proportional to its square. Load cases are not available
for mechanisms and forces of uncertain direction.

**Symmetry.** A mirror plane has to keep or to reverse each load case as a whole; a pull across the plane, for example, is reversed by it. The load
cases need not behave alike. Only the symmetric share of the part is computed.

**Results.** `--evaluate` and `--recalculate` write one file for each load case, `values-1.vtu`, `values-2.vtu` and so on for `values.vtu`.

The method is described in [Load cases](architecture/load-cases.md). These entries require version 1.7.0, together with
`maxStress` version 1.11.0, together with `maxDisplacement` version 1.14.0.

### Natural frequency

With `vibration` the lowest natural frequency of the part becomes as high as its amount of material, `volumeFraction`, allows. With `leastFrequency`
the part becomes as light as possible instead, and its lowest natural frequency is at least this value:

```json
"vibration": {
  "massDensity": 7.85e-9,
  "leastFrequency": 150,
  "masses": [{ "faces": [1], "mass": 0.002, "at": [100, 10, 20] }]
}
```

| Entry | Meaning |
|---|---|
| `massDensity` | Mass per volume of the material |
| `masses` | Optional, devices that the part carries on these `faces`: the `mass` and the center of gravity `at`, which may lie beside the part. A device swings along without stiffening the faces. `within` restricts it to a [part of a face](#conditions). |
| `leastFrequency` | Optional, in vibrations per unit of time. `volumeFraction` then has to be 1. |

**Units.** The mass has to fit force and length: with millimeters, newtons and seconds it is given in tonnes. The example is steel with a device of
2 kg and 150 Hz.

**Forces and load cases.** They have no influence on the shape and can be left out. With `leastFrequency` the parameters `maxStress` and
`maxDisplacement` can be added in any combination; the part then keeps all limits under each [load case](#load-cases).

**Output of the program.** Each iteration shows the lowest frequency of the partly dense design, with `leastFrequency` that of the finished part. At the end
the program prints the frequency of the finished part.

**Symmetry.** Mirror planes normal to an axis divide what is computed if they also map the devices onto each other; up to version 1.14.0 the whole
part was computed.

Not available for mechanisms and forces of uncertain direction. The method is described in
[Natural frequency as the goal](architecture/frequency-goal.md). This entry requires version 1.14.0.

### Parameters

The methods behind these parameters are described in [Optimization](architecture/optimization.md).

| Parameter | Meaning |
|---|---|
| `volumeFraction` | Admissible share of the material |
| `penalty` | Exponent $`p`$ of the material interpolation (SIMP) |
| `epsilon` | Stiffness of void relative to the material |
| `filterRadius` | Radius of the density filter, as a length |
| `moveLimit` | Largest change of a density per iteration |
| `betaInterval`, `betaMax` | The projection parameter $`\beta`$ starts at 1 and doubles after this number of iterations, up to the maximum. |
| `maxIterations` | Maximum number of iterations |
| `tolerance` | The run ends when no density changes by more than this value; with a limit [not in every iteration](architecture/optimization.md#update-of-the-design). |

All of these are required. Further parameters apply to certain problems:

| Parameter | Problem | Meaning |
|---|---|---|
| `maxCompliance` | Mechanisms, required; not permitted otherwise | Upper limit of the compliance |
| `conservatism` | Forces of uncertain direction, required; without effect otherwise | Weight of the scatter of the compliance, 0 to 1 |
| `maxDisplacement` | Minimum weight, optional | Makes the part as light as possible while no point moves farther than this length. `volumeFraction` then has to be 1. Not available for mechanisms and forces of uncertain direction. Together with `maxStress` it requires version 1.14.0: the part then keeps both limits. |
| `maxStress` | Minimum weight, optional | Makes the part as light as possible with a von Mises stress of at most this value. The stress is not limited within one `filterRadius` of supports and loads; supports that hold a face only along its normal are not excepted. Single iterations can exceed the value by some percent. The same restrictions apply. |
| `bendingModes` | Mesh files, optional | `true` improves the bending of hexahedra, so thin walls need fewer cells, see [Incompatible modes](architecture/cells.md#incompatible-modes) |
| `solverTolerance` | All, optional | Relative residual at which the solver ends in each iteration, $`10^{-10}`$ to $`10^{-5}`$, default $`10^{-8}`$. $`10^{-6}`$ saves up to a third of the time. For minimum compliance it [changes the compliance by less than 0.1 %](notes/optimization.md#accuracy-of-the-solutions). With `maxDisplacement` or `maxStress` a run that does not settle ends with another part, on average as good. Mechanisms should keep the default. Requires version 1.6.0. |
| `keepsBest` | `maxDisplacement`, `maxStress` or [`leastFrequency`](#natural-frequency), optional | With `true` the result is the lightest design that meets all limits, not the last one, see [Best design of a run](architecture/optimization.md#best-design-of-a-run-with-a-limit). The program then prints its iteration. The checksum is still that of the last design. Requires version 1.8.0. |

### Symmetry

| Entry | Symmetry about the center of the part |
|---|---|
| `x`, `y`, `z` | Mirror plane normal to this axis |
| `x=y`, `x=-y`, `y=z`, `y=-z`, `z=x`, `z=-x` | Mirror plane that contains the third axis and bisects the angle between the two named ones |
| `turn-x`, `turn-y`, `turn-z` | Rotation by 90° about this axis |

A mesh file has to have the symmetry itself.

### Stress and displacement

```bash
core/target/release/hexactine optimize fixtures/jobs/bracket.json result.stl --evaluate cells.vtu --recalculate surface.vtu
```

Both options analyze the finished, solid part under the loads of the job file. They can be used alone or together.

| | `--evaluate` | `--recalculate` |
|---|---|---|
| Mesh | Cells of the run; a mesh file keeps its own cells | Hexahedra along the surface of the result, on two meshes with different cell sizes |
| Shape | Densities above 0.5 count as solid, after a very short run those above half of the largest density | The surface of the result, intersected with the original part, without unconnected bodies |
| Effort | About one iteration | Meshing and analysis for two meshes, from seconds to several minutes |
| Accuracy | Peak stress typically 7 to 20 % too low | More accurate, with a second value for comparison |

The methods and their limits are described in [Evaluation and export](architecture/results.md).

**Files.** The files are written in the VTK format and open in [ParaView](https://www.paraview.org). At each node they contain the von Mises stress
and the displacement, the file of `--evaluate` also the density. The latter includes the whole original part. The stress outside the result has no
physical significance and can be much higher than inside; the filter *Threshold* in ParaView with a density of at least 0.5 hides it.

**Output of the program.** For each evaluation the program prints the largest stress inside the result and one line for each load, support and output
with its number in the job file: the mean displacement of the faces for loads and outputs, and for supports the force and the moment about the
center of the faces that they exert on the part. A support that the result does not touch "does not act on the result".
For a recalculation all values belong to the mesh with the smaller cells, and the largest stress is also given for the larger cells. At sharp
inner corners and at the edges of supports the stress grows with every finer mesh, so the largest value alone can be misleading.

**Load cases.** With [load cases](#load-cases) each has its own file and its own lines in the output.

**File names.** Each result needs a file of its own in an existing folder; the program checks this before the run.

**No values.** If the result does not connect its loads with its supports yet, or if no mesh follows its surface, the program states the reason and
ends with an error code. The STL file and the values that could be calculated are written nevertheless. An older file with the name of values that
could not be calculated stays unchanged. More iterations give the result a clearer
shape; smaller cells help with thin walls.

### A part made of struts

```bash
core/target/release/hexactine optimize job.json result.stl --struts struts.stl
```

With little material a result consists of thin, rough struts. This option replaces them by round struts of the necessary diameter with smooth joints,
adds cross braces against buckling and recalculates the part. The job file states the limits:

```json
"struts": { "thickness": 2, "maxStress": 120, "buckling": 2 }
```

| Entry | Required | Meaning |
|---|---|---|
| `thickness` | Yes | Smallest diameter of a strut |
| `maxStress` | Yes | Highest permitted von Mises stress |
| `buckling` | Yes | Smallest permitted buckling factor: the load can grow by this factor before the struts buckle |
| `search` | No | `false` keeps the struts of the result and only changes diameters and joints. Default: `true` |

With [load cases](#load-cases) the struts keep these limits in each of them; the weights do not matter.

The program prints how well struts represent the result, and the number of struts, volume, largest stress and buckling factor of the part. If no part
keeps the permitted stress, it writes the one with the lowest stress and marks the value as too high. The written part is trimmed at the surface of
the original part. Mechanisms, springs and forces of uncertain direction are refused before the optimization starts.

Method and limits are described in [Rebuilding a result as struts](architecture/struts.md).

### A surface moved to the limits

```bash
core/target/release/hexactine optimize job.json result.stl --adjust adjusted.stl
```

Moves the whole surface of the result evenly and recalculates it until the strictest limit just holds: inwards where the limits leave a reserve, outwards
where one is violated. Supports, loads, zones and the sides of the part stay. The job file states the limits, at least one of the last three:

```json
"adjust": {
  "thickness": 1, "maxStress": 120, "maxDisplacement": 0.2, "leastFrequency": 100,
  "massDensity": 2.7e-9, "masses": [{ "faces": [5], "mass": 1e-3, "at": [0, 25, 30] }]
}
```

| Entry | Required | Meaning |
|---|---|---|
| `thickness` | No | Least thickness that moving inwards may leave. Default: 0 |
| `maxStress` | No | Highest permitted von Mises stress, not counted up to the filter radius away from supports and loads |
| `maxDisplacement` | No | Largest permitted displacement |
| `leastFrequency` | No | Least permitted value of the lowest natural frequency |
| `massDensity` | With `leastFrequency` | Mass per volume of the material. With millimeters and newtons it is given in t/mm³, and the frequency in Hz |
| `masses` | No | Masses that the part carries, for the frequency: `faces` and, as for a [condition](#conditions), `within`, the `mass`, and its center of gravity `at` |

With [load cases](#load-cases) stress and displacement are limited in each of them. The program prints the shift, the strictest limit, and the values
before and after. The surface moves by at most 1.5 cells; if a limit is still violated or leaves a reserve then, the output says so, and another
run with more or less material is the better way. Mechanisms and forces of uncertain direction are refused before the optimization starts.

The method is described in [Adjusting the surface](architecture/adjust.md).

## Creating a body-fitted mesh

```
hexactine mesh <file> <size> <result.msh|result.vtu> [--angle A] [--layer]
```

Divides a part into hexahedra of about the given size that follow its faces. The ending of the result selects the format: `.msh` for Gmsh (version
2.2) or `.vtu` for ParaView. The program prints the number of cells and how accurately they represent the part. If a part cannot be meshed, it
states the reason.

| Option | Meaning |
|---|---|
| `--angle` | Angle between faces, default 30 degrees |
| `--layer` | Creates a single layer of cells in a flat part, for a plane problem |

The mesh can be used as `file` of a job. `hexactine faces` shows the numbers of its faces, which can differ from those of the STL file. For thin
walls `"bendingModes": true` is recommended.

The method is described in [Body-fitted meshes](architecture/cells.md#body-fitted-meshes).

## Differences from the browser

The following functions are only available in the module for the browser:

- Reading and writing of STEP files
- Several natural frequencies of a finished part and their shapes, and buckling
- Rotation of a part in steps of 90° when it is opened
- Trimming of the STL file exactly at the original surface of the part. The STL file from the command line can extend beyond the part by up to one
  cell where material lies at its boundary. A recalculation uses the trimmed shape.

Stress and displacement from the command line equal those of the module for the browser.

## Versions

A job file that works with one version 1.x also works with every later one. A change that breaks this requires version 2.0.

| Stays the same in all versions 1.x | Can change |
|---|---|
| Names, meaning and units in the job file, and the effect of leaving out an optional entry | Computed values, when an error is corrected or a method improved. Results are only identical bit for bit within one version. |
| Numbers of the faces for the same file and angle, if the surface has no defects such as open edges | The mesh that `hexactine mesh` creates. The numbers of its faces belong to the file it has written. |
| The commands `faces`, `optimize` and `mesh` with their options and defaults, and success or failure as exit code | The commands `check` and `run`, and all printed text |
| Formats of the written files, and the names `density`, `von Mises stress` and `displacement` in VTK files | Additional values in VTK files |

New entries, conditions and options can be added in any version; an older version refuses a job file that uses them. Input that contradicts this
description can be refused later even if it is accepted today.

## Tests and reference cases

```
hexactine check [--cells N] [--threads N]
hexactine run <case.json> [--free] [--threads N] [--iterations N] [--half AXES]
```

`check` runs the system check and prints its result as JSON. `run` computes one of the [reference cases](../fixtures/README.md#reference-cases)
and prints the deviation from the reference. For `shell_3d` the arrays have to be created with `core/topo-cli/shell_3d.py` before.

| Option of `run` | Meaning |
|---|---|
| `--free` | Computes cubes with the solver for general meshes, not for plane cases; has to be the first option |
| `--iterations` | Limits the number of iterations |
| `--half` | Computes half or a quarter of a symmetric grid, for example `x` or `xz` for the planes normal to these axes |
