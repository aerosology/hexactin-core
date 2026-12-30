# Fixtures

Reference values and test geometry. They are never changed to make a test pass.

| Path | What it is |
|---|---|
| `system-check.json` | Result of the system check, the same bit for bit natively and in every browser |
| `reference/` | Problems and results of the Python version, written by `reference/export.py`. `solid_*.json`: solid parts, by `reference/body_fitted.py` |
| `geometry/` | Our own test part, a bracket as a full block, 80 × 50 × 60 mm, with a blind hole for a pin and two through holes for screws: `bracket.step` (10 CAD faces) and `bracket.stl` (binary, 14,800 triangles, mm). Made by `reference/bracket.py`. `tube.stl`, `plate_with_holes.stl` and `round_cantilever.stl` belong to `reference/solid_*.json` |
| `jobs/` | Jobs for the command line on the bracket and the tube, which the browser tests compute as well; format in [docs/command-line.md](../docs/command-line.md) |
| `examples/` | The example setups of the Python version, unchanged |

## Reference cases

Each case is a JSON file; the six small ones also have a `.bin` file with arrays.

| Case | Cells | Iterations | For |
|---|--:|--:|---|
| `beam_2d` | 1,200 squares | 80, up to β = 128 | optimality criteria in 2D |
| `block_hex` | 1,024 cubes | 60, up to β = 128 | 3D as a grid and as a free mesh |
| `block_tet` | 6,144 tetrahedra | 60, up to β = 128 | free mesh |
| `block_zones` | 1,024 cubes | 60, up to β = 128 | `block_hex` with a solid and a void zone |
| `mechanism_2d` | 1,600 squares | 60 | MMA, springs, zones |
| `block_directions` | 1,024 cubes | 60 | `block_hex` with a fixed force, one of any direction and one that turns in a plane |
| `beam_3d_24` | 41,472 cubes | 80, up to β = 128 | history only |
| `beam_3d_48` | 331,776 cubes | 80, up to β = 128 | history only (before the report and for speed) |
| `shell_3d` | 190,080 hexahedra | 10 | history only; the mesh is `meshes/shell_3d.xdmf` of Grumium/fenitop |

- `history` has one row per iteration with the columns of `history_columns`. Compliance and volume belong to the design the iteration
  started with, `change` is the largest change of a cell density in the update that followed.
- `from` names the commits of the Python repositories.
- Cases with arrays were solved with a direct solver; the others with CG to a relative residual of 1e-10.
- Written again on another machine (2026-12-25), `beam_2d`, `block_hex` and `block_tet` agree to 3e-8 and `mechanism_2d` does not: two nodes lie
  exactly on the border of its springs (y = ±1.5), and rounding decides whether they belong to them. Its arrays are what it was computed with, so
  compare with these and not with the regions of the example.
- `mechanism_2d` makes the movement along `output_load` as **small** as it can, so its output moves against that direction. In the core the output
  moves along `Problem::output`; `topo-cli` turns the sign.
- `block_directions` has its fixed force in `load`; `turning` lists the others with their `mode` and `direction_angle`, and `spread_0`, `spread_1`
  hold for each node the share of its size that acts there. Its compliance is √(mean² + (`conservatism` · standard deviation)²).
- The convergence limit was switched off, so every case runs the full number of iterations.

## Solid parts

Compliance of three solid parts, nothing optimized, on meshes that follow their curves: what the grid of cubes has to meet within 1 %.
They do not come from the Python version, but from Gmsh and scikit-fem.

| Case | Part | Held | Loaded | Compliance | Estimated error |
|---|---|---|---|--:|--:|
| `solid_tube` | tube 9/5, 30 long, along y | end y = 0 | end y = 30, across | 6.48775 | 0.007 % |
| `solid_plate_with_holes` | plate 60 × 30 × 6, holes of 10, 8 and 8 | wall of the left hole | wall of the right hole, along x | 1.42446 | 0.06 % |
| `solid_round_cantilever` | bar 40 × 10 × 12 along x, then a half cylinder | end x = 0 | the half cylinder, down | 0.965579 | 0.003 % |

- `surface` is the STL, relative to `fixtures/`. All its points lie on the exact part; a full circle has 360 pieces.
- `material` and `conditions` are written as in `optimize-part` of `interface/protocol.ts`. The numbers of the triangles count from 0
  in the order of the STL file. The half cylinder runs smoothly into the flat sides, so its triangles are only a part of a face found by angle.
- A support holds every point of its face, a force is spread evenly over the area. `compliance` is force times displacement.
- `volume` is that of the exact part, `surface_volume` that of the STL (less than 0.01 % apart).
- `meshes` has the results on three meshes of second-order tetrahedra, from coarse to fine. `size` is the edge length; toward the edges of
  the held face, where the stress is singular, it falls to `finest` times that. `compliance` is the value they run to, for an error
  that falls with the size to the power of 1.5, and `relative_error` its distance from the finest mesh.

The first values for the tube, 6.4769 and 6.4827, come from meshes without the finer edges and are a little too small.
The script computes them again as its check and stops if one is more than 0.1 % off.

## Arrays

Little endian, row by row, one after the other in the `.bin` file; `arrays` in the JSON gives type, shape and byte offset. The offsets
are **not** aligned: copy an array out before viewing it as `f64`.

| Array | Shape | Meaning |
|---|---|---|
| `nodes` | nodes × dimension | coordinates |
| `cells` | cells × nodes per cell | node numbers. In squares and cubes the local nodes `i` and `i ^ 1`, `i ^ 2`, `i ^ 4` share an edge (not the VTK order), and the local axes need not be x, y, z in that order |
| `fixed` | nodes × dimension | 1 where the component is held at zero |
| `load` | nodes × dimension | nodal forces |
| `zones` | cells | 0 free, 1 solid, 2 void |
| `design` | cells | cell densities after the last iteration |
| `physical` | nodes | filtered and projected nodal densities after the last iteration |
| `springs`, `output_load` | nodes × dimension | mechanisms only: spring stiffness per component and the unit load at the output |

2D cases are plane strain with thickness 1.

## Writing them again

The cases of the Python version: only on a machine with FEniCSx and that version; the commands are in the head of `reference/export.py`. FEniCSx comes from conda-forge
(`fenics-dolfinx=0.11 mpich petsc4py h5py scipy meshio`), also in a cloud environment.
The solid parts: anywhere with uv, `uv run reference/body_fitted.py`, about two minutes. Run again, it writes the same files byte for byte.
