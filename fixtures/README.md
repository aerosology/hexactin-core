# Test data

This folder contains the geometry and the reference results with which the core is tested. This page describes their origin, format and meaning.
The values are never changed to make a test pass.

| Path | Content |
|---|---|
| `system-check.json` | Result of the system check, identical bit for bit natively and in every browser |
| `reference/` | Problems with their reference results: [cases of the Python version](#reference-cases) and [solid parts](#solid-parts) |
| `geometry/` | [Parts](#geometry) as STL and STEP files |
| `jobs/` | Eight jobs for the [command line](../docs/command-line.md#job-file) with the bracket and the tube. The browser tests compute them as well. |
| `examples/` | Example problems of the Python version, unchanged |

## Geometry

| File | Part |
|---|---|
| `bracket.step`, `bracket.stl` | Block of 80 × 50 × 60 mm with a blind hole for a pin and two through holes for screws. The STEP file has 10 CAD faces, the binary STL file 14,814 triangles. Created by `reference/bracket.py`. |
| `tube.stl`, `plate_with_holes.stl`, `round_cantilever.stl` | [Solid parts](#solid-parts) with curved surfaces, created by `reference/body_fitted.py` |

## Reference cases

The reference results were computed with the Python version, which is based on FEniTop (see [Relation to
FEniTop](../docs/architecture/fenitop.md)). Each case is a JSON file. The six small cases also have a `.bin` file with
[arrays](#format-of-the-arrays), so the final design can be compared as well.

| Case | Cells | Iterations | Purpose |
|---|--:|--:|---|
| `beam_2d` | 1,200 squares | 80, up to β = 128 | Optimality criteria in 2D |
| `block_hex` | 1,024 cubes | 60, up to β = 128 | 3D, as a grid and as a general mesh |
| `block_tet` | 6,144 tetrahedra | 60, up to β = 128 | General mesh |
| `block_zones` | 1,024 cubes | 60, up to β = 128 | `block_hex` with a solid and a void zone |
| `mechanism_2d` | 1,600 squares | 60 | MMA, springs, zones |
| `block_directions` | 1,024 cubes | 60 | `block_hex` with a fixed force, one of any direction and one with a direction uncertain within a plane |
| `beam_3d_24` | 41,472 cubes | 80, up to β = 128 | Only the history |
| `beam_3d_48` | 331,776 cubes | 80, up to β = 128 | Only the history; also for speed comparisons |
| `shell_3d` | 190,080 hexahedra | 10 | Only the history. The mesh is `meshes/shell_3d.xdmf` of [Grumium/fenitop](https://github.com/Grumium/fenitop). |

**History.** `history` contains one row per iteration with the columns named in `history_columns`. Compliance and volume refer to the design at
the start of the iteration, `change` is the largest change of a cell density in the update that follows. The convergence criterion was
deactivated, so every case runs for the full number of iterations.

**Accuracy.** Cases with arrays were solved with a direct solver, the others with the conjugate gradient method to a relative residual of
$`10^{-10}`$. `from` names the commits of the Python repositories.

**Repeatability.** On another computer `beam_2d`, `block_hex` and `block_tet` were reproduced with a deviation of $`3 \cdot 10^{-8}`$
(2026-12-25). `mechanism_2d` is not reproducible: two nodes lie exactly on the boundary of its spring regions (y = ±1.5), and rounding decides
whether they belong to them. Comparisons must therefore use the arrays of the file, not the regions of the example.

Two cases have special conventions:

- **`mechanism_2d`** minimizes the displacement along `output_load`, so the output moves in the opposite direction. The core maximizes the
  displacement along `Problem::output`; `topo-cli` therefore reverses the sign.
- **`block_directions`** contains its fixed force in `load`. `turning` lists the forces of uncertain direction with `mode` and `direction_angle`.
  `spread_0` and `spread_1` state for each node the share of the force that acts there. The compliance is $`\sqrt{\mu^2 + (\kappa \sigma)^2}`$
  with the mean $`\mu`$, the standard deviation $`\sigma`$ and $`\kappa`$ = `conservatism`.

## Solid parts

These cases contain the compliance of three solid parts with curved surfaces, without optimization. They were computed with Gmsh and scikit-fem on
meshes that follow the surface. The grid of cubes has to agree with them within 1 %.

| Case | Part | Support | Load | Compliance | Estimated error |
|---|---|---|---|--:|--:|
| `solid_tube` | Tube with diameters 9 and 5, length 30, along y | End y = 0 | End y = 30, transverse | 6.48775 | 0.007 % |
| `solid_plate_with_holes` | Plate 60 × 30 × 6 with holes of diameter 10, 8 and 8 | Wall of the left hole | Wall of the right hole, along x | 1.42446 | 0.06 % |
| `solid_round_cantilever` | Bar 40 × 10 × 12 along x, with a half cylinder at its end | End x = 0 | Half cylinder, downwards | 0.965579 | 0.003 % |

| Field | Meaning |
|---|---|
| `surface` | STL file, relative to `fixtures/`. All points lie on the exact surface; a full circle has 360 segments. |
| `material`, `conditions` | As in `optimize-part` of [protocol.ts](../interface/protocol.ts). Triangles are numbered from 0 in the order of the STL file. |
| `compliance` | Force times displacement, extrapolated from the two finest meshes under the assumption that the error is proportional to the size to the power of 1.5 |
| `relative_error` | Deviation of the finest mesh from `compliance` |
| `volume`, `surface_volume` | Volume of the exact part and of the STL file; they differ by less than 0.01 % |
| `meshes` | Results on three meshes of second-order tetrahedra. `size` is the edge length. Toward the edges of the supported face, where the stress is singular, it decreases to `finest` times this value. |

A support holds all points of its face, and a force is distributed uniformly over the area. The half cylinder joins the flat sides tangentially,
so its triangles are only part of a face detected by the angle.

As a check, the script also computes the tube without refinement at the edges and stops if a result differs by more than 0.1 % from the earlier
values 6.4769 and 6.4827. These are slightly too small because of the missing refinement.

## Format of the arrays

The arrays are stored one after the other in the `.bin` file, in little-endian byte order and row by row. `arrays` in the JSON file states type,
shape and byte offset. The offsets are **not** aligned, so an array has to be copied before it is read as `f64`.

| Array | Shape | Meaning |
|---|---|---|
| `nodes` | nodes × dimension | Coordinates |
| `cells` | cells × nodes per cell | Node numbers. In squares and cubes the local node `i` shares an edge with `i ^ 1`, `i ^ 2` and `i ^ 4`, which differs from the order of VTK. The local axes can be in any order. |
| `fixed` | nodes × dimension | 1 where the component is fixed |
| `load` | nodes × dimension | Nodal forces |
| `zones` | cells | 0 free, 1 solid, 2 void |
| `design` | cells | Cell densities after the last iteration |
| `physical` | nodes | Filtered and projected nodal densities after the last iteration |
| `springs`, `output_load` | nodes × dimension | Mechanisms only: spring stiffness per component, unit load at the output |

Two-dimensional cases assume plane strain and a thickness of 1.

## Generating the data again

| Data | Requirement | Command |
|---|---|---|
| Cases of the Python version | FEniCSx from conda-forge (`fenics-dolfinx=0.11 mpich petsc4py h5py scipy meshio`) and the Python version | See the beginning of `reference/export.py` |
| Solid parts | [uv](https://docs.astral.sh/uv/) | `uv run reference/body_fitted.py`, about two minutes. It writes identical files each time. |
