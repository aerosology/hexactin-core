# Architecture and methods of Hexactine Core

Hexactine Core performs density-based topology optimization of linearly elastic parts. Given a design domain, supports, loads and an admissible
amount of material, it computes the material distribution that minimizes the compliance of the part, that is, maximizes its stiffness. Further
objectives are minimum volume under limits on displacement, stress and the lowest natural frequency, the highest such frequency, maximum output
displacement of a compliant mechanism, and several load cases at once. Of a finished part it determines stress and displacement, natural frequencies and buckling.

The formulation follows FEniTop [[1]](#references); [Relation to FEniTop](architecture/fenitop.md) states what both have in common and where they
differ. Discretization, linear solvers and mesh generation are implementations of its own in Rust, which run natively and, compiled to
WebAssembly, in the browser.

![Four views of a bracket: the block it is made from, its supports and loads, the block divided into cubes, and the optimized design](images/from-part-to-result.png)

*Example bracket, 80 × 50 × 60 mm. (a) Design domain. (b) Boundary conditions: the walls of both screw holes are fixed over the lowest 10 mm
(green), a force of 1 kN acts on the wall of the pin hole (orange), and the space above the screw heads is prescribed as void (gray). (c)
Hexahedral grid, drawn with cells of 2.5 mm. (d) Optimized design with 6 % of the material, computed with cells of 1.25 mm.*

## Problem statement

The design domain $`\Omega`$ is divided into $`n`$ finite elements ("cells"). Each has a design variable $`\rho_e \in [0, 1]`$, its relative
material density: 0 denotes void, 1 solid material. The standard problem is

```math
\begin{aligned}
\min_{\boldsymbol\rho}\quad & c(\boldsymbol\rho) = \mathbf f^{\mathsf T} \mathbf u \\
\text{subject to}\quad & \mathbf K(\bar{\boldsymbol\rho})\, \mathbf u = \mathbf f, \\
& V(\bar{\boldsymbol\rho}) / V_0 \le v_{\max}, \\
& 0 \le \rho_e \le 1, \qquad e = 1, \dots, n,
\end{aligned}
```

with the compliance $`c`$, the nodal displacements $`\mathbf u`$ and forces $`\mathbf f`$, the stiffness matrix $`\mathbf K`$, the volume $`V`$ of
the material, the volume $`V_0`$ of the design domain and the admissible volume fraction $`v_{\max}`$. The physical densities
$`\bar{\boldsymbol\rho}`$ result from the design variables by filtering and projection. [Optimization](architecture/optimization.md) derives each
step. With [body forces](architecture/optimization.md#body-forces), such as the weight of the part itself, $`\mathbf f`$ depends on
$`\bar{\boldsymbol\rho}`$ as well.

## Process

```mermaid
flowchart TD
    A["Import of the geometry,<br>detection of faces"] --> B["Boundary conditions<br>on faces"]
    B --> C["Discretization:<br>grid or body-fitted mesh"]
    C --> D["Filter and projection"]
    D --> E["Finite element analysis"]
    E --> F["Sensitivity analysis"]
    F --> G["Update of the design"]
    G -->|not converged| D
    G -->|converged| H["Analysis of the solid part,<br>stress, export"]
```

| Page | Contents |
|---|---|
| [Geometry and boundary conditions](architecture/parts.md) | File formats, face detection, surface repair, supports, loads, bolts, zones |
| [Discretization](architecture/cells.md) | Grids with cut cells, body-fitted meshes, incompatible modes, mesh continuation |
| [Optimization](architecture/optimization.md) | Material interpolation, filter, projection, sensitivities, update schemes, objectives |
| [Load cases](architecture/load-cases.md) | Several loads that do not act at the same time: mean, worst case, limited stress |
| [Natural frequency as the goal](architecture/frequency-goal.md) | Highest or least lowest natural frequency, carried masses |
| [Linear solvers](architecture/solver.md) | Preconditioned conjugate gradients, geometric and algebraic multigrid, direct solver, graphics card |
| [Symmetry](architecture/symmetry.md) | Detection of symmetries, reduced models |
| [Evaluation and export](architecture/results.md) | Solid part, stress recovery, recalculation, file formats |
| [Curved faces for STEP](architecture/smooth.md) | The surface of a result as few smooth patches that are cut exactly with the part |
| [Rebuilding a result as struts](architecture/struts.md) | Round struts read from a result, their diameters, cross braces, smooth joints |
| [Adjusting the surface](architecture/adjust.md) | Moving the surface of a result until the strictest limit just holds |
| [Natural frequencies and buckling](architecture/eigenvalues.md) | Both for a finished part, their common solution method |
| [Execution in the browser](architecture/how-it-runs.md) | Workers, shared memory, cancellation, reproducibility |
| [Relation to FEniTop](architecture/fenitop.md) | Common formulation, differences, agreement of the results |

## Software structure

```mermaid
flowchart TD
    page["Web page"] <-->|messages| module["module<br>TypeScript, runs in workers"]
    cli["topo-cli<br>command line"] --> geom
    module --> wasm["topo-wasm<br>WebAssembly bindings"]
    wasm --> geom["topo-geom<br>files, faces, meshes"]
    geom --> core["topo-core<br>solvers, optimization"]
```

| Component | Responsibility |
|---|---|
| `core/topo-core` | Finite element operators, linear solvers, filter, optimizer. No input or output, no dependence on a browser. |
| `core/topo-geom` | Readers, surface topology, faces, boundary conditions, mesh generation, surface extraction. Depends on `topo-core`, never the reverse. |
| `core/topo-wasm` | Exports of both crates to JavaScript. |
| `core/topo-cli` | [Command-line program](command-line.md). |
| `module` | Workers and job control in the browser; STEP files by OpenCascade, solid modeling by Manifold; natural frequencies and buckling of a finished part. |
| `interface` | [Message protocol](../interface/README.md) between a page and the core, under the MIT license. |

## Design principles

1. **Reproducibility.** For the same input, native and WebAssembly builds agree bit for bit, for any number of threads. There are two
   exceptions: the optional [graphics card](architecture/solver.md#graphics-card), whose rounding depends on the device, and the last digits of
   [natural frequencies and buckling factors computed by halves](architecture/eigenvalues.md#solution-method).
2. **Invariance.** Results depend neither on the system of units nor, within the discretization error, on the mesh. No unit is assumed: length,
   force and stiffness only have to be consistent.
3. **Explicit approximations.** Approximations that shorten the computation but shift the result, such as [mesh
   continuation](architecture/cells.md#mesh-continuation), are options that are off by default.
4. **Separation by messages.** A page and the core exchange messages only and share no memory, so either can be replaced.
5. **Local computation.** In the browser all computations run on the user's device; the core sends no data to a server.

## Scope

The material is homogeneous, isotropic and linearly elastic, and displacements are small. The only nonlinearity is the unilateral contact of
bolts. Plasticity, large deformations and friction are not modeled. A load may consist of any number of forces acting together, including the
weight of the part or its inertia under a uniform acceleration, and an optimization takes one load or several
[load cases](architecture/load-cases.md). Centrifugal forces, whose acceleration varies from place to place, are not modeled.

## Notation

| Symbol | Meaning |
|---|---|
| $`\rho`$, $`\tilde\rho`$, $`\bar\rho`$ | Design variable, filtered density, physical (projected) density |
| $`\mathbf K`$, $`\mathbf u`$, $`\mathbf f`$ | Stiffness matrix, nodal displacements, nodal forces |
| $`c`$, $`V`$ | Compliance, volume |
| $`\mathbf b`$ | Body force: force per volume of solid material |
| $`E_0`$, $`\nu`$ | Young's modulus and Poisson's ratio of the solid material |
| $`p`$, $`\varepsilon`$ | Penalization exponent, relative stiffness of the void |
| $`R`$ | Length parameter of the filter |
| $`\beta`$ | Steepness of the projection |
| $`h`$ | Edge length of a cell |

## Further documentation

[structure.md](structure.md) lists every source file and where a change starts. For changes to the code, the [working notes](notes/) supplement
these pages with details, rules and measurements.

## References

1. Y. Jia, C. Wang, X. S. Zhang: FEniTop: a simple FEniCSx implementation for 2D and 3D topology optimization supporting parallel computing.
   *Structural and Multidisciplinary Optimization* 67 (2024). [doi:10.1007/s00158-024-03818-7](https://doi.org/10.1007/s00158-024-03818-7)
2. M. P. Bendsøe, O. Sigmund: *Topology Optimization: Theory, Methods, and Applications*. Springer, 2004.
   [doi:10.1007/978-3-662-05086-6](https://doi.org/10.1007/978-3-662-05086-6). General introduction to the subject.
