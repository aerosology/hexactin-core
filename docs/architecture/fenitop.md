# Relation to FEniTop

[Overview](../ARCHITECTURE.md)

FEniTop [[1]](#references) is an open-source Python program for topology optimization, based on the finite element library FEniCSx. Hexactine Core
adopts its formulation of the optimization problem and implements it anew in Rust. This page states what both have in common, where they differ,
and how closely the results agree. It refers to the published version of FEniTop, commit
[`e8db11c`](https://github.com/missionlab/fenitop/tree/e8db11c08da346a6d484f05bc0875eb9f5e6c0c9).

## Origin

The core did not evolve from FEniTop directly. A Python application, TopoloGUI, was built on a [fork of
FEniTop](https://github.com/Grumium/fenitop) that corrects and extends the original. The core follows this application and is tested against it.

```mermaid
flowchart LR
    A["FEniTop<br>formulation"] --> B["Fork used by TopoloGUI<br>corrections, extensions"]
    B -->|"formulation,<br>reference results"| C["Hexactine Core<br>new implementation in Rust"]
```

The core runs without Python, FEniCSx or PETSc. Three of its source files are modeled on functions of FEniTop: the optimality criteria
(`opt/criteria.rs`), the method of moving asymptotes (`opt/asymptotes.rs`) and the projection (`opt/projection.rs`). Both programs are licensed
under the GPL, see [NOTICE.md](../../NOTICE.md).

## Common formulation

| Element | Definition in both programs |
|---|---|
| Design variables | One density per cell |
| Physical density | Values at the nodes, interpolated by linear shape functions |
| Displacements | Linear shape functions |
| Material law | Modified SIMP, $`E = [\varepsilon + (1 - \varepsilon)\, \bar\rho^{\,p}]\, E_0`$, evaluated at each integration point |
| Integration | $`2 \times 2 \times 2`$ points in hexahedra, 4 points in tetrahedra (FEniTop: quadrature degree 2, as in its examples) |
| Filter | Helmholtz equation with the length parameter $`R`$ |
| Projection | Smoothed Heaviside function with threshold 0.5; $`\beta`$ doubles at fixed intervals |
| Update for compliance | Optimality criteria with a move limit |
| Update for mechanisms | Method of moving asymptotes with the same parameters for the asymptotes |
| Prescribed zones | Bounds $`[0.99, 1]`$ and $`[0, 0.01]`$ for the design variables, initial values 0.995 and 0.005 |
| Plane problems | Plane strain |
| Termination | Largest change of a design variable below a tolerance, or maximum number of iterations |

The equations are given in [Optimization](optimization.md).

## Differences in the method

These differences change the result compared with the published version of FEniTop. The fork contains the corrections of the first five rows as
well; there, springs per face are an option.

| Subject | FEniTop | Hexactine Core |
|---|---|---|
| Lagrange multiplier of the optimality criteria | Bisection between 0 and $`10^6`$ to an absolute accuracy of $`10^{-4}`$ | Bisection relative to the largest sensitivity per volume |
| Scaling in the method of moving asymptotes | Sensitivities enter with their physical values and are compared with fixed constants | Sensitivities are scaled to a mean magnitude of 1, constraints relative to their limits |
| Springs and output of a mechanism | Stiffness per node; output as the sum over the nodes | Stiffness per area or for the whole face; output as the mean over the face |
| Prescribed zones | Bounds on the design variables only | In addition, the physical density of nodes inside a zone is set to exactly 1 or 0 |
| Forces on overlapping regions | Only the first one acts on the common part | The forces add up |
| Curved boundaries | Mesh supplied by the user | Mesh supplied by the user, [cut cells](cells.md#grids-with-cut-cells) or a generated [body-fitted mesh](cells.md#body-fitted-meshes) |

**Dependence on units.** The Lagrange multiplier is proportional to the compliance. With a fixed search interval, the volume constraint is missed
if the numerical values of load and stiffness are very large or very small. In a cantilever with an admissible volume fraction of 0.5, the
original search yielded a volume fraction of 0.247 for $`E = 210\,000`$ and a tenth of the load, and of 1.0 for the $`10^5`$-fold load. The
relative search yields the same design in all systems of units.

**Dependence on the mesh.** A stiffness per node makes a spring stiffer when the mesh is refined, since more nodes lie on the same face. In
FEniTop's mechanism example the total stiffness of the input spring rises from 5.8 with 100 × 100 cells to 11.8 with 200 × 200 cells. A stiffness
per area does not depend on the mesh.

**Prescribed zones.** The filter mixes the densities on both sides of the border of a zone. With bounds on the design variables only, a solid zone
therefore loses material at its border, where the structure is attached to it. In a beam with a solid zone at the load, the physical density
inside the zone fell to 0.84.

## Differences in the implementation

These differences affect computing time and memory, but the result only within the tolerance of the solvers.

| Subject | FEniTop | Hexactine Core |
|---|---|---|
| Language | Python, with compiled code generated by FEniCSx | Rust, native or as WebAssembly |
| Equation systems | Assembled matrix; PETSc solver chosen by the user; in the examples a direct solver in 2D, conjugate gradients with algebraic multigrid in 3D | [Matrix-free with geometric multigrid](solver.md#geometric-multigrid-on-grids) on grids, [algebraic multigrid](solver.md#algebraic-multigrid-on-free-meshes) on free meshes, [direct solution](solver.md#direct-solution-of-plane-problems) of plane problems |
| Plane problems | Two-dimensional elements | One layer of three-dimensional cells, held in the third direction |
| Sensitivities | Derived automatically from the weak form | Derived by hand and implemented for each cell type |
| Subproblem of the moving asymptotes | Primal-dual interior-point method | Search for the Lagrange multipliers, one for each constraint |
| Parallel execution | Several processes (MPI), also across the nodes of a cluster | Threads on one computer, optionally the graphics card |
| Reproducibility | Not specified | [Bit-identical](how-it-runs.md#reproducibility) for any number of threads |

## Range of functions

| Function | FEniTop | Hexactine Core |
|---|---|---|
| Minimum compliance, compliant mechanisms | Yes | Yes |
| [Minimum volume under a displacement limit](optimization.md#minimum-volume-under-a-displacement-limit) | No | Yes |
| [Minimum volume under a stress limit](optimization.md#minimum-volume-under-a-stress-limit) | No | Yes |
| [Loads of uncertain direction](optimization.md#loads-of-uncertain-direction) | No, added in the fork | Yes |
| [Symmetry](symmetry.md) | No, added in the fork | Yes |
| [Import of STL and STEP files, detection of faces](parts.md) | No, regions are defined by functions of the coordinates | Yes |
| Supports for single components, elastic supports, [bolts](optimization.md#unilateral-contact) | No, all components are held | Yes |
| [Body-fitted meshing, incompatible modes](cells.md) | No | Yes |
| [Stress analysis of the solid part, export for CAD](results.md) | No, output of the densities | Yes |
| [Body forces](optimization.md#body-forces), such as self-weight and acceleration | Constant per volume and independent of the density | Yes, in proportion to the material of the finished part |
| Changes to the formulation, such as other elements or material laws | In a few lines, since the equations are written in weak form | Requires changes to the source code |
| Computation on a cluster | Yes | No |

**Weak form.** The strong form of the equilibrium equations requires the forces to balance at every point of the part. The weak form requires
instead that, for every admissible virtual displacement $`\mathbf v`$, the work of the internal stresses equals the work of the loads:

```math
\int_\Omega \boldsymbol\sigma(\mathbf u) : \boldsymbol\varepsilon(\mathbf v)\; \mathrm d\Omega = \int_\Omega \mathbf b \cdot \mathbf v\; \mathrm d\Omega + \int_{\Gamma} \mathbf t \cdot \mathbf v\; \mathrm d\Gamma ,
```

with the stress $`\boldsymbol\sigma`$, the strain $`\boldsymbol\varepsilon`$, the body force $`\mathbf b`$ and the surface traction $`\mathbf t`$.
Both forms are equivalent for smooth solutions. The weak form also holds where the material properties jump, and it can be summed cell by cell,
which is the basis of the finite element method. In FEniTop this equation appears almost literally in the source code, and FEniCSx generates the
element matrices from it. The core solves the same equation with element matrices programmed by hand.

**Self-weight.** The body force of FEniTop does not change with the density: void is loaded like solid material. It therefore does not represent
the weight of the optimized part. In the core the body force of a cell falls to zero with its density. The core takes the additional term in the sensitivities into
account and updates the design by the method of moving asymptotes, see [Body forces](optimization.md#body-forces).

FEniTop is therefore the better choice for research into new formulations and for models that require a cluster. The core is intended for parts
from CAD that are optimized on a single computer or in the browser.

## Agreement of the results

The reference results in [`fixtures/reference/`](../../fixtures/README.md#reference-cases) were computed with the fork, because the published
version differs in the points listed above. The table shows the largest deviations over all iterations; $`\beta`$ rises to 128, in the mechanism
to 8.

| Case | Cells | Iterations | Compliance, relative | Volume fraction |
|---|--:|--:|--:|--:|
| Cantilever, plane | 1,200 squares | 80 | $`2 \cdot 10^{-7}`$ | $`3 \cdot 10^{-8}`$ |
| Block | 1,024 cubes | 60 | $`9 \cdot 10^{-7}`$ | $`2 \cdot 10^{-8}`$ |
| Block | 6,144 tetrahedra | 60 | $`3 \cdot 10^{-6}`$ | $`3 \cdot 10^{-8}`$ |
| Block with uncertain load directions | 1,024 cubes | 60 | $`5 \cdot 10^{-7}`$ | $`1 \cdot 10^{-8}`$ |
| Compliant mechanism, plane | 1,600 squares | 60 | $`3 \cdot 10^{-3}`$ | $`2 \cdot 10^{-3}`$ |

In the mechanism the first 15 iterations agree within $`10^{-6}`$. Afterwards the two designs diverge, in single densities by up to 0.25: the
interior-point method of the fork leaves changes of about $`10^{-12}`$ in densities that have reached a bound, and the sign of these changes
shifts the asymptotes. In the core such densities do not change at all.

`hexactine run <case.json>` repeats a comparison, see [the command line](../command-line.md#tests-and-reference-cases).

## References

1. Y. Jia, C. Wang, X. S. Zhang: FEniTop: a simple FEniCSx implementation for 2D and 3D topology optimization supporting parallel computing.
   *Structural and Multidisciplinary Optimization* 67 (2024). [doi:10.1007/s00158-024-03818-7](https://doi.org/10.1007/s00158-024-03818-7)
