# Linear solvers

[Overview](../ARCHITECTURE.md)

Each iteration of the optimization solves the equilibrium equations $`\mathbf K \mathbf u = \mathbf f`$ at least once. With trilinear shape
functions the system has three unknowns per node, so about three million for a grid of one million cells. Its condition is unfavorable: it
deteriorates with finer meshes, and the stiffness varies by a factor of up to $`10^6`$ between solid and void. The solution of these systems
dominates the computing time.

| Discretization | Solver | Preconditioner |
|---|---|---|
| Grid of cubes | Conjugate gradients, matrix-free | Geometric multigrid |
| Body-fitted or imported mesh | Conjugate gradients, sparse matrix | Algebraic multigrid (smoothed aggregation) |
| Single layer of cells (plane problem) | Conjugate gradients | Sparse Cholesky factorization |

## Conjugate gradients

All cases use the preconditioned conjugate gradient method [[1]](#references) in double precision. The multigrid variants start from the solution of
the previous design. The iteration ends when the Euclidean norm of the preconditioned residual has fallen to $`10^{-8}`$ of its value for
$`\mathbf u = \mathbf 0`$, or to the value of [`solverTolerance`](../notes/optimization.md#accuracy-of-the-solutions). After 1000 iterations
without convergence the job fails with an error. This occurs above all when the supports leave a rigid body motion free.

In extremely slender parts, even rounding in double precision is no longer small compared to the resistance to bending, and the residual does not
show it. On grids, where this is possible, the work of the loads is therefore compared with that of the forces in the part. If they differ by more
than 0.1 %, the job fails with the same error. One case remains unnoticed: in a part about 1000 times as long as thick that is almost only pulled,
bending contributes less than 0.1 % to the work, and the displacement across the part can be wrong.

The preconditioners work in single precision, except for the coarse levels of the algebraic multigrid method. This halves their memory traffic.
They only affect the number of iterations: the residual is computed in double precision, so the accuracy of the solution remains that of the
stopping criterion. A flexible formula for the search direction [[2]](#references) accounts for preconditioners that vary slightly from step to
step.

## Geometric multigrid on grids

**Operator.** On a grid of equal cells no matrix is assembled for the finest level. The product $`\mathbf K \mathbf v`$ is evaluated cell by cell
at $`2 \times 2 \times 2`$ Gauss points, with the current density at each of them.

**Principle.** Simple relaxation removes only error components that oscillate from node to node. Smooth components, such as the bending of the
whole part, hardly change, but on a coarser grid they oscillate as well. One cycle therefore passes through a hierarchy of grids, each with twice
the cell size of the previous one:

```mermaid
flowchart LR
    A["Finest grid<br>smoothing"] -->|restriction| B["Coarser grids<br>smoothing"] -->|restriction| C["Coarsest grid<br>direct solution"]
    C -->|prolongation| D["Coarser grids<br>smoothing"] -->|prolongation| E["Finest grid<br>smoothing"]
```

**Components.**

- *Coarse operators:* Galerkin products $`\mathbf P^{\mathsf T} \mathbf K \mathbf P`$ with trilinear interpolation $`\mathbf P`$, stored with 27
  neighbors per node in single precision. A translation of the whole part causes no forces, but the rounded entries of a row no longer add up to
  zero. In slender parts this error would exceed the resistance to bending. The sum of each row is therefore stored separately, rounded only after it
  has been formed, and the other entries are multiplied by the displacements relative to the node of the row.
- *Smoother:* Chebyshev polynomials of degree 2 in the matrix preconditioned by the inverted $`3 \times 3`$ blocks of its diagonal
  [[3]](#references).
- *Coarsest level:* direct solution, with the matrix in double precision for the same reason.
- *Cycle:* each level between the finest and the coarsest is solved by two steps of conjugate gradients, with the cycle below as preconditioner
  (K-cycle [[4]](#references)). Coarse cells are too stiff to represent thin struts surrounded by void, or the soft surroundings of small solid
  zones at the start of a run with little material. The two steps scale each correction appropriately and reduce the number of iterations
  considerably in both cases. On the graphics card only the two levels below the finest are solved in this way.

The same principle accelerates the solution of the [filter equation](optimization.md#filter) where the filter radius spans several cells.

## Algebraic multigrid on free meshes

A free mesh has no natural hierarchy of coarser meshes. Smoothed aggregation [[5]](#references) constructs one without coarser meshes: neighboring
nodes are combined into aggregates, which form the nodes of the next level. The interpolation reproduces the six rigid body modes exactly. This is
essential for elasticity, because these modes and their neighbors are the smooth error components. Only the finest level is stored in single
precision, since rounding on the coarse levels would obscure the bending of slender parts.

## Direct solution of plane problems

A plane problem is discretized by a single layer of cells. Where both planes of nodes deform alike, one of them represents both, with two or three
unknowns per node. For such a planar graph a multifrontal Cholesky factorization [[6]](#references), ordered by nested dissection
[[7]](#references), requires little fill-in. The factorization is computed in single precision and serves as a preconditioner, which reduces the
conjugate gradients to typically two or three iterations at unchanged accuracy.

On a free mesh the two planes may differ in load and support: the displacement is then split into a part that is equal on both planes and one that
is opposite, and each is solved for separately.

The multigrid method takes over if, on a grid, the planes differ in load, support or density, if the factorization fails in single precision, if
30 iterations do not suffice, or if the factors would exceed 1 GB.

## Graphics card

On request, the preconditioned iteration on grids of cubes runs on the graphics card through WebGPU. This option is experimental and off by
default.

- **Accuracy.** The card computes in single precision within an iterative refinement: the processor evaluates the residual in double precision and
  passes it to the card again until the usual tolerance is met. Typically three passes are necessary.
- **Reproducibility.** Rounding depends on the device, so results agree within the tolerance but not bit for bit.
- **Failure.** If the card fails or does not converge, the processor continues the computation.
- **Speed.** Filter, sensitivities, coarse matrices and update remain on the processor, which limits the overall gain.

---

Measurements and graphics card in detail: [working notes](../notes/solver.md)

## References

1. M. R. Hestenes, E. Stiefel: Methods of conjugate gradients for solving linear systems. *Journal of Research of the National Bureau of
   Standards* 49 (1952), 409–436. [doi:10.6028/jres.049.044](https://doi.org/10.6028/jres.049.044)
2. Y. Notay: Flexible conjugate gradients. *SIAM Journal on Scientific Computing* 22 (2000), 1444–1460.
   [doi:10.1137/S1064827599362314](https://doi.org/10.1137/S1064827599362314)
3. M. Adams, M. Brezina, J. Hu, R. Tuminaro: Parallel multigrid smoothing: polynomial versus Gauss–Seidel. *Journal of Computational Physics* 188
   (2003), 593–610. [doi:10.1016/S0021-9991(03)00194-3](https://doi.org/10.1016/S0021-9991%2803%2900194-3)
4. Y. Notay, P. S. Vassilevski: Recursive Krylov-based multigrid cycles. *Numerical Linear Algebra with Applications* 15 (2008), 473–487.
   [doi:10.1002/nla.542](https://doi.org/10.1002/nla.542)
5. P. Vaněk, J. Mandel, M. Brezina: Algebraic multigrid by smoothed aggregation for second and fourth order elliptic problems. *Computing* 56
   (1996), 179–196. [doi:10.1007/BF02238511](https://doi.org/10.1007/BF02238511)
6. I. S. Duff, J. K. Reid: The multifrontal solution of indefinite sparse symmetric linear equations. *ACM Transactions on Mathematical Software*
   9 (1983), 302–325. [doi:10.1145/356044.356047](https://doi.org/10.1145/356044.356047)
7. A. George: Nested dissection of a regular finite element mesh. *SIAM Journal on Numerical Analysis* 10 (1973), 345–363.
   [doi:10.1137/0710032](https://doi.org/10.1137/0710032)
