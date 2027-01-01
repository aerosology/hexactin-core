# Natural frequencies and buckling

[Overview](../ARCHITECTURE.md)

For a finished part the job `find-frequencies` determines the six lowest natural frequencies, and `find-buckling` the three smallest buckling
factors, together with the corresponding shapes. Both are eigenvalue problems with the same structure and are solved by the same method, in
TypeScript (`module/src/vibration/`, `module/src/buckling/`). The solver is only asked for displacements under given forces. Both are available in
the browser only, not yet on the command line.

## Finished part

Both analyses refer to the solid part derived from the density, on a grid of cubes. They do not include smoothing. Forces of uncertain direction act
in the direction entered. With several `loads`, buckling refers to the one named by `load`, and bolts are in contact as under this load, also for the
natural frequencies. A part that was optimized on a mesh has to be transferred to a grid, for example with the density that `optimize-part` returns at
the nodes of its grid.

## Natural frequencies

Free vibrations of small amplitude satisfy

```math
\mathbf K \boldsymbol\varphi = \omega^2\, \mathbf M \boldsymbol\varphi , \qquad f = \frac{\omega}{2 \pi} ,
```

with the stiffness matrix $`\mathbf K`$, the mode shape $`\boldsymbol\varphi`$, the angular frequency $`\omega`$ and the frequency $`f`$. The mass
matrix $`\mathbf M`$ is diagonal (*lumped*): each node carries the mass of the material around it. [Masses that the part carries](frequency-goal.md#carried-masses) are added. The
influence of the loads and of its own weight on the stiffness is not taken into account.

Without carried masses the frequencies are proportional to $`1 / \sqrt{\rho_{\mathrm m}}`$ with the mass per volume $`\rho_{\mathrm m}`$, so another
material density requires no new computation.

**Effective modal mass.** For each mode `moving` states which share of the total mass $`m`$ takes part in a motion along the axes. With the unit
displacement $`\mathbf e`$ of all nodes along an axis,

```math
\mu = \frac{(\boldsymbol\varphi^{\mathsf T} \mathbf M\, \mathbf e)^2}{m\; \boldsymbol\varphi^{\mathsf T} \mathbf M \boldsymbol\varphi} .
```

A mode with a large share along x is excited strongly if the supports are shaken along x.

## Buckling

Linear buckling analysis asks for the factor $`\lambda`$ by which the load has to be multiplied until the part becomes unstable
[[1]](#references):

```math
(\mathbf K - \mathbf D)\, \boldsymbol\varphi = \lambda\, \mathbf G \boldsymbol\varphi .
```

The matrix $`\mathbf G`$ describes the effect of the stress under the load on a displaced part: compression pushes a displaced strut further
outwards. Its sign is chosen such that compression yields positive values. The matrix $`\mathbf D`$ corrects the bending stiffness of the cells.
Linear hexahedra are too stiff in bending, which would overestimate the factor, by 50 % for a strut one cell thick. $`\mathbf D`$ is the energy
released by incompatible displacement modes within the cells [[2]](#references).

A body force belongs to the load, and $`\lambda`$ multiplies it as well.

**Thin struts.** Struts only a few cells thick still appear too strong. `thickness` is the thickness $`t`$ of the part, in cells, at the point
where it buckles. The factor may be too high by up to $`1/t^2`$. A strut whose surface coincides with the boundaries of the cells
needs no correction; `thickness` is then `null`. Because this differs from shape to shape, the lowest factor after the correction
$`\lambda / (1 + 1/t^2)`$ can belong to another shape than the lowest one before it.

`strain` is the equivalent strain of a shape. A strut fails where it bends most and not where it is displaced most. A shape has no magnitude, so only
the ratios of these values have a meaning.

**Limitations.** Linear buckling assumes an ideally shaped part of elastic material. Initial deformations, yielding and changes of stiffness
before buckling are not included, and they usually reduce the real load. In plane problems only buckling within the plane is considered.

## Solution method

Both problems have the form $`\mathbf A \boldsymbol\varphi = \mu\, (\mathbf K - \mathbf D) \boldsymbol\varphi`$, where the largest values $`\mu`$
are sought:

| | $`\mathbf A`$ | $`\mathbf D`$ | $`\mu`$ |
|---|---|---|---|
| Natural frequencies | $`\mathbf M`$ | $`\mathbf 0`$ | $`1 / \omega^2`$ |
| Buckling | $`\mathbf G`$ | Correction for bending | $`1 / \lambda`$ |

They are solved by a block version of the Davidson method [[3]](#references) [[4]](#references) with three vectors at a time:

```mermaid
flowchart LR
    A["Trial vectors"] --> B["Small eigenvalue problem<br>in their span"]
    B --> C["Residuals<br>of the best approximations"]
    C -->|small enough| E["Result"]
    C -->|otherwise| D["Solver: displacements<br>under the residual forces"]
    D --> A
```

**Approximate solutions.** Almost all computing time is spent on the systems with $`\mathbf K`$. The solver therefore stops once about a tenth of
the displacement is missing, and it also returns the forces that are not yet balanced. The displacement is thus the exact solution for slightly
different, known forces. The eigenvalues remain accurate, because the residual alone decides on termination.

**Rounding.** On very slender struts the residual stops decreasing at up to a few percent, because displacements and forces are passed on rounded to
seven digits. The trial vectors are therefore kept with 16 digits, which doubles the memory of the search, and a shape is accepted once its value stays the same to
five digits and its residual no longer halves in a round, if at most 5 % is missing. The result does not mark such a value. Without this the search failed for very slender
plane parts.

**Symmetry.** If the part is symmetric with respect to a plane, every shape is either symmetric or antisymmetric. The problem is then solved
separately for both kinds on half of the grid, by two instances of the solver at the same time. With two planes there are four combinations on a
quarter of the grid. The planes must apply to the part, its density, the supports and the loads, and there must be no bolts. For natural
frequencies the loads may also be antisymmetric, for buckling they must be symmetric. The lowest value may belong to either kind, so none can be
omitted. The two searches tell each other which values are still wanted, so their timing decides when a search ends. Two runs on the same computer can
therefore differ in about the 13th digit; this does not occur without symmetry.

**Repeated search for buckling.** Struts of nearly equal strength lead to closely spaced factors. After the first search the method therefore
starts again from different vectors. Nevertheless a slightly weaker strut among many similar ones can be missed: with 100 struts within 1 % of
each other, a strut weaker by 5 % was not found in 3 of 48 trials.

## Validation

| Case | Reference | Deviation |
|---|---|---|
| Rod with 8 cells across: bending, torsion, extension | Beam theory (Timoshenko), wave speed | Up to 2 % |
| Square plate, lowest frequencies | Tables for plates [[5]](#references) | Up to 3.5 % |
| Plate with one layer of cells | Same plate with four layers | 20 % too high |
| Strut along the grid, 1 to 8 cells thick | Euler buckling load | Up to 1.5 % |
| Strut at an angle to the grid, 4 and 2 cells thick | Euler buckling load | 2 % and 8 % too high |
| Round strut derived from a density, thickness 1.4 / 1.8 / 3.5 / 4.8 cells | Euler buckling load | 36 / 18 / 6 / 3 % too high |
| Analysis in halves | Analysis of the whole part | Frequencies up to 0.1 %, with very soft springs 0.3 %; buckling factors below 0.5 % |

Natural frequencies should be computed with at least four layers of cells through the part.

---

Rules for changes, numerical details and computing times: [working notes](../notes/eigenvalues.md)

## References

1. R. D. Cook, D. S. Malkus, M. E. Plesha, R. J. Witt: *Concepts and Applications of Finite Element Analysis*. 4th edition, Wiley, 2002, chapter
   18.
2. R. L. Taylor, P. J. Beresford, E. L. Wilson: A non-conforming element for stress analysis. *International Journal for Numerical Methods in
   Engineering* 10 (1976), 1211–1219. [doi:10.1002/nme.1620100602](https://doi.org/10.1002/nme.1620100602)
3. E. R. Davidson: The iterative calculation of a few of the lowest eigenvalues and corresponding eigenvectors of large real-symmetric matrices.
   *Journal of Computational Physics* 17 (1975), 87–94. [doi:10.1016/0021-9991(75)90065-0](https://doi.org/10.1016/0021-9991%2875%2990065-0)
4. Y. Saad: *Numerical Methods for Large Eigenvalue Problems*. 2nd edition, SIAM, 2011, algorithm 8.1.
   [doi:10.1137/1.9781611970739](https://doi.org/10.1137/1.9781611970739)
5. A. W. Leissa: *Vibration of Plates*. NASA SP-160, 1969, table 4.45.
   [ntrs.nasa.gov/citations/19700009156](https://ntrs.nasa.gov/citations/19700009156)
