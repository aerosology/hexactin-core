# Optimization

[Overview](../ARCHITECTURE.md)

This page describes one iteration of the optimization loop, the update schemes, and the available objectives. The symbols are those of the
[overview](../ARCHITECTURE.md#notation).

![Density distribution of a cantilever after 1, 5, 15, 40, 100 and 200 iterations, from uniform gray to distinct struts](../images/iterations.png)

*Physical density of a cantilever, fixed at the left and loaded at the right, with a volume fraction of 0.5. Black denotes solid material, white
void.*

```mermaid
flowchart LR
    A["Design<br>variables"] -->|filter| B["Filtered<br>densities"]
    B -->|projection| C["Physical<br>densities"]
    C -->|analysis| D["Displacements,<br>objective"]
    D -->|chain rule| E["Sensitivities"]
    E -->|update| A
```

**Initial design.** For a given volume fraction, the run starts from a uniform density $`\rho_e = v_{\max}`$, with prescribed zones set to 1 or 0.
For [minimum volume](#minimum-volume-under-a-displacement-limit) the uniform density follows from an analysis of the full design domain, such that
its displacement is close to the limit.

## Material interpolation

The physical density $`\bar\rho`$ is defined at the nodes and interpolated within each cell. At every integration point the stiffness follows the
modified SIMP law (solid isotropic material with penalization) [[1]](#references):

```math
E(\bar\rho) = \bigl[\varepsilon + (1 - \varepsilon)\, \bar\rho^{\,p}\bigr]\, E_0 .
```

With $`p = 3`$, material of density 0.5 costs half the volume but provides only an eighth of the stiffness. Intermediate densities are therefore
uneconomical, and the design tends towards 0 and 1. The small stiffness $`\varepsilon`$ of the void, usually $`10^{-6}`$, keeps $`\mathbf K`$
positive definite.

## Filter

Without regularization the solution depends on the mesh: finer cells yield ever finer struts, and checkerboard patterns can occur. The design
variables are therefore smoothed by a Helmholtz-type partial differential equation [[2]](#references) with natural boundary conditions:

```math
-R^2\, \nabla^2 \tilde\rho + \tilde\rho = \rho \quad \text{in } \Omega, \qquad
\nabla \tilde\rho \cdot \mathbf n = 0 \quad \text{on } \partial\Omega .
```

$`R`$ is the parameter `filterRadius`, a length independent of the mesh. A conventional filter with linearly decreasing weights has a comparable
effect with the radius $`2\sqrt3\, R \approx 3.5\, R`$. Discretized with the shape functions of the analysis, the equation reads

```math
(R^2\, \mathbf K_{\mathrm f} + \mathbf M)\, \tilde{\boldsymbol\rho} = \mathbf T \boldsymbol\rho ,
```

where $`\mathbf K_{\mathrm f}`$ and $`\mathbf M`$ are the matrices of the Laplacian and the mass, and $`\mathbf T`$ distributes the cell values to
the nodes. The system is solved to a relative residual of $`10^{-9}`$.

## Projection

A smoothed Heaviside function with threshold 0.5 restores a sharp transition between solid and void [[3]](#references):

```math
\bar\rho = \frac{\tanh(\beta/2) + \tanh\bigl(\beta(\tilde\rho - \tfrac12)\bigr)}{2 \tanh(\beta/2)} .
```

The steepness $`\beta`$ starts at 1 and doubles every `betaInterval` iterations as long as it is below `betaMax`; from 1 with `betaMax` = 128 it
thus takes the values 2, 4, …, 128. This continuation is necessary because a steep projection from the outset would freeze the design in a poor
local optimum.

## Sensitivity analysis

The compliance problem is self-adjoint, so its derivative requires no further solution of the equilibrium equations:

```math
\frac{\partial c}{\partial \bar\rho_i} = -\,\mathbf u^{\mathsf T}\, \frac{\partial \mathbf K}{\partial \bar\rho_i}\, \mathbf u .
```

The chain rule through projection and filter yields the derivative with respect to the design variables:

```math
\frac{\partial c}{\partial \boldsymbol\rho} = \mathbf T^{\mathsf T} (R^2\, \mathbf K_{\mathrm f} + \mathbf M)^{-1}
\left( \frac{\partial \bar{\boldsymbol\rho}}{\partial \tilde{\boldsymbol\rho}} \odot \frac{\partial c}{\partial \bar{\boldsymbol\rho}} \right) ,
```

where $`\odot`$ denotes the componentwise product. The volume is treated likewise. An iteration with this objective thus comprises one analysis
and three solutions of the filter equation. Body forces add a term, see [below](#body-forces).

## Update of the design

**Optimality criteria** [[1]](#references) serve the standard problem, with its single constraint on the volume:

```math
\rho_e^{\text{new}} = \mathrm{clip}\!\left( \rho_e \sqrt{\frac{-\,\partial c / \partial \rho_e}{\lambda\; \partial V / \partial \rho_e}} \right) .
```

With several [load cases](load-cases.md), $`c`$ is the weighted mean of their compliances. For the worst of them the next method is used.
`clip` limits the change per iteration to `moveLimit` and the value to its bounds. The Lagrange multiplier $`\lambda`$ is found by bisection such
that the volume constraint is satisfied.

**The method of moving asymptotes** (MMA) [[4]](#references) serves the problems with two constraints described below, the worst of
several load cases, a [natural frequency](frequency-goal.md) and the minimum compliance with body forces. Each iteration replaces
objective and constraints by separable convex approximations, whose asymptotes adapt to the history of each variable. The subproblem is solved
through its Lagrange multipliers, one for each constraint. With body forces and for the worst load case the approximation of the compliance also has the derivatives of the previous design
[[6]](#references), see [the formulas](load-cases.md#approximation). This is left out where it yields no minimum and after an increase of $`\beta`$.

The bounds are $`[0, 1]`$ in general, $`[0.99, 1]`$ in prescribed solid zones and $`[0, 0.01]`$ in prescribed voids. The physical density of nodes
that lie entirely within such a zone is set to exactly 1 or 0.

The iteration ends when no design variable changes by more than `tolerance`, or at `maxIterations`. With a limit it
only ends early from $`\beta = 8`$ on, and only if the solid part has just been analyzed and carries its loads; if `betaMax` is smaller, from `betaMax` on
and without such an analysis. Where a limit makes the move
limit smaller, as described below, `tolerance` is reduced in the same ratio.

## Objectives

| Objective | Formulation | Update | Analyses per iteration |
|---|---|---|---|
| Minimum compliance | $`\min c`$ subject to $`V \le v_{\max} V_0`$ | Optimality criteria; MMA with body forces | 1 |
| Minimum volume | $`\min V`$ subject to $`\max \lVert \mathbf u \rVert \le u_{\max}`$ | MMA | 2, from $`\beta = 8`$ on 3 |
| Minimum volume, stress | $`\min V`$ subject to $`\max \sigma \le \sigma_{\max}`$ | Volume adapted to the stress, MMA for the stiffest part of this volume | 2, from $`\beta = 8`$ on 3 in every third iteration |
| Minimum volume, several limits | $`\min V`$ subject to limits on displacement, stress and [natural frequency](frequency-goal.md#least-frequency) | As for the stress | 1, one more for each limit on displacement or stress, and the search for the vibrations |
| Highest natural frequency | $`\max \omega_1`$ subject to $`V \le v_{\max} V_0`$ | MMA | [The search for the vibrations](frequency-goal.md#course-of-an-iteration) |
| Compliant mechanism | $`\max \mathbf l^{\mathsf T} \mathbf u`$ subject to $`V \le v_{\max} V_0`$, $`c \le c_{\max}`$ | MMA | 2 |
| Uncertain load direction | $`\min \sqrt{\mu_c^2 + (\kappa \sigma_c)^2}`$ subject to $`V \le v_{\max} V_0`$ | Optimality criteria; MMA with body forces | 1, with 3 load vectors per uncertain force and one for all fixed forces |

### Minimum volume under a displacement limit

The limit $`u_{\max}`$ (`maxDisplacement`) applies to the largest displacement in the entire part. The maximum is not differentiable where it
passes from one node to another. The direction of its derivative is therefore taken from a power mean,

```math
\left( \int_\Omega \bar\rho^{\,3}\, \lVert \mathbf u \rVert^{16}\, \mathrm d\Omega \right)^{1/16} ,
```

and its magnitude from the largest value itself. The derivative requires an adjoint solution. Since cells of intermediate density make the design
softer than the solid part derived from it, from $`\beta = 8`$ on each iteration also analyzes that solid part, and the constraint refers to its
displacement. If even the full design domain violates the limit, the problem is refused as infeasible. With [body forces](#body-forces) this
check is not possible, because less material may move less; such a run can end with the limit violated.

### Minimum volume under a stress limit

The limit $`\sigma_{\max}`$ (`maxStress`) applies to the von Mises stress $`\sigma`$ of the solid part. Three difficulties distinguish it from a
limit on the displacement.

**Vanishing members.** A member that fades keeps the strain of its surroundings, so the stress of its material does not vanish with it, and the
limit would prevent its removal. In the design, the stress of solid material under the same strain therefore counts with the factor
$`\sqrt{\bar\rho}`$ [[7]](#references).

**Local maxima.** The position of the maximum changes from one iteration to the next. As for the displacement, the direction of the derivative
follows from a power mean,

```math
\sigma_m = \left( \frac{1}{V_0} \int_\Omega \left( \sqrt{\bar\rho}\; \sigma \right)^{12} \mathrm d\Omega \right)^{1/12} ,
```

and its magnitude from the largest stress of the solid part. From $`\beta = 8`$ on every third iteration analyzes the solid part, and so does
every increase of $`\beta`$ and the iteration `maxIterations`. In between, its stress is assumed to change as the mean does. If a run is stopped
there, the stress of its last iteration is this estimate.

**Singularities.** At the edge of a support or load the stress of linear elasticity has no finite value: it grows with every refinement of the mesh.
No design could satisfy the limit there. Closer than one filter radius to the faces of supports, springs, bolts and forces the stress therefore is
not limited; in the mean it counts with the factor 0.6, such that material remains there. A support that holds a face along its normal only is a
plane on which the part slides and causes no such stress; it is not excepted.

**Update.** The volume itself is not suitable as the objective: members that carry little but hold others in place would vanish, and the part would
come apart. The update therefore searches the stiffest part of a given volume, with the stress as a second constraint, and the volume follows the
stress of the solid part. The volume for the next design is

```math
V^{\text{new}} = V \cdot \mathrm{clip}\!\left( 0.99\, \sqrt{\sigma / (0.99^2\, \sigma_{\max})} \right) .
```

The factor 0.99 keeps the volume falling slightly until the stress is at its limit, so that the run continues to look for a lighter part. `clip`
limits the change to 5 %, and a decrease also to 1 % of the full part: with much material left, members that are needed later would otherwise vanish with the
others. No iteration asks for more than about 10 % less stress, because the position of the maximum jumps. The steeper the projection, the
more a step of the design changes the densities; the move limit is therefore at most $`0.4 / \beta`$.

If the solid part does not carry its loads, it has no stress. The volume then grows by 10 % per iteration until it does.

If even the full design domain exceeds the limit, the run ends with nearly all of the material and without an error, because less material can also
mean less stress, for instance at a sharp inner corner. The stress of an iteration is that of the cells. The smoothed surface of the part can carry
more, see [accuracy of the limit](../notes/optimization.md#minimum-volume-under-a-stress-limit).

### Several limits

Displacement, stress and [natural frequency](frequency-goal.md#least-frequency) can be limited together, also for several [load
cases](load-cases.md). A limit on the displacement with several load cases and a limit on the frequency follow the same scheme. It is that of the
stress with these additions:

**Limits.** Each limit has its own value, derivative and ratio of the solid part to the design, for displacement and stress under each load case. All are constraints
of the update. The volume follows the value that is the closest to its limit or the farthest above, relative to the limit. For the
frequency the value is $`1/\omega^2`$, because it decreases with more stiffness as displacement and stress do. The solid part is analyzed in every third
iteration for all of them.

**Objective.** The update looks for the stiffest part of the volume. With loads and a limited frequency this is the part with the smallest product of the compliances of
all load cases and $`\bar\mu`$ of the frequency; a percent counts the same for each of them, so neither units nor the size of a load matter.
If the part carries nothing but its own weight, the compliance counts only in proportion to how close the weight comes to a limit: what is stiffest against its
own weight is a lump beside the supports, which carries no mass well.

With a limit on the displacement alone and a single load the scheme of the [previous section](#minimum-volume-under-a-displacement-limit) remains.

An arm of 80 × 20 × 20 mm, held at one end, with a device of 2 kg beside the other end and two load cases of 200 N at its center of gravity, downwards and
sideways; cells of 2.5 mm, 130 iterations:

| Limits | Volume fraction | Frequency | Largest stress | Largest displacement |
|---|--:|--:|--:|--:|
| 175 Hz | 0.223 | 176.8 Hz | | |
| 65 N/mm² | 0.184 | | 65.4 N/mm² | |
| 0.075 mm | 0.227 | | | 0.0743 mm |
| 175 Hz and 65 N/mm² | 0.223 | 177.1 Hz | 48.0 N/mm² | |
| 65 N/mm² and 0.075 mm | 0.218 | | 64.6 N/mm² | 0.0741 mm |
| All three | 0.236 | 180.8 Hz | 46.7 N/mm² | 0.0722 mm |

### Best design of a run with a limit

Where struts are about as thin as the cells, single ones appear and disappear until the end, and the limited values vary with them. The
last iteration can then exceed the limit by a third or more, or contain far more material than an earlier one. With `keepsBest` the result of a run is
therefore the lightest design whose solid part satisfies all limits. Only designs with the largest $`\beta`$ for which there is one are compared,
from $`\beta = 8`$ on: the smaller $`\beta`$, the less the volume of the design says about that of the solid part. If no design satisfies
them, the last one remains the result. The iteration itself does not change, and a run that continues starts from its last design, not from the
best one. [Measurements](../notes/optimization.md#best-design-of-a-run)

### Compliant mechanisms

The vector $`\mathbf l`$ defines the output as the mean displacement of a face in a given direction. With the adjoint solution
$`\mathbf K \boldsymbol\lambda = \mathbf l`$, the derivative of the output displacement is
$`-\boldsymbol\lambda^{\mathsf T} (\partial \mathbf K / \partial \bar\rho_i)\, \mathbf u`$. The limit $`c_{\max}`$ (`maxCompliance`) on the
compliance prevents designs that merely yield. Springs at input and output represent the stiffness of the actuator and the resistance of the
workpiece.

### Loads of uncertain direction

The magnitude of the force is given, while its direction is random: either uniformly distributed in space, or normally distributed about the
nominal direction within a plane, where the stated angle corresponds to two standard deviations. The objective combines the mean $`\mu_c`$ and the
standard deviation $`\sigma_c`$ of the compliance [[5]](#references), with the weight $`\kappa`$ (`conservatism`, 0 to 1).

Every direction is a linear combination of forces along the axes, so the displacement fields for these determine the compliance for all
directions. The compliance is a quadratic form in the direction. Twelve quadrature directions per force integrate $`\mu_c`$ and $`\sigma_c`$
exactly, without a sampling error. Up to four independent forces may be uncertain. On symmetric parts the analysis is [reduced to one
side](symmetry.md#loads-of-uncertain-direction). This objective cannot be combined with mechanisms, bolts or a
limit on displacement or stress.

## Body forces

A uniform acceleration $`\mathbf a`$, such as gravity, loads the part with the force $`\mathbf b = \varrho\, \mathbf a`$ per volume of solid
material of mass density $`\varrho`$. In contrast to forces on faces, this load depends on the design: where the optimization removes material, it
removes weight as well. The nodal forces are

```math
\mathbf f_i(\bar{\boldsymbol\rho}) = \mathbf f_i^{\,\text{faces}} + w(\bar\rho_i)\, V_i\, \mathbf b , \qquad
V_i = \int_\Omega N_i\; \mathrm d\Omega , \qquad
w(\bar\rho) = \bar\rho^{\,\max(p/2,\, 1)} ,
```

with the shape function $`N_i`$ of node $`i`$. The integral extends over the part only, also in cut cells.

![Three designs of a bridge deck that is fixed at both ends: with a load on the deck only, with load and weight, and with the weight only](../images/self-weight.png)

*Deck of prescribed solid material, fixed at both ends, with a volume fraction of 0.3. (a) Load on the deck, no weight. (b) The same load and the
weight of the part. (c) Weight only.*

**Influence of the size.** Whether the weight matters depends on its ratio to the other loads, and therefore on the size of the part. If all lengths
are multiplied by $`s`$ and all forces on faces by $`s^2`$, these forces cause the same stresses as before. Without body forces the optimal design
is then the same at any size, provided that the filter radius and the cells are scaled as well. The weight, however, grows with the volume, that is,
with $`s^3`$. Relative to the other forces it becomes $`s`$ times as large.

![Three designs of an arm that is fixed at the left end and pulled horizontally at the right end: without gravity a straight bar, with gravity and a length of 0.6 m the same bar, with gravity and a length of 60 m an arm that is braced against the wall](../images/gravity-and-size.png)

*Steel arm, fixed on the left and pulled horizontally at the upper part of the right end, with a volume fraction of 0.3. (a) Without gravity the
designs for both lengths are the same. (b) With gravity, 0.6 m long. (c) With gravity, 60 m long. From (b) to (c) all lengths are multiplied by 100
and the pull by 100².*

| | 0.6 m long | 60 m long |
|---|---|---|
| Design domain | 600 × 300 × 2.5 mm | 60 × 30 × 0.25 m |
| Pull | 3.5 kN | 35 MN |
| Weight of the design | 10.4 N, 0.3 % of the pull | 10.4 MN, 30 % of the pull |
| Optimal design with gravity | Straight bar | Arm braced against the wall |

Without gravity a straight bar in the line of the pull is optimal, because it is only stretched. Its weight also bends it, at any size. The figure
shows the undeformed designs. For the straight bar, beam theory gives:

| Straight bar | 0.6 m long | 60 m long |
|---|---|---|
| Stretch due to the pull | 0.04 mm | 4.4 mm |
| Deflection of the free end due to the weight | 0.009 mm | 88 mm |
| Stress due to the pull | 16 N/mm² | 16 N/mm² |
| Largest bending stress due to the weight | 0.9 N/mm² | 92 N/mm² |

In the small arm the bending is so small that a brace would cost more stiffness against the pull than it gains against the weight, and gravity
does not change the design. In the large arm the optimization uses part of the material for a brace that supports the arm from below. Under the
pull and its own weight, the compliance of the braced arm is about half that of a straight bar with the same amount of material.

**Sensitivities.** Since the load depends on the design, the derivative of the compliance has a second term:

```math
\frac{\partial c}{\partial \bar\rho_i} = 2\, \mathbf u^{\mathsf T}\, \frac{\partial \mathbf f}{\partial \bar\rho_i}
-\,\mathbf u^{\mathsf T}\, \frac{\partial \mathbf K}{\partial \bar\rho_i}\, \mathbf u .
```

For a displacement with the adjoint solution $`\boldsymbol\lambda`$ the additional term is
$`\boldsymbol\lambda^{\mathsf T}\, \partial \mathbf f / \partial \bar\rho_i`$. No further analysis is needed.

**Interpolation of the weight.** Topology optimization with self-weight has three known difficulties [[6]](#references): the compliance is not
monotonic in the densities, the optimum may use less than the admissible volume, and regions of low density behave unphysically. The last one
arises because with $`w = \bar\rho`$ the stiffness $`\bar\rho^{\,p}`$ vanishes faster than the weight. Consider a member that carries only itself.
Its compliance is proportional to $`w^2 / \bar\rho^{\,p}`$, which for $`p = 3`$ grows as $`1 / \bar\rho`$ while the member fades; the optimization
therefore cannot remove it. With the exponent $`p/2`$ this compliance does not depend on the density, and the member disappears. At 0 and 1 the
interpolation is exact. Reference [[6]](#references) modifies the stiffness at low densities instead.

**Update.** The first term of the sensitivity is positive where weight outweighs the gain in stiffness. The optimality criteria require negative
sensitivities throughout, so the method of moving asymptotes is used. The volume constraint is an inequality: if the part is stiffest with less
material than admissible, the material is not used.

**Weight as the only load.** Without other loads and without a prescribed solid zone, the optimal part is an empty one. The optimization of such a
problem is refused; the analysis of a given part is not.

**Several loads.** With several [load cases](load-cases.md) the body force acts in each of them. With [loads for an optimizer of the
page](../../interface/README.md#using-an-optimizer-of-the-page), each one can have a body force of its own, such as an acceleration along another
axis. The volumes $`w(\bar\rho_i)\, V_i`$ are the same for all of them and are computed once per design.

The body force applies to all [objectives](#objectives). Under a limit on displacement or stress and for mechanisms, both include what
the weight causes; for loads of uncertain direction the weight belongs to the fixed forces.

## Unilateral contact

The head and nut of a bolt transmit compressive forces only. They are modeled as unilateral springs on small patches of the contact surface: a
patch is active as long as its mean displacement presses it against the bolt. The active set is determined before the first iteration by repeated
analyses. Afterwards each iteration updates it from the current solution for the next one, without additional analyses.

## Interruption and continuation

A run held in memory continues bit for bit as if it had not been interrupted. A saved state contains the design variables, the ratio of the
solid part to the design, $`\beta`$, the iteration counter, the active contacts, the asymptotes, with `keepsBest` the best design so far and,
with body forces, for the worst load case or for the highest natural frequency, the last derivatives of the objective, but not the start vectors of the solvers. A run
continued from it agrees with the uninterrupted one within the tolerance of the solver.

---

Interface to the solver, limits in detail, external optimizers: [working notes](../notes/optimization.md)

## References

1. M. P. Bendsøe, O. Sigmund: *Topology Optimization: Theory, Methods, and Applications*. Springer, 2004.
   [doi:10.1007/978-3-662-05086-6](https://doi.org/10.1007/978-3-662-05086-6)
2. B. S. Lazarov, O. Sigmund: Filters in topology optimization based on Helmholtz-type differential equations. *International Journal for
   Numerical Methods in Engineering* 86 (2011), 765–781. [doi:10.1002/nme.3072](https://doi.org/10.1002/nme.3072)
3. F. Wang, B. S. Lazarov, O. Sigmund: On projection methods, convergence and robust formulations in topology optimization. *Structural and
   Multidisciplinary Optimization* 43 (2011), 767–784. [doi:10.1007/s00158-010-0602-y](https://doi.org/10.1007/s00158-010-0602-y)
4. K. Svanberg: The method of moving asymptotes – a new method for structural optimization. *International Journal for Numerical Methods in
   Engineering* 24 (1987), 359–373. [doi:10.1002/nme.1620240207](https://doi.org/10.1002/nme.1620240207)
5. A. J. Torii: Robust compliance-based topology optimization: A discussion on physical consistency. *Computer Methods in Applied Mechanics and
   Engineering* 352 (2019). [doi:10.1016/j.cma.2019.04.022](https://doi.org/10.1016/j.cma.2019.04.022)
6. M. Bruyneel, P. Duysinx: Note on topology optimization of continuum structures including self-weight. *Structural and Multidisciplinary
   Optimization* 29 (2005), 245–256. [doi:10.1007/s00158-004-0484-y](https://doi.org/10.1007/s00158-004-0484-y)
7. M. Bruggi: On an alternative approach to stress constraints relaxation in topology optimization. *Structural and Multidisciplinary
   Optimization* 36 (2008), 125–141. [doi:10.1007/s00158-007-0203-6](https://doi.org/10.1007/s00158-007-0203-6)
