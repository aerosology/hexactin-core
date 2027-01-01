# Load cases

[Overview](../ARCHITECTURE.md)

A part often has to carry several loads that do not act at the same time. With `cases` in the [job file](../command-line.md#load-cases) or in
`optimize-part` the forces act in groups, one after the other. There are three objectives:

| Objective | Optimizer | Available |
|---|---|---|
| A weighted mean of the compliances is minimized | The one described in [Optimization](optimization.md) | On the command line and in the browser |
| With `worst` the highest of the compliances is minimized | The same | On the command line and in the browser |
| With `maxStress` the part becomes as light as a limit of the stress in every load case allows | One in TypeScript (`module/src/load-cases/`) that asks the solver to analyze each design | In the browser |

## Problem statement

Each load case $`k`$ has a weight $`w_k > 0`$ and a load vector $`\mathbf f_k`$. The problem reads [[1]](#references) [[2]](#references)

```math
\begin{aligned}
\min_{\boldsymbol\rho}\quad & c(\boldsymbol\rho) = \sum_k \alpha_k\, \mathbf f_k^{\mathsf T} \mathbf u_k , \qquad \alpha_k = \frac{w_k}{\sum_j w_j} \\
\text{subject to}\quad & \mathbf K(\bar{\boldsymbol\rho})\, \mathbf u_k = \mathbf f_k \quad \text{for all } k, \\
& V(\bar{\boldsymbol\rho}) / V_0 \le v_{\max}, \qquad 0 \le \rho_e \le 1 ,
\end{aligned}
```

with the design variables $`\boldsymbol\rho`$, the physical densities $`\bar{\boldsymbol\rho}`$, the stiffness matrix $`\mathbf K`$, the
displacements $`\mathbf u_k`$ and the admissible volume fraction $`v_{\max}`$. Only the ratios of the weights matter.

The compliance is proportional to the square of the force. A load case with twice the force therefore contributes four times as much at equal
weight.

**Worst load case.** The mean can hide a load case in which the part is much less stiff than in the others. With `worst`
the objective is instead

```math
\min_{\boldsymbol\rho}\ \max_k\ \beta_k\, \mathbf f_k^{\mathsf T} \mathbf u_k , \qquad \beta_k = \frac{w_k}{\max_j w_j} ,
```

with the same constraints. With equal weights this is the compliance of the worst load case. At the optimum the load cases that determine the
design usually have the same weighted compliance; the others are below it and have no influence.

**Light and safe.** With `maxStress` the least volume is looked for with which the finished part stays below the stress
$`\sigma_{\max}`$ in every load case, for example the yield strength divided by a safety factor:

```math
\min_{\boldsymbol\rho}\ V(\bar{\boldsymbol\rho}) \qquad \text{subject to}\quad \max_{\mathbf x}\ \sigma_k(\mathbf x) \le \sigma_{\max} \quad \text{for all } k .
```

$`\sigma_k`$ is the von Mises stress under load case $`k`$. Cells closer than one filter radius to a support or a load are left out, because the stress at such edges keeps
rising with finer cells. The weights of the load cases are not used.

**Body force.** Under gravity or another uniform acceleration, the weight of the material acts in every load case together with its forces, and
$`\mathbf f_k`$ depends on the densities. The solver includes this in the compliances and their derivatives. For an element density $`\rho_e`$,

```math
\frac{\partial c}{\partial \rho_e} = \sum_k \alpha_k \left( 2\, \mathbf u_k^{\mathsf T} \frac{\partial \mathbf f_k}{\partial \rho_e}
 - \mathbf u_k^{\mathsf T} \frac{\partial \mathbf K}{\partial \rho_e} \mathbf u_k \right) .
```

Without weight only the second term remains, and material never increases the compliance. With weight the derivative can be positive, and the
optimum can use less material than $`v_{\max}`$ allows [[3]](#references).

## Course of an optimization

For the mean and the worst load case an iteration is that of a part with a single load, with one solution of the equilibrium equations for each
load case. For the mean the derivatives are added before the filter, so the filter is solved once for all of them; for the worst load case it is
solved once for each. For a light and safe part the optimizer in TypeScript runs beside the solver:

```mermaid
sequenceDiagram
    participant O as Optimizer (worker)
    participant W as Update (worker)
    participant K as Solver
    O->>K: analyze-part: geometry, conditions, load cases
    loop each iteration
        O->>K: evaluate: design
        K-->>O: compliance of each case, volume, derivatives
        O->>W: derivatives
        W-->>O: next design
    end
    O->>K: deform
    K-->>O: stress and displacement of each case
```

Filter, projection and analysis are those of every optimization. This optimizer determines the next design, increases the projection parameter
$`\beta`$ and decides when the run ends.

**Symmetry.** A mirror plane of the part halves the number of cells if it keeps or reverses each load case by itself; the load cases need not behave alike.
A pull downwards, for example, is kept by a vertical plane, and a pull across that plane is reversed by it. Compliance and stress of a case do not change when its loads are
reversed, so the optimal part is symmetric in both cases. The solver computes each case with its own mirroring (on the command line always, in the browser with `mirrorEach`). A saved design has
only the cells of the computed share and has to be continued with the same value. On a bracket with three load cases and one such plane, a light and
safe part took half the time, with the same volume and stress within 1 %.

## Update of the design

For the weighted mean the update is that of every [optimization](optimization.md#update-of-the-design), with the derivative of the mean. The worst
load case and a light and safe part have several objectives or constraints at once and need the method of moving asymptotes
[[4]](#references) [[5]](#references) in the form described here. The optimizer in Rust and the one in TypeScript both use it, with the constants in
the table below.

### Approximation

The method replaces each objective and each constraint, here written as $`c`$, near the current design $`\rho_e`$ by a separable convex function,

```math
\tilde c(\mathbf y) = \text{const} + \sum_e \left( \frac{p_e}{\rho_e + d_e - y_e} + \frac{q_e}{y_e - \rho_e + d_e} \right) , \qquad p_e, q_e \ge 0 .
```

$`d_e`$ is the distance of the two asymptotes from the density. It starts at 0.5, grows by the factor 1.2 while a density keeps its direction,
shrinks by the factor 0.7 when it turns back, and stays between a lower and an upper bound [[5]](#references).

The coefficients $`p_e`$ and $`q_e`$ are chosen such that $`\tilde c`$ has the derivatives of $`c`$ at the current and at the previous design
[[3]](#references). This gives the curvature that is needed to find a minimum in the interior of the interval; with the rule of
[[5]](#references) alone, the densities of bars under their own weight kept oscillating by 0.009 around the optimum. That rule applies only if the
two derivatives do not lead to positive coefficients, if the previous density does not lie between the asymptotes, if there is no previous design,
or if $`\beta`$ has just been increased, because the previous derivatives then belong to another problem:

```math
p_e = d_e^2 \left( 1.001\, c_e^+ + 0.001\, c_e^- + r_e \right) , \qquad q_e = d_e^2 \left( 0.001\, c_e^+ + 1.001\, c_e^- + r_e \right) ,
```

where $`c_e^{\pm}`$ are the positive and negative parts of $`\partial c / \partial \rho_e`$. The constant $`r_e`$
replaces the absolute constant of [[5]](#references), which would depend on units and mesh.

| | Mean with a body force, worst load case | Light and safe part, [natural frequency](frequency-goal.md) |
|---|---|---|
| Bounds of $`d_e`$ | 0.002 and 1, for the worst load case 0.002 and 10 | 0.01 and 10 |
| $`r_e`$ | $`10^{-6} / (2\, d_e)`$ times the mean absolute derivative of the objective | $`10^{-5}\, c\; \partial V / \partial \rho_e`$ |
| A density between its bounds that has not moved | Gets a step just large enough to show the curvature again, because the difference of its two derivatives is only rounding | Follows the rule above |
| Volume | Approximated as $`d_e^2 / (\rho_e + d_e - y_e)`$ times its derivative | Linear; in the dual below approximated as well |
| Prescribed zones | Densities stay within [0.99, 1] and [0, 0.01] | Densities stay 1 and 0 |

With the upper bound 10 the worst load case of a bracket with cells of 2 mm had after 50 iterations the compliance that took more than 80 with the
bound 1. With a body force the compliance after 100 iterations became between 2 % lower and 2 % higher. For a single objective that consists mostly
of weight, the bound 1 gives the better parts.

With a multiplier $`\lambda \ge 0`$ for the volume, $`P_e = p_e + \lambda\, d_e^2\, \partial V / \partial \rho_e`$, the new density for a single
objective is

```math
\rho_e^{\text{new}} = \mathrm{clip}\!\left( \rho_e + d_e\, \frac{\sqrt{q_e} - \sqrt{P_e}}{\sqrt{q_e} + \sqrt{P_e}} \right) .
```

`clip` limits the change to `moveLimit` and to $`0.9\, d_e`$, and the value to its bounds.
If the approximated volume stays below the admissible value with $`\lambda = 0`$, this is the next design. Otherwise $`\lambda`$
is found such that it reaches that value. The actual volume can
deviate slightly, because of the approximation and the projection; it is determined in the next iteration. In the first iterations the move limit can prevent the value from being reached. The last
two designs, the distances and the last derivatives belong to the saved state, so that a resumed run continues exactly.

### Update for the worst load case

The maximum has a kink wherever two load cases are equally bad, which is where the optimum usually lies. The update therefore keeps the load cases
apart. Each weighted compliance gets its own approximation $`\tilde c_k`$ of the form above, with common asymptotes $`d_e`$. The next design solves
[[5]](#references)

```math
\min_{\mathbf y,\, z}\ z \qquad \text{subject to}\quad \tilde c_k(\mathbf y) \le z \ \text{for all } k , \quad V(\mathbf y) / V_0 \le v_{\max} .
```

Its dual [[4]](#references) has one multiplier $`\mu_k \ge 0`$ for each load case, with $`\sum_k \mu_k = 1`$, and the multiplier $`\lambda`$ of the volume. For given
multipliers the densities follow from the formula above with $`p_e = \sum_k \mu_k\, p_{k,e}`$ and $`q_e = \sum_k \mu_k\, q_{k,e}`$. The dual is concave;
it is maximized by Newton's method with a logarithmic barrier [[6]](#references), which is reduced to $`10^{-8}`$ of the highest compliance. This
usually takes 20 to 35 passes over the cells. With the $`\mu_k`$ found, $`\lambda`$ is determined
as before. The derivatives of all load cases belong to the saved state, which
therefore has 4 plus the number of load cases values per cell. The `compliance` of an iteration is that of the worst load case without its weight, so with different weights it jumps when another load
case becomes the worst.

### Update for a light and safe part

The volume itself is not suitable as the objective: struts that carry little themselves but support others vanished when $`\beta`$ was increased,
and the part came apart. The update therefore looks for a stiff part within the limits of the stress, and lets the volume follow the stress.

**Objective.** The product of the compliances, $`\prod_k (\mathbf f_k^{\mathsf T} \mathbf u_k)`$, replaces their sum. Its relative derivative is the mean of
the relative derivatives of the load cases, so a load case with small forces counts as much as one with large forces.

**Limits.** The highest stress changes its place from one design to the next, which a derivative cannot express. Each load case is therefore
represented by the power mean of its stress with exponent 12, scaled to the highest stress of the finished part [[7]](#references). The finished
part consists of the cells with a density of at least 0.5; it is analyzed from $`\beta = 8`$ on in every third iteration, whenever $`\beta`$ is increased and at the end. In between, its highest stress is assumed to change
as the power mean does, which shortened a run on a bracket with three load cases by 25 %. Before $`\beta = 8`$, twice the power mean is used as an estimate. Each
limit is one more constraint $`\tilde s_k(\mathbf y) \le 1`$ with an approximation and a multiplier of its own in the dual described above. The multipliers are bounded, so
that a design far outside the limits still has a next one. No step asks for more than about 10 % less stress. If the finished part does not carry
a load case, the compliance of that load case takes the place of its stress.

**Volume.** With the highest stress $`\sigma`$ over all load cases, the volume allowed for the next design is

```math
v^{\text{new}} = v \cdot \mathrm{clip}\!\left( 0.99\, \sqrt{\sigma / (0.99^2\, \sigma_{\max})} \right) ,
```

where `clip` limits the change to 5 %. While a load case is not carried, the volume grows by 5 % and is at least that of the design before. The
factor 0.99 keeps the volume shrinking slightly while the stress is as high as allowed, so that the run continues to look for a lighter part.
Without it the run stopped improving at the first design with the allowed stress; a bracket with three load cases became 38 % heavier. The stress
of the finished part ends at $`\sigma_{\max}`$. The move limit is at most $`0.4 / \beta`$.

A run that starts from a saved design with a lower limit of the stress should begin with a lower $`\beta`$, at least 8, that doubles to about 64 until its end. With the last
$`\beta`$ of the run before, the steps are so short that the design hardly follows, and the additional volume collects where it carries nothing: on a bracket with two load
cases, cells of 2 mm and 18 % less stress, a run from the last $`\beta`$ ended with 13.1 % of the material, one from the lower $`\beta`$ with 8.1 %. A new run with the
lower stress also needs 8.1 %.

A run cannot end as converged while the stress is only estimated or a load case is not carried. If the finished part does not carry a load case at the
last iteration, up to 30 more follow.

The run ends when no density changes by more than the tolerance, or at the maximum number of iterations.

## Validation

"The bracket" on this page is an angle bracket of 80 × 50 × 60 mm with a boss and three holes, the example part of the core up to version 0.19.1.

| Check | Result |
|---|---|
| Mean: gain per volume in the free cells of a beam with two loads after 150 iterations | Equal in all cells with a density between the bounds, as the optimality conditions require |
| Mean: one load case compared with the same job without `cases` | Same design bit for bit |
| Mean: several equal load cases compared with one; weights with the same ratio | Same design |
| Mean: different units; half the cell size | Same design with scaled values; compliance within 5 % |
| Mean: bracket with three load cases, compared with the separate optimizer that versions up to 1.5.0 had for it | Compliance 0.1 to 0.2 % higher after 80 iterations |
| The same with gravity, 20 runs with weights from small to predominant | Compliance after 100 iterations between 1.9 % lower and 0.1 % higher, in 19 of them lower or the same |
| Worst of two load cases on a beam, with and without a body force: gain per volume in the free cells, with the shares of the load cases at which it varies least | Equal within 3 % in all cells with a density between the bounds, as the optimality conditions require; both weighted compliances equal to $`10^{-3}`$ |
| Worst load case on the bracket, 40 iterations | Highest compliance 14 % lower than with the mean; the two load cases that count agree to $`10^{-4}`$, a third with a tenth of the force has no influence |
| Worst load case: seven runs on the bracket, compared with the separate optimizer that versions up to 1.5.0 had for it | Highest compliance between 0.06 % lower and 0.08 % higher |
| Light and safe: bars with several load cases, compared with the analytical optimum | Volume within 2 %, allowed stress reached |
| Light and safe: bracket with one load case, compared with the same | Volume 1 % higher with cells of 5 mm, 7 % higher with cells of 4 mm |
| Light and safe: bracket with three load cases | Highest stress within 1 % of the allowed value |
| Bars under their own weight, compared with the analytical optimum | Agreement to $`10^{-5}`$, with and without an active volume limit |

Two load cases take 1.6 to 1.8 times as long as one. For a light and safe part the exchange of messages adds 1 to 3 ms per iteration. The time of
the update for the worst load case has not been measured on its own yet.

## Limitations

Load cases cannot be combined with compliant mechanisms, forces of uncertain direction or the goal of the lightest part with a limited
displacement, and with `maxStress` not with mesh continuation.

With `maxStress` the run finds a light part, not provably the lightest: runs with slightly different settings ended up to 25 % apart in volume at the same safety. Struts need a
thickness of several cells; if the allowed stress leads to thinner ones, the finished part comes apart during the run and a smaller cell size is necessary.

With `worst` the run makes the load cases equal for the densities of the run. In the finished part they differ, by about 10 % in a
bracket with cells of 3 mm and $`\beta = 128`$ and by more if the run ends at a small $`\beta`$, because the densities between 0 and 1 are gone there.

---

## References

1. E. Andreassen, A. Clausen, M. Schevenels, B. S. Lazarov, O. Sigmund: Efficient topology optimization in MATLAB using 88 lines of code.
   *Structural and Multidisciplinary Optimization* 43 (2011), 1–16. [doi:10.1007/s00158-010-0594-7](https://doi.org/10.1007/s00158-010-0594-7)
2. X. S. Zhang, E. de Sturler, G. H. Paulino: Stochastic sampling for deterministic structural topology optimization with many load cases:
   Density-based and ground structure approaches. *Computer Methods in Applied Mechanics and Engineering* 325 (2017), 463–487.
   [doi:10.1016/j.cma.2017.06.035](https://doi.org/10.1016/j.cma.2017.06.035)
3. M. Bruyneel, P. Duysinx: Note on topology optimization of continuum structures including self-weight. *Structural and Multidisciplinary
   Optimization* 29 (2005), 245–256. [doi:10.1007/s00158-004-0484-y](https://doi.org/10.1007/s00158-004-0484-y)
4. K. Svanberg: The method of moving asymptotes – a new method for structural optimization. *International Journal for Numerical Methods in
   Engineering* 24 (1987), 359–373. [doi:10.1002/nme.1620240207](https://doi.org/10.1002/nme.1620240207)
5. K. Svanberg: MMA and GCMMA – two methods for nonlinear optimization. KTH Stockholm, 2007.
6. S. Boyd, L. Vandenberghe: *Convex Optimization*. Cambridge University Press, 2004.
7. C. Le, J. Norato, T. Bruns, C. Ha, D. Tortorelli: Stress-based topology optimization for continua. *Structural and Multidisciplinary
   Optimization* 41 (2010), 605–620. [doi:10.1007/s00158-009-0440-y](https://doi.org/10.1007/s00158-009-0440-y)
