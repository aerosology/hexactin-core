# Natural frequency as the goal

[Overview](../ARCHITECTURE.md)

With the field `vibration` of `optimize-part` the module looks for the part that, with a given amount of material, has the highest lowest natural
frequency. Devices that the part carries swing along. The loads have no influence on the shape; stress and displacement are only evaluated for them
at the end. With `leastFrequency` it looks for the lightest part whose lowest natural frequency is at least as high as asked for; this is
described under [Least frequency](#least-frequency). The method belongs to the optimizer in TypeScript that also treats a limited stress in several
[load cases](load-cases.md#course-of-an-optimization), and is, like it, available in the browser only.

## Problem statement

```math
\begin{aligned}
\max_{\boldsymbol\rho}\ \min_i\quad & \omega_i^2 \\
\text{subject to}\quad & \mathbf K(\bar{\boldsymbol\rho})\, \boldsymbol\varphi_i = \omega_i^2\, \mathbf M(\bar{\boldsymbol\rho})\, \boldsymbol\varphi_i , \\
& V(\bar{\boldsymbol\rho}) / V_0 \le v_{\max}, \qquad 0 \le \rho_e \le 1 ,
\end{aligned}
```

with the symbols of [Load cases](load-cases.md#problem-statement) and the mass matrix $`\mathbf M`$ of
[Natural frequencies](eigenvalues.md#natural-frequencies). The optimizer works with $`\mu_i = 1/\omega_i^2`$, the largest of which becomes as small as
possible.

**Several frequencies.** In the course of an optimization the lowest frequencies approach each other, and a repeated one has no derivative. The
objective is therefore the power mean of the four largest values,

```math
\bar\mu = \Big( \sum_{i=1}^{4} \mu_i^{\,8} \Big)^{1/8} \ge \mu_1 ,
```

which does not depend on which shapes represent a repeated frequency and can therefore be differentiated. If all four frequencies were equal,
$`\bar\mu`$ would be 19 % above $`\mu_1`$, and the frequency belonging to it 8 % below the lowest one.

**Derivative.** With shapes scaled to $`\boldsymbol\varphi_i^{\mathsf T} \mathbf K \boldsymbol\varphi_i = 1`$ [[1]](#references),

```math
\frac{\partial \mu_i}{\partial \rho_e} = \boldsymbol\varphi_i^{\mathsf T} \Big( \frac{\partial \mathbf M}{\partial \rho_e}
 - \mu_i\, \frac{\partial \mathbf K}{\partial \rho_e} \Big) \boldsymbol\varphi_i .
```

The solver provides the second term and passes the first one, which is given per node, through its filter and projection.

**Nearly empty regions.** The stiffness of a cell decreases with the third power of its density. If its mass decreased only linearly, nearly empty
regions would swing by themselves at very low frequencies. Below a density of 0.1 the mass therefore decreases faster than the stiffness, with the
sixth power and continuous derivative at 0.1 [[2]](#references).

## Carried masses

A device is a point mass $`m`$ at its center of gravity, which may lie beside the part. It follows the nodes of its faces as a rigid body: its
displacement and rotation are those that fit the displacements of these nodes best in the weighted least-squares sense, each node weighted by its
share of the faces. The faces are not stiffened. Finite element programs offer the same as RBE3 [[3]](#references). The moment of inertia of the
device about its own center of gravity is not included.

Masses count in this goal and in the [analysis of a finished part](eigenvalues.md#natural-frequencies). Their weight is not a load.

## Course of an iteration

```mermaid
sequenceDiagram
    participant O as Optimizer (worker)
    participant F as Frequencies (worker)
    participant W as Update (worker)
    participant K as Solver
    O->>K: evaluate: design
    K-->>O: densities, volume and its derivative
    loop until the shapes are accurate
        O->>F: displacements
        F-->>O: forces
        O->>K: displace: forces
    end
    O->>K: differentiate: shapes
    K-->>O: derivative
    O->>W: value, derivative, volume
    W-->>O: next design
```

The shapes are found with the [method for finished parts](eigenvalues.md#solution-method), but for the partly dense design. The search starts from the
shapes of the previous design together with displacements without any symmetry, because a shape of another symmetry would never be found from the
former alone. These are added in every third iteration only. A shape needs to be the less accurate, the less its $`\mu_i`$ counts in the power mean:
one with $`\mu_i = 0.7\,\mu_1`$ may be off about four times as far as the lowest. Together this saves a fifth of the computing time; over ten runs
each, with masses that differ by 1 %, the mean frequency stayed the same (753.5 and 753.0 Hz). It usually takes four rounds. The next design is
determined by the [same approximation](load-cases.md#approximation), because additional material can lower a frequency. At the end the run determines
the lowest frequency of the solid part.

**Symmetry.** A symmetric part also has antisymmetric shapes, so the whole part is always analyzed. The derivatives of equivalent cells are
averaged instead, which keeps the design symmetric. `find-symmetry` knows nothing of the masses, so a page has to check that a symmetry also maps them onto each other.

## Least frequency

```math
\min_{\boldsymbol\rho}\ V(\bar{\boldsymbol\rho}) / V_0 \quad \text{subject to}\quad r\, \bar\mu\, (2\pi f_{\min})^2 \le 1 , \qquad 0 \le \rho_e \le 1 .
```

The run starts from the full part. The update uses the [same approximation](load-cases.md#approximation) with this
constraint in addition; one that cannot be met in one step is
approached at a price, so that a run may also start below the frequency asked for. If even the full part is too slow, it remains, and the `frequency` of the result says so.

**Finished part.** The limit applies to the solid part that is saved, whose frequency can differ clearly from that of its partly dense design; in the
examples below it was up to 40 % higher. From $`\beta = 8`$ on, every third iteration therefore determines the frequency of the finished part as well.
$`r`$ follows the ratio of its $`\mu_1`$ to the $`\bar\mu`$ of the design and begins with 1. A thin strut that is missing in one finished part and present in
the next changes this ratio abruptly, and a limit that followed at once made the material swing between 33 and 57 %. $`r`$ therefore changes by at most
10 % each time, and not any further while the design has not reached the present limit. Where the finished part no longer joins every mass to a support,
it has no frequency; $`r`$ then grows by 10 % as well, and by 30 % as long as no finished part has held all of them. $`r`$ is saved with the design, so that a run that is resumed continues unchanged.

**Step size.** The steeper the projection, the more a step of the design changes the densities. The move limit is therefore at most $`0.4/\beta`$, which
changes a density by about 0.2. Without this, up to 60 % of the material vanished within a few iterations.

**End.** If the finished part is more than 1 % too slow at the last iteration, the run goes on until it is not, for at most 30 iterations. Runs of fewer than
30 iterations are not extended.

## Validation

| Case | Reference | Result |
|---|---|---|
| Beam of 8 × 1 m clamped at both ends, half of the material [[2]](#references): even density | 146.1 rad/s | 144.9 rad/s |
| The same, optimized, filter radius 0.1 m | 456.4 rad/s, without a filter | 421 rad/s for the design with its partly dense edges; 439 to 503 rad/s for the finished part, depending on the shape the run ends at |
| Cantilever with a device of 5 kg at its end, cells of 2.5 and 1.25 mm | Beam theory | Deviation up to 2 % |
| Derivative for a cantilever with a device | Differences | Deviation up to 0.3 % |
| Arm with a device beside its end: meters instead of millimeters | Same run in millimeters | Equal to 6 digits |
| The same with cells of 1.67 mm instead of 2.5 mm | 230.5 Hz | 231.8 Hz |
| Least frequency of 150 Hz for this arm, 130 iterations | 150 Hz | 150 to 155 Hz with 18 to 19 % of the material |
| The same in meters, and with cells of 1.67 mm | Material of the first run | Deviation 5 % and 6 %: with struts of about one cell rounding can decide whether one is there |
| Least frequency of 250 Hz in meters | Material in millimeters | Deviation below 2 % |
| Least frequency of 100 Hz with a light device of 0.1 kg | 100 Hz | 107 Hz with 8 % after 200 iterations; 302 Hz with 13 % after 109 |
| Least frequency of 250 Hz, compared with the highest frequency for the same material | 251 Hz | 249 Hz |

## Limitations

- Only cubes, without mesh continuation; no compliant mechanisms and no forces of uncertain direction.
- In a plane problem only vibrations in the plane count; a thin plate usually bends out of it at a lower frequency.
- Bolts need a force: where they touch is determined under it, not by the vibration.
- With a least frequency and struts of about one cell, as with light devices, the result of a short run can be clearly heavier than necessary; more
  iterations or finer cells help.
- The influence of the loads and of the weight on the stiffness is not included, nor is damping.
- With a large amount of material and without a device the optimum may be a part that hardly reaches beyond its supports. A page should therefore ask
  for a mass or for material that is kept solid.

## References

1. R. T. Haftka, Z. Gürdal: *Elements of Structural Optimization*. 3rd edition, Kluwer, 1992, section 7.3.
2. J. Du, N. Olhoff: Topological design of freely vibrating continuum structures for maximum values of simple and multiple eigenfrequencies and
   frequency gaps. *Structural and Multidisciplinary Optimization* 34 (2007), 91–110.
   [doi:10.1007/s00158-007-0101-y](https://doi.org/10.1007/s00158-007-0101-y)
3. MSC Software: *MSC Nastran Quick Reference Guide*, entry RBE3.
