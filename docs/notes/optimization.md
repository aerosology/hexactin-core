# Working notes: optimization

These notes supplement [Optimization](../architecture/optimization.md). They describe the interface between optimizer and solver, how the limit on
the displacement is met reliably, and functions of the core for external optimizers.

## Optimizer and discretization

The optimizer accesses grids and free meshes only through the trait `Discretization` in `core/topo-core/src/discretization.rs`. Projection, update
and the chain rule therefore exist only once. The filter equation, in contrast, is solved by each discretization itself (`grid/filter.rs`,
`mesh/filter.rs`). The trait makes the following assumptions:

- **Numbering.** All arrays use the numbering of the problem, with the three components of a node side by side. Each discretization converts them
  to its internal order.
- **Several loads.** The load vectors of one call of `solve` are stored one after another, so their solutions can share work.
- **Energy.** `add_energy` evaluates products of two displacement fields with a weight. This covers the derivative of the compliance, the adjoint
  derivative of a displacement and the mixed products for loads of uncertain direction.
- **Start vectors** belong to the caller, one for each quantity, also for the filter equation and its transpose.
- **Volume** is linear in the physical density. `volume_shares` is therefore both the weights of the volume and its derivative.

## Minimum volume under a displacement limit

**Displacement of the solid part.** Cells of intermediate density at the boundary make the design softer than the solid part, by 10 to 50 %, and
more with larger cells. From $`\beta = 8`$ on, the displacement of the design is therefore multiplied by the ratio of both displacements
(`State::finished`).

**Damping of this ratio.** A thin strut whose density is close to the threshold can belong to the solid part in one iteration and be missing in
the next, so the ratio can change abruptly. An increase is adopted immediately. A decrease is adopted by only a fifth of the difference per
iteration, on a logarithmic scale. Without this damping the volume oscillated in some runs, and the final design had up to 40 % more material than
necessary. If the solid part does not carry the load at all, the ratio is increased, which adds material.

**Loss of the load path.** If the displacement exceeds 1.5 times the limit, the design is considered to have come apart. The remaining material
then carries no load and would be removed as well. Until the displacement is again below 1.5 times the limit, the displacement itself is
minimized.

**Validation.**

| Case | Displacement relative to the limit | Material |
|---|--:|--:|
| Plate, limit twice the displacement of the full plate, 16 cells across, 200 iterations | 1.015 | 37.9 % |
| The same with 32 cells across | 0.999 | 37.9 % |
| Stiffest plate with the same volume | 1.022 | 37.9 % |
| Angle bracket with solid zones, 400 iterations | 0.999 | 54 % |

**Limitations.**

- If the limit allows struts thinner than cell size and filter can represent, the part does not reach the limit or does not carry the load.
- On coarse grids thin struts can appear and disappear until the end. The displacement of single iterations then exceeds the limit several times.
- Without solid zones at the loads, runs are less steady.
- The displacement jumps by a few percent when $`\beta`$ doubles. A run should not end immediately afterwards.

## Loads of uncertain direction

Several uncertain forces vary independently of each other, so all combinations of their twelve quadrature directions are evaluated, at most
$`12^4`$. The analysis of the solid part at the end of a run uses the nominal directions.

## External optimizers

A page can use its own optimizer and let the core analyze each design, see the [interface](../../interface/README.md). The underlying functions of
`Optimization` are:

| Function | Purpose |
|---|---|
| `evaluate` | Compliance of each load, volume and their derivatives for a given design. Filter, projection, zones and symmetry are those of a normal optimization. |
| `place_density` | Replaces the design by a solid part given by a density and a threshold |
| `solid` | Stress, displacement and reactions of the solid part derived from the design. The state of a run is not changed: a run that goes on afterwards is bit for bit the same. |
| `load` | Nodal forces of the conditions |
| `displace` | Exact displacement of the solid part under any nodal forces |
| `displace_roughly` | Approximate displacement and the forces that are not yet balanced |

An iteration through `evaluate` takes 1 to 7 % longer than one of the internal optimizer (21,378 and 164,368 cells, 4 threads, Chromium). The
internal optimizer accepts a single load only. `evaluate` refuses mechanisms and a displacement limit, and it accepts forces of uncertain
direction only with a single load.

**Forces on the solid part.**

- The active contacts of bolts are those under a selected load of the problem. The displacement is therefore linear in the force.
- `place_density` returns the volume of material around each node, which allows a force to be distributed over the material. Only solid nodes
  receive a share: at a node in the void, a force would mainly deform the void.
- `Volumes::in_cells` contains the solid share at each integration point. With it the integrals of the stiffness matrix can be reproduced outside
  the core.

**Approximate displacements.** `displace_roughly` stops when about the specified share of the displacement is missing. The result is the exact
displacement under the requested forces minus the returned residual forces, up to rounding. The residual forces can be larger than the requested
ones, because opposing forces on neighboring nodes hardly displace the part. An approximate solution does not show whether the part is
sufficiently supported; only `displace` does.

**Half of a symmetric part** (`PartInGrid::half`, `Symmetry::moving`). Any force on a symmetric part is the sum of a symmetric and an
antisymmetric one. Each can be analyzed on one half with the corresponding [condition on the
plane](../architecture/symmetry.md#symmetric-and-antisymmetric-loads). Bolts are excluded, because their contact depends on the load on the whole
part.
