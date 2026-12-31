# Notes: The optimizer

> **Working notes for whoever changes the code:** dense, with measurements and exceptions. For the methods read [optimization.md](../architecture/optimization.md).

## The files and the trait

```
core/topo-core/src/
  problem.rs        what is solved: material, nodal loads, fixed components, springs, zones, parameters
  discretization.rs the trait below
  grid/             cubes: matrix-free operator, geometric multigrid, filter, cut cells, springs; a direct solver for a single layer
  mesh/             free meshes: half-stored block matrix, algebraic multigrid; a direct solver for a single layer
  fronts.rs         Cholesky factorization for nodes in a plane, for that of both
  gradients.rs      conjugate gradients, for the solver of both
  faces.rs          springs over faces and contacts, for both
  stress.rs         von Mises stress at the nodes, for both
  symmetry.rs       mirrorings and quarter turns: half a grid of cubes, and designs that stay symmetric
                    (the share of a free mesh: mesh/folded.rs)
  opt.rs, opt/      the loop as a Job, Heaviside, optimality criteria, MMA (`asymptotes.rs`), uncertain directions,
                    a limited displacement (`lightest.rs`), body forces (`weight.rs`)
```

The optimizer knows only one trait, `Discretization` in `discretization.rs`, so both discretizations share filter logic, projection,
update, boundary conditions and results. What it settles:

- **One numbering.** Arrays use the numbering of the problem, three values per node side by side. The cubes with their padding and the free
  mesh with its sorted nodes translate inside.
- **Several load cases** stand one after another in one `solve`, so they can share the work. `add_energy` takes pairs of
  displacements with a weight: that covers compliance, the adjoint of a mechanism, and the products an uncertain direction needs.
- **Start vectors belong to the caller,** also those of the transposed filter, one for each quantity.
- **Zones** are pinned at nodes all of whose cells lie in the zone. Only the discretization knows the neighbors: `nodes_inside`.
- **Volume** is linear in the physical density, so `volume_shares` is value and derivative at once.

## Contacts

**Contacts** (`Problem::contacts`) are springs over pieces of a face that hold only where the part pushes on them: the head and nut of a bolt.
The first steps of a job search which ones hold in the design it starts with; from then on each iteration sets them for the next one from
the solution it has anyway. Each takes the mean displacement of its piece only, so that the solution changes continuously when the contact opens.

## Goals

**Mechanisms.** With `Problem::output` the goal is no longer a stiff part, but a long movement: the displacements times these weights. Its
derivative needs a second solve with the weights as the load. Volume and compliance are the limits; without the second the design would merely become as
compliant as possible. Optimality criteria cannot do that, so the update is then the method of moving asymptotes
[[4]](../architecture/optimization.md#references), written as a search for the
two multipliers of the limits: no matrix, and exact to rounding. An actuator is a force and a spring on the same faces, an effector a spring and
an output; the core knows only these three.

**As light as possible** (`Parameters::most_displacement`, `opt/lightest.rs`). The goal is then the volume, and the limit is the largest displacement
anywhere in the part. The update is that of a mechanism.

- **Its derivative.** The largest displacement is not differentiable where the maximum passes from one node to another. So the direction comes from a
  mean over the volume to
  the power of 16, which takes a second solve, and the size from the largest displacement itself. Neither depends on units or mesh.
- **The start** is an even density with which the part moves about as far as allowed. It follows from one solve for the full part. If that already moves
  too far, the run is refused.
- **What counts is the finished part.** At its walls a design has densities in between, which make it softer than the part that is saved: by a tenth to a half,
  the more the larger the cells. The limit would then be met with too much material. So from β = 8 on each iteration also solves for the finished part,
  and the displacement of the design counts times the ratio of both (`State::finished`).
  A thin strut whose density is close to the threshold may belong to the finished part in one iteration and be missing in the next, so the ratio can change
  abruptly. The run therefore adopts an increase of the ratio immediately, but a decrease only gradually, by a fifth of the difference per iteration (on a
  logarithmic scale). Without this damping the amount of material oscillated in some runs and did not settle, and the final design had up to 40 % more
  material than necessary. While the finished part does not carry the load, the ratio is increased as well, which adds material.
- **Where the design comes apart** (more than 1.5 times as far as allowed), the disconnected remainder carries no load and would vanish as well. The
  displacement
  itself is then the goal until the part holds together again.
- **Checked:** a plate twice as long as high that may move twice as far as the full one keeps 37.9 % of its material with 16 and with 32 cells across and
  moves 1.015 and 0.999 times as far as allowed (200 iterations); the stiffest part of that weight moves 1.022 times as far. An angle bracket with
  solid zones, 400 iterations: 0.3997 mm of 0.4 mm with 54 % of the material.
- **Limits:** where so much displacement is allowed that struts would get thinner than cells and filter can show, the part moves less than allowed or does
  not carry the load. On coarse grids thin struts can also appear and disappear until the end, so that single iterations move several times too far.
  Without solid zones around the loads a run is less steady, as for the stiffest part.
- **Time:** three solves in an iteration instead of one, two before β = 8. For a full box with p = 3 the graphics card also gets new buffers for each of the
  two parts; around a part it does not.
- When β doubles the displacement jumps by some percent. A run should not end right after that.

**Forces of uncertain direction** (`Problem::turning`, `opt/directions.rs`) keep their size and turn: anywhere, or in a plane around the entered
direction by a normally distributed angle whose ± value is two standard deviations. Each is a sum of forces along x, y and z, so the
displacement of every direction is the same sum of three solutions. The goal is √(mean² + (κ · standard deviation)²) of the compliance
[[5]](../architecture/optimization.md#references), as in the
Python version. The compliance has degree two in the direction and its square degree four; twelve directions per force have
the exact means of both, so there is no sampling error. Several forces turn independently, which takes every combination, at most 12⁴.
A mechanism cannot be computed this way yet, and neither can a bolt: where it pushes depends on the direction. `Optimization::solid`
uses the directions as entered.

## Body forces

`Problem::body_force` is a force per volume of solid material (`opt/weight.rs`). It is added to every load just before a solve, so `Problem::load` stays what
acts on the faces, and nothing changes in a run without it.

- **The exponent p/2 of the weight** ended a trial of a deck fixed at both ends, 192 × 96 cells, 160 iterations, once with its own weight only and once with a
  load as well. With the density itself down to 0.1 or 0.15 and less below, a thin arch that carries nothing but itself stayed. With 0.25
  it stayed in one of two runs, too faint for the finished part to hold. With p/2 it never appeared. Compliance of the finished parts with the
  weight only: 0.0385 (0.1), 0.0315 (0.3), 0.0309 (p/2), 0.0325 (exponent 1.75, which leaves gray); with a load as well, all within 1.5 %.
- **MMA is as good as the optimality criteria**: the bracket in cells of 2.5 mm, 160 iterations, compliance 0.24862 with next to no weight and MMA, 0.24863 without.
- **What nothing holds.** A crumb that the grid cuts off the part and that no spring reaches would fall without end: `Problem::weightless` are its cells
  (`place/groups.rs`). A whole body of the part that is not held along x, y and z is refused, whatever the direction of its weight. In a
  finished part, also when it is calculated once more, such a body weighs nothing (`bodies.rs`).
- **The reactions** come from the stiffness of the cells (`Discretization::answer`), less the weight at the nodes, which no support has to be
  asked for.
- **As light as possible.** The full part need not be the stiffest one, so a run is not refused if that one moves too far; it starts from it and may end
  beyond the limit without an error.
- `Optimization::load` has the weight in it for a part from `place_density` only.
- Boxes of cubes without a part (`optimize`) take no body force.

## Resuming a run, and external use

**Stop and resume.** `Optimization` stays alive after its end; further steps equal the uninterrupted run bit for bit. A saved `State`
(design, iterations, β, contacts that hold, asymptotes, ratio of the finished part) lacks the start vectors, so a run resumed from it agrees up to the
tolerance of the solver.

**An external optimizer** (`Optimization::evaluate`) gives the design and gets the compliance of each load, the volume and their derivatives with
respect to it; filter, projection, zones and symmetry are those of an optimization. `Problem::load` then holds several loads one after another, each with
its contacts, displacements and a filter step for its derivative. Compared with the loop inside, an iteration costs 1 to 7 % more with one load (21,378 and
164,368 cells, Chromium in the cloud, 4 threads); the messages take 1 to 3 ms of it. The loop inside takes one load only, and a mechanism or a force of
uncertain direction cannot be combined with several.

**Any forces on a finished part** (`Optimization::place_density`, `Optimization::displace`): a density from anywhere takes the place of the design, solid
above a level as below, and any force at its nodes that of the loads. The contacts are those that hold under a load of the problem, so the displacement
is linear in the force. The volume around each node comes with it, so that a force can be spread over the material. It goes to the solid nodes only: on a
node in the void, held by hardly anything else, a force would do more work on the void than on the part. `Volumes::in_cells` has the solid share of
each Gauss point, with which the stiffness is integrated, so that one can compute the same integrals outside; `Optimization::load` has the forces of
the conditions at the nodes. For forces in balance with themselves the share of the void in the work is not looked at: small ones that act on a few nodes
move the part so little that it says nothing.

A method that asks for one displacement after the other can work with approximate ones (`Optimization::displace_roughly`): the solver stops once about
the given share
of the displacement is missing, and returns the forces that are left over as well. What it found is the displacement under the forces asked for without
those left over, to rounding, so nothing in it is wrong, it only belongs to other forces. These can be larger than the ones asked for: neighbors that
push against each other hardly move the part. An approximate displacement does not show whether the part is held sufficiently; only an exact one does.

Of a part that shares a mirror plane with its loads and supports, half can be placed for itself (`PartInGrid::half`, `Symmetry::moving`). Any force is
the sum of
one that is mirrored at the plane and one that is mirrored and reversed. The first keeps the plane where it is, the second moves it only along its normal,
so each has a half with supports of its own. The loads of the half stay its share of those of the whole: they only say which bodies belong to the part
and are what
`Optimization::load` returns. Not with a bolt: what it touches is decided by the load, which acts on one of the two halves only.
