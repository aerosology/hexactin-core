mod asymptotes;
mod contact;
mod criteria;
mod directions;
mod lightest;
mod projection;
mod update;
mod weight;

use crate::accelerator::Accelerator;
use crate::discretization::{Discretization, Grid, Mesh, Volumes};
use crate::grid::{Cubes, corners, nodes_of, shares_of_cells};
use crate::job::{Context, Job, JobError, Status, room_for, try_collect, try_vec};
use crate::mesh::{self, Folded, Free};
use crate::problem::{Parameters, Problem, Zone};
use crate::symmetry::{Loads, Symmetry, average};
use crate::vector::{change, dot, lanes, sum};
use directions::Directions;
use lightest::{Largest, Lightest};
use projection::project;
use std::borrow::Cow;
use weight::Weight;

/// Frees the nodes that no cell uses: what holds only them holds nothing. Refuses a load on one with the message for
/// its number, counted from 1.
fn release(problem: &mut Problem, used: &[bool], refusal: impl Fn(usize) -> String) -> Result<(), JobError> {
    for (node, _) in used.iter().enumerate().filter(|(_, used)| !**used) {
        let components = 3 * node..3 * node + 3;
        let output = problem.output.get(components.clone()).unwrap_or_default();
        let turning = problem.turning.iter().map(|t| &t.spread[node]);
        let loads = problem.load.chunks_exact(3 * used.len());
        let loads = loads.flat_map(|case| &case[components.clone()]);
        let forces = loads.chain(output).chain(turning);
        if forces.into_iter().any(|f| *f != 0.0) {
            return Err(JobError::BadInput(refusal(node + 1)));
        }
        problem.fixed[components.clone()].fill(false);
        if !problem.springs.is_empty() {
            problem.springs[components].fill(0.0);
        }
    }
    Ok(())
}

/// Where a run stands between two iterations. Going on from it equals the uninterrupted run up to the tolerance of the
/// solver; [`Job::step`] on the same [`Optimization`] equals it bit for bit, because it still has the start vectors.
#[derive(Clone, Debug, PartialEq)]
pub struct State {
    pub design: Vec<f64>,
    pub iterations: usize,
    pub beta: f64,
    /// Which [contacts](Problem::contacts) hold in the next iteration; empty without any, and until the first steps
    /// have found it. A run that goes on without it finds it anew. With several loads one after another.
    pub contact: Vec<bool>,
    /// What the update of a [mechanism](Problem::output), with a [limited displacement](Parameters::max_displacement) or
    /// with a [body force](Problem::body_force) keeps, four values per cell: the design before, the one before that, and
    /// the lower and upper asymptotes. Empty otherwise, and before the first iteration.
    pub asymptotes: Vec<f64>,
    /// With a [limited displacement](Parameters::max_displacement) how many times as far as the design the finished part
    /// moves, with a [limited stress](Parameters::max_stress) how many times the mean stress of the design its highest one
    /// is, see [`Optimization::follow_finished`]. 1 otherwise, and at the start.
    pub finished: f64,
}

/// Compliance and volume belong to the design the iteration started with, `change` to the update at its end, as in the
/// references.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Iteration {
    /// From 1.
    pub number: usize,
    /// With forces of [uncertain direction](Problem::turning) √(mean² + (conservatism · standard deviation)²).
    pub compliance: f64,
    /// Movement of the [output](Problem::output) of a mechanism.
    pub output: Option<f64>,
    /// How far the place moves that moves farthest, where this is [limited](Parameters::max_displacement). From β = 8 on
    /// in the finished part; `None` where that does not carry the load.
    pub displacement: Option<f64>,
    /// The highest stress, where this is [limited](Parameters::max_stress) and not [spared](Problem::spared). As for the
    /// displacement.
    pub stress: Option<f64>,
    pub volume: f64,
    /// Of a cell density.
    pub change: f64,
    pub beta: f64,
    pub solver_iterations: usize,
}

/// If more rounds than this are needed, the contact does not settle.
const MOST_ROUNDS: usize = 20;

/// From this β on a [limited displacement](Parameters::max_displacement) is that of the finished part. At its walls the
/// density of a design is in between, which makes it softer: the more, the larger the cells. Before, there is no part yet.
const FORMED: f64 = 8.0;

/// Where a part moves so many times as far as allowed, or as its design, a strut is missing.
const APART: f64 = 1.5;

/// On the way to the contact: which ones hold in the next round, and the rounds done.
struct Search {
    holds: Vec<bool>,
    /// The loads for which this is found
    settled: Vec<bool>,
    rounds: usize,
}

/// From [`Optimization::displace_roughly`], three values per node each
pub struct Rough {
    pub displacement: Vec<f64>,
    pub left: Vec<f64>,
}

/// A finished part from [`Optimization::place_density`]
struct Finished {
    level: f64,
    /// The load whose contacts the solver has now
    load: Option<usize>,
    /// What a [body force](Problem::body_force) does to it, three values per node
    weight: Option<Vec<f64>>,
}

/// Which design [`Optimization::displace`] moves while no finished part is placed
#[derive(Clone, Copy, PartialEq)]
enum Evaluated {
    None,
    /// That of [`Optimization::physical`]; the load whose contacts the solver has now, if it has the design at all
    Design {
        load: Option<usize>,
    },
}

/// Void that takes up more than this share of the work of the load stands in for material that is missing.
const MOST_IN_VOID: f64 = 0.01;

/// A load on a node below this share of the largest is left over from rounding where faces are placed.
const ROUNDING: f64 = 1e-9;

/// For each node whether one of the loads, three values per node, acts on it.
fn loaded(load: &[f64]) -> Vec<bool> {
    let largest = load.iter().fold(0.0, |most: f64, f| most.max(f.abs()));
    let nodes = load.as_chunks::<3>().0.iter();
    nodes
        .map(|load| load.iter().any(|f| f.abs() > ROUNDING * largest))
        .collect()
}

pub struct Solid {
    pub displacement: Vec<f64>,
    pub stress: Vec<f64>,
    /// Per node, as it was solved: with what was made solid under the load.
    pub density: Vec<f64>,
    /// As from [`Discretization::answer`], less the [body force](Problem::body_force) on the node
    pub answer: Vec<f64>,
    /// Movement of the [output](Problem::output) of a mechanism.
    pub output: Option<f64>,
}

/// Of [`Solid`]
struct Carried {
    density: Vec<f64>,
    displacement: Vec<f64>,
    /// What a [body force](Problem::body_force) does to it
    weight: Option<Vec<f64>>,
    /// For every node whether a cell around it has solid material
    around: Vec<bool>,
}

/// What [`Optimization::evaluate`] returns, of the whole part.
pub struct Evaluation {
    /// For each load, with its derivative with respect to the density of each cell of the design
    pub compliances: Vec<(f64, Vec<f64>)>,
    /// Share of the part that is filled
    pub volume: f64,
    pub volume_change: Vec<f64>,
    pub solver_iterations: usize,
}

pub struct Optimization {
    parameters: Parameters,
    state: State,
    physical: Vec<f64>,
    last: Option<Iteration>,
    on: Box<dyn Discretization>,
    /// As entered, also where the direction is uncertain. Several stand one after another.
    load: Vec<f64>,
    /// Comes on top of each load.
    weight: Option<Weight>,
    directions: Option<Directions>,
    springs: Vec<f64>,
    /// Until the contact is found.
    search: Option<Search>,
    placed: Option<Finished>,
    /// Whether the solver still has the design evaluated last, with the contacts of its last load
    evaluated: Evaluated,
    zones: Vec<Zone>,
    /// As from [`Symmetry::orbits`].
    orbits: Vec<u32>,
    /// How often the whole part has what is computed.
    copies: f64,
    /// Nodes inside a zone, whose physical density is 1 or 0: filter and projection would mix a zone with what lies
    /// beside it.
    solid: Vec<bool>,
    void: Vec<bool>,
    mechanism: Option<Movement>,
    lightest: Option<Lightest>,
    /// Derivative of the physical with respect to the filtered density.
    slope: Vec<f64>,
    // Start vectors of the solvers: each is the last solution of its own equation.
    filtered: Vec<f64>,
    displacement: Vec<f64>,
    compliance_filtered: Vec<f64>,
    volume_filtered: Vec<f64>,
}

/// A mechanism, with the start vectors of its own equations.
struct Movement {
    output: Vec<f64>,
    max_compliance: f64,
    /// The displacement if the output were the load.
    adjoint: Vec<f64>,
    filtered: Vec<f64>,
}

impl Optimization {
    /// `from` goes on from an earlier state; without it the run starts with an even density.
    pub fn on_grid(
        grid: &Grid,
        problem: Problem,
        parameters: Parameters,
        from: Option<State>,
    ) -> Result<Self, JobError> {
        Self::on_cubes(grid, None, problem, parameters, from, [None; 3])
    }

    /// [`Optimization::on_grid`] for a free mesh. Nodes without a cell have no equation and the density 0; a support on
    /// one counts for nothing, and a load on one is refused.
    pub fn on_mesh(
        mesh: &Mesh,
        problem: Problem,
        parameters: Parameters,
        from: Option<State>,
    ) -> Result<Self, JobError> {
        Self::on_share(mesh, None, problem, parameters, from)
    }

    /// [`Optimization::on_mesh`] with `folded` from the same mesh: keeps the design symmetric and computes only the share
    /// that this names. Designs, densities and displacements are those of its cells and nodes; compliance and volume are
    /// those of the whole part.
    pub fn on_folded_mesh(
        mesh: &Mesh,
        folded: &Folded,
        problem: Problem,
        parameters: Parameters,
        from: Option<State>,
    ) -> Result<Self, JobError> {
        Self::on_share(mesh, Some(folded), problem, parameters, from)
    }

    fn on_share(
        mesh: &Mesh,
        folded: Option<&Folded>,
        mut problem: Problem,
        parameters: Parameters,
        from: Option<State>,
    ) -> Result<Self, JobError> {
        let used = mesh::used(mesh)?;
        // Before the nodes without a cell are freed: a list of the wrong length is reported as such.
        problem.check(mesh.kinds.len(), used.len())?;
        release(&mut problem, &used, |node| {
            format!("a load acts on node {node}, counted in the order of the file, which belongs to no cell")
        })?;
        problem.check(mesh.kinds.len(), used.len())?;
        parameters.check()?;
        let (mut share, mut planes) = (mesh, &[][..]);
        if let Some(folded) = folded {
            folded.reduce(&mut problem)?;
            (share, planes) = (&folded.mesh, &folded.planes);
        }
        let on = Box::new(Free::new(share, &problem, &parameters, planes)?);
        let solid = on.volume_of(|cell| problem.zones[cell] == Zone::Solid);
        check_solid_share(solid, &parameters)?;
        check_saved(
            from.as_ref(),
            share.kinds.len(),
            share.points.len(),
            &problem,
            &parameters,
        )?;
        let mut job = Self::new(on, problem, parameters, from)?;
        if let Some(folded) = folded {
            job.orbits = folded.orbits.clone();
            job.copies = folded.copies() as f64;
        }
        Ok(job)
    }

    /// A part in a grid, cut out by its surface. `inside` has for each cell the shares of its eighths in the part, 0 to
    /// 1; eighth `i` lies at the corner `i & 1`, `i >> 1 & 1`, `i >> 2` along x, y and z. They weigh stiffness, filter
    /// and volume: volume fraction and solid zones refer to the part.
    ///
    /// The numbering stays that of the whole grid. A cell without a share keeps the design 0; a node without one around
    /// it has the density 0 and no equation, and a load on it is refused.
    ///
    /// The solver converges only if loaded cells hang together through their sides with a part that is held. Loads must
    /// be integrated with the shape functions of the cells over what lies in the part: any other load moves nodes that
    /// only slivers hold by large amounts and spoils the compliance.
    pub fn on_cut_grid(
        grid: &Grid,
        inside: &[[f32; 8]],
        problem: Problem,
        parameters: Parameters,
        from: Option<State>,
    ) -> Result<Self, JobError> {
        Self::on_cubes(grid, Some(inside), problem, parameters, from, [None; 3])
    }

    /// Keeps the design symmetric, and computes only the half, quarter or eighth of the grid that [`Symmetry`] names.
    /// Without `inside` the whole grid is the part; both are as in [`Optimization::on_cut_grid`]. Designs, densities
    /// and displacements are those of the cells and nodes that are computed; compliance and volume are those of the
    /// whole part.
    pub fn on_symmetric_grid(
        grid: &Grid,
        inside: Option<Vec<[f32; 8]>>,
        mut problem: Problem,
        symmetry: &Symmetry,
        parameters: Parameters,
        from: Option<State>,
    ) -> Result<Self, JobError> {
        grid.check()?;
        problem.check(grid.cell_count(), grid.node_count())?;
        let cut = inside.is_some();
        let mut inside = inside.unwrap_or_default();
        if cut {
            check_shares(&inside, grid)?;
        }
        let half = symmetry.reduce(grid, &mut inside, &mut problem)?;
        let inside = cut.then_some(&inside[..]);
        let mut job = Self::on_cubes(&half, inside, problem, parameters, from, symmetry.mirrored())?;
        job.orbits = symmetry.orbits(grid)?;
        job.copies = symmetry.copies() as f64;
        Ok(job)
    }

    /// The grid goes on beyond its end along the axes that are `mirrored`.
    fn on_cubes(
        grid: &Grid,
        inside: Option<&[[f32; 8]]>,
        mut problem: Problem,
        parameters: Parameters,
        from: Option<State>,
        mirrored: [Option<Loads>; 3],
    ) -> Result<Self, JobError> {
        grid.check()?;
        problem.check(grid.cell_count(), grid.node_count())?;
        parameters.check()?;
        if parameters.bending_modes {
            return Err(JobError::BadInput(
                "bending modes are for the cells of a free mesh, not for cubes".into(),
            ));
        }
        let Some(inside) = inside else {
            check_solid(&problem.zones, |_| 1.0, &parameters)?;
            check_saved(
                from.as_ref(),
                grid.cell_count(),
                grid.node_count(),
                &problem,
                &parameters,
            )?;
            let on = Box::new(Cubes::new(grid, None, &problem, &parameters, mirrored)?);
            return Self::new(on, problem, parameters, from);
        };
        check_shares(inside, grid)?;
        let part = shares_of_cells(inside)?;
        let nodes = nodes_of(grid, &part)?;
        release(&mut problem, &nodes, |_| {
            "a load lies beside the part, where nothing can carry it".into()
        })?;
        problem.face_springs.retain(|spring| part[spring.cell] > 0.0);
        problem.contacts.retain(|contact| part[contact.spring.cell] > 0.0);
        for (zone, share) in problem.zones.iter_mut().zip(&part) {
            if *share == 0.0 {
                *zone = Zone::Void;
            }
        }
        if parameters.max_stress.is_some() {
            spare_slivers(&mut problem, grid, inside)?;
        }
        problem.check(grid.cell_count(), grid.node_count())?;
        check_solid(&problem.zones, |cell| part[cell], &parameters)?;
        check_saved(
            from.as_ref(),
            grid.cell_count(),
            grid.node_count(),
            &problem,
            &parameters,
        )?;
        let on = Box::new(Cubes::new(grid, Some(inside), &problem, &parameters, mirrored)?);
        let mut job = Self::new(on, problem, parameters, from)?;
        for (x, share) in job.state.design.iter_mut().zip(&part) {
            *x = if *share > 0.0 { *x } else { 0.0 };
        }
        Ok(job)
    }

    fn new(
        on: Box<dyn Discretization>,
        problem: Problem,
        parameters: Parameters,
        from: Option<State>,
    ) -> Result<Self, JobError> {
        let started = from.as_ref().is_some_and(|state| state.iterations > 0);
        let lightest = Lightest::new(&problem, &parameters, &*on, started)?;
        let weight = Weight::new(&problem, parameters.penalty, &*on)?;
        let Problem {
            mut load,
            turning,
            springs,
            contacts,
            zones,
            output,
            ..
        } = problem;
        // A light run finds its own start, from the full part.
        let from = from.filter(|_| lightest.is_none() || started);
        let state = match from {
            Some(state) => state,
            None => {
                let even = lightest.as_ref().map_or(parameters.volume_fraction, |_| 1.0);
                let mut design = try_vec(even, on.cells())?;
                for (x, zone) in design.iter_mut().zip(&zones) {
                    match zone {
                        Zone::Free => {}
                        // Not 1 and 0, so that the update can still move them.
                        Zone::Solid => *x = 0.995,
                        Zone::Void => *x = 0.005,
                    }
                }
                State {
                    design,
                    iterations: 0,
                    beta: 1.0,
                    contact: vec![],
                    asymptotes: vec![],
                    finished: 1.0,
                }
            }
        };
        let loads = load.len() / (3 * on.nodes());
        let pieces = contacts.len() * loads;
        let search = (state.contact.len() != pieces).then_some(Search {
            holds: try_vec(true, pieces)?,
            settled: vec![false; loads],
            rounds: 0,
        });
        let nodes = on.nodes();
        let mechanism = match (output.is_empty(), parameters.max_compliance) {
            (true, None) => None,
            (true, Some(_)) => {
                return Err(JobError::BadInput(
                    "only a mechanism has a limit of its compliance".into(),
                ));
            }
            (false, None) => return Err(JobError::BadInput("a mechanism needs a limit of its compliance".into())),
            (false, Some(max_compliance)) => Some(Movement {
                output,
                max_compliance,
                adjoint: try_vec(0.0, 3 * nodes)?,
                filtered: try_vec(0.0, nodes)?,
            }),
        };
        let directions = match (turning.is_empty(), parameters.conservatism) {
            (true, _) => None,
            (false, None) => {
                return Err(JobError::BadInput("an uncertain direction needs a conservatism".into()));
            }
            (false, Some(conservatism)) => {
                let directions = Directions::new(&load, &turning, conservatism, weight.is_some())?;
                directions.add_entered(&mut load);
                Some(directions)
            }
        };
        let displacement = try_vec(0.0, load.len())?;
        Ok(Self {
            parameters,
            state,
            physical: vec![],
            last: None,
            solid: on.nodes_inside(&|cell| zones[cell] == Zone::Solid)?,
            void: on.nodes_inside(&|cell| zones[cell] == Zone::Void)?,
            load,
            weight,
            directions,
            springs,
            search,
            placed: None,
            evaluated: Evaluated::None,
            zones,
            mechanism,
            lightest,
            orbits: vec![],
            copies: 1.0,
            slope: try_vec(0.0, nodes)?,
            filtered: try_vec(0.0, nodes)?,
            displacement,
            compliance_filtered: try_vec(0.0, loads * nodes)?,
            volume_filtered: try_vec(0.0, nodes)?,
            on,
        })
    }

    pub fn accelerate(&mut self, accelerator: Box<dyn Accelerator>) {
        self.on.accelerate(accelerator);
    }

    /// Takes the graphics card back, for the optimization that follows this one.
    pub fn release(&mut self) -> Option<Box<dyn Accelerator>> {
        self.on.release()
    }

    pub fn last(&self) -> Option<Iteration> {
        self.last
    }

    /// Whether the last iteration changed no cell density by more than the tolerance.
    pub fn converged(&self) -> bool {
        self.last.is_some_and(|i| i.change <= self.parameters.tolerance)
    }

    /// A run that ended at its limit goes on with the next step.
    pub fn set_max_iterations(&mut self, iterations: usize) {
        self.parameters.max_iterations = iterations;
    }

    pub fn state(&self) -> &State {
        &self.state
    }

    /// Filtered and projected densities per node, of the design the last iteration started with; empty before the first
    /// step. A first step at the limit fills them from the design it has.
    pub fn physical(&self) -> &[f64] {
        &self.physical
    }

    /// Of the [`State`], for one of the [`Problem::load`]s
    pub fn contact(&self, load: usize) -> &[bool] {
        contact_of(&self.state.contact, self.loads(), load)
    }

    pub fn loads(&self) -> usize {
        self.load.len() / (3 * self.on.nodes())
    }

    /// Three values per node; for a part from [`Optimization::place_density`] with what a
    /// [body force](Problem::body_force) does to it.
    pub fn load(&self, number: usize) -> Result<Option<Cow<'_, [f64]>>, JobError> {
        let load = self.load.chunks_exact(3 * self.on.nodes()).nth(number);
        let weight = self.placed.as_ref().and_then(|placed| placed.weight.as_deref());
        load.map(|load| weight::with(load, weight)).transpose()
    }

    /// One per cell of the design. What lies outside of a part is void.
    pub fn zones(&self) -> &[Zone] {
        &self.zones
    }

    /// For an optimizer outside: what each load does to a part with this `design` and how that changes with it. Zones
    /// keep their density, whatever `design` has there. Which contacts hold is found for the first design; from then on
    /// each one sets them for the next, as in an optimization. A mechanism is refused.
    pub fn evaluate(&mut self, cx: &Context<'_>, design: Vec<f64>, beta: f64) -> Result<Evaluation, JobError> {
        if self.mechanism.is_some() {
            return Err(JobError::BadInput("a mechanism cannot be evaluated".into()));
        }
        if self.lightest.is_some() {
            return Err(JobError::BadInput(
                "an evaluation has no goal, so no limit of the displacement".into(),
            ));
        }
        if design.len() != self.zones.len() || !design.iter().all(|x| (0.0..=1.0).contains(x)) {
            return Err(JobError::BadInput(
                "a design needs a density from 0 to 1 for each cell that is computed".into(),
            ));
        }
        if !(beta.is_finite() && beta >= 1.0) {
            return Err(JobError::BadInput(format!("β must be at least 1, not {beta}")));
        }
        self.placed = None;
        self.state.design = design;
        self.state.beta = beta;
        for (x, zone) in self.state.design.iter_mut().zip(&self.zones) {
            match zone {
                Zone::Free => {}
                Zone::Solid => *x = 1.0,
                Zone::Void => *x = 0.0,
            }
        }
        if self.search.is_some() {
            self.find_physical(cx, beta)?;
            self.find_contacts(cx, None)?;
        }
        let analysis = self.analyze(cx, beta)?;
        self.state.contact = analysis.contact;
        // The contacts just found may be others than the solver has.
        self.evaluated = Evaluated::Design {
            load: self.state.contact.is_empty().then_some(0),
        };
        let compliances = analysis
            .compliances
            .into_iter()
            .map(|(compliance, change)| Ok((self.copies * compliance, self.of_design(change, self.copies)?)));
        Ok(Evaluation {
            compliances: compliances.collect::<Result<_, JobError>>()?,
            volume: analysis.volume,
            volume_change: self.of_design(analysis.volume_change, 1.0)?,
            solver_iterations: analysis.solver_iterations,
        })
    }

    /// A derivative with respect to each cell, as an optimizer outside needs it
    fn of_design(&self, mut derivative: Vec<f64>, factor: f64) -> Result<Vec<f64>, JobError> {
        if !self.orbits.is_empty() {
            average(&self.orbits, &mut derivative)?;
        }
        for (x, zone) in derivative.iter_mut().zip(&self.zones) {
            *x = if *zone == Zone::Free { factor * *x } else { 0.0 };
        }
        Ok(derivative)
    }

    /// The part as it is saved: solid where [`Optimization::physical`] exceeds `level`, void elsewhere, with the load
    /// of this number carried once more by the supports and contacts of the last iteration. `None` if the solid part does
    /// not carry it, `NotConverged` if the solver cannot tell. Under all loads the part is solid everywhere, about half a
    /// cell deep, or a load would have nothing to act on in a gap. A body without a load is left out: it carries nothing,
    /// and afloat in the void it costs the solver most of its steps. A run that goes on after this gives the same as
    /// without.
    pub fn solid(&mut self, cx: &Context<'_>, level: f64, number: usize) -> Result<Option<Solid>, JobError> {
        let Some(Carried {
            density,
            displacement,
            weight,
            around,
        }) = self.carry(cx, level, number)?
        else {
            return Ok(None);
        };
        let mut stress = try_vec(0.0, self.on.nodes())?;
        self.on.von_mises(cx, &displacement, &mut stress)?;
        // There it would be that of solid material under the strain of the void.
        for (stress, _) in stress.iter_mut().zip(&around).filter(|(_, around)| !**around) {
            *stress = 0.0;
        }
        let output = self.mechanism.as_ref();
        let output = output.map(|m| self.copies * dot(cx.pool, &m.output, &displacement));
        let mut answer = self.on.answer(&displacement)?;
        if let Some(weight) = &weight {
            answer.iter_mut().zip(weight).for_each(|(to, f)| *to -= f);
        }
        Ok(Some(Solid {
            displacement,
            stress,
            density,
            answer,
            output,
        }))
    }

    fn carry(&mut self, cx: &Context<'_>, level: f64, number: usize) -> Result<Option<Carried>, JobError> {
        self.placed = None;
        if self.evaluated != Evaluated::None {
            self.evaluated = Evaluated::Design { load: None };
        }
        let mut density = try_collect(self.physical.iter().copied())?;
        let size = 3 * density.len();
        let mut is_loaded = try_vec(false, density.len())?;
        for load in self.load.chunks_exact(size) {
            is_loaded
                .iter_mut()
                .zip(loaded(load))
                .for_each(|(any, own)| *any |= own);
        }
        for (rho, _) in density
            .iter_mut()
            .zip(&is_loaded)
            .filter(|(rho, loaded)| **rho <= level && **loaded)
        {
            *rho = 1.0;
        }
        let weight = self.weight_of_solid(&density, level)?;
        // The place a mechanism is to move counts as a load, whether anything moves it or not.
        let output = self.mechanism.as_ref().map(|m| &m.output);
        let acts = |force: &[f64], node: usize| force[3 * node..][..3] != [0.0; 3];
        let at = |node: usize| {
            is_loaded[node]
                || output.is_some_and(|output| acts(output, node))
                || weight.as_ref().is_some_and(|weight| acts(weight, node))
        };
        let around = self.on.around_bodies(&density, level, &at)?;
        for (rho, _) in density.iter_mut().zip(&around).filter(|(_, around)| !**around) {
            *rho = 0.0;
        }
        let own = size * number..size * (number + 1);
        let load = &weight::with(&self.load[own.clone()], weight.as_deref())?;
        self.on
            .set_contact(contact_of(&self.state.contact, self.loads(), number));
        self.on.set_solid(cx, &density, level)?;
        let mut displacement = try_collect(self.displacement[own].iter().copied())?;
        self.on.solve(cx, load, &mut displacement)?;
        let work = dot(cx.pool, load, &displacement);
        let in_void = self.on.void_energy(cx, &displacement)?;
        if in_void > MOST_IN_VOID * work {
            return Ok(None);
        }
        Ok(Some(Carried {
            density,
            displacement,
            weight,
            around,
        }))
    }

    fn weight_of_solid(&self, density: &[f64], level: f64) -> Result<Option<Vec<f64>>, JobError> {
        let of = |weight: &Weight| weight.of_solid(&self.on.solid_node_volumes(density, level)?);
        self.weight.as_ref().map(of).transpose()
    }

    /// Takes a finished part instead of a design: solid where `density`, one value per node, exceeds `level`. Bodies
    /// that join no load with a support are left out of the volumes, as if they were void. Finds for each load which contacts hold.
    pub fn place_density(&mut self, cx: &Context<'_>, density: Vec<f64>, level: f64) -> Result<Volumes, JobError> {
        if density.len() != self.on.nodes() || !density.iter().all(|x| x.is_finite()) || !level.is_finite() {
            return Err(JobError::BadInput(
                "a finished part needs a density for each node".into(),
            ));
        }
        if !self.orbits.is_empty() {
            return Err(JobError::BadInput(
                "a finished part has to be placed without symmetry".into(),
            ));
        }
        let weight = self.weight_of_solid(&density, level)?;
        let mut loaded = try_vec(0.0, 3 * density.len())?;
        for load in self.load.chunks_exact(loaded.len()).chain(weight.as_deref()) {
            let largest = load.iter().fold(0.0, |most: f64, f| most.max(f.abs()));
            for (to, f) in loaded
                .iter_mut()
                .zip(load)
                .filter(|(_, f)| f.abs() > ROUNDING * largest)
            {
                *to = f.abs();
            }
        }
        let volumes = self.on.solid_volumes(&density, level, &loaded)?;
        if !volumes.of_nodes.iter().any(|v| *v > 0.0) {
            return Err(JobError::BadInput(
                "the solid part does not join a load with a support".into(),
            ));
        }
        self.placed = None;
        self.evaluated = Evaluated::None;
        self.physical = density;
        for (rho, share) in self.physical.iter_mut().zip(self.on.volume_shares()) {
            *rho = if *share > 0.0 { *rho } else { 0.0 };
        }
        let pieces = self.search.as_ref().map_or(self.state.contact.len(), |s| s.holds.len());
        if pieces > 0 {
            self.search = Some(Search {
                holds: try_vec(true, pieces)?,
                settled: vec![false; self.loads()],
                rounds: 0,
            });
            self.find_contacts(cx, weight.as_deref())?;
        }
        self.placed = Some(Finished {
            level,
            load: None,
            weight,
        });
        Ok(volumes)
    }

    /// The displacement of the part from [`Optimization::place_density`] or of the design from [`Optimization::evaluate`],
    /// whichever came later, under `force`, three values per node, in place of its loads. It is linear in the force: the contacts that hold under the load `number` hold here as well. `None` if the
    /// supports do not hold the part against it, which nobody asks of a force `in_balance` with itself: however little it moves the part,
    /// what it does to the void counts for nothing. Nor is it asked of a design, which is still half void.
    pub fn displace(
        &mut self,
        cx: &Context<'_>,
        number: usize,
        force: &[f64],
        in_balance: bool,
    ) -> Result<Option<Vec<f64>>, JobError> {
        self.stand_ready(cx, number, force)?;
        let mut displacement = try_vec(0.0, force.len())?;
        match self.on.solve(cx, force, &mut displacement) {
            Err(JobError::NotConverged { .. }) => return Ok(None),
            solved => solved?,
        };
        if in_balance || self.placed.is_none() {
            return Ok(Some(displacement));
        }
        let work = dot(cx.pool, force, &displacement);
        let in_void = self.on.void_energy(cx, &displacement)?;
        Ok((in_void <= MOST_IN_VOID * work).then_some(displacement))
    }

    /// The same in a fraction of the time, for a method that improves on it: the displacement under `force` without what is
    /// `left`. About `tolerance` of the displacement is missing; the forces left can be larger than `force`. Does not ask whether the supports hold the part: `None` only if
    /// there is no solution.
    pub fn displace_roughly(
        &mut self,
        cx: &Context<'_>,
        number: usize,
        force: &[f64],
        tolerance: f64,
    ) -> Result<Option<Rough>, JobError> {
        if !(tolerance > 0.0 && tolerance < 1.0) {
            return Err(JobError::BadInput(format!(
                "the tolerance has to be between 0 and 1, not {tolerance}"
            )));
        }
        self.stand_ready(cx, number, force)?;
        let (mut displacement, mut left) = (try_vec(0.0, force.len())?, try_vec(0.0, force.len())?);
        match self
            .on
            .solve_roughly(cx, tolerance, force, &mut displacement, &mut left)
        {
            Err(JobError::NotConverged { .. }) => Ok(None),
            solved => solved.map(|()| Some(Rough { displacement, left })),
        }
    }

    /// The derivative of Σ wᵢ uᵢᵀ K uᵢ + Σ gₙ ρₙ with respect to the density of each cell of the design from
    /// [`Optimization::evaluate`], at fixed uᵢ: the `displacements` with their weights wᵢ, three values per node each, and
    /// `by_density` the factors gₙ of the physical densities ρₙ. K has the contacts that hold under the load `number`.
    pub fn differentiate(
        &mut self,
        cx: &Context<'_>,
        number: usize,
        displacements: &[(f64, Vec<f64>)],
        by_density: &[f64],
    ) -> Result<Vec<f64>, JobError> {
        self.check_evaluated()?;
        let nodes = self.physical.len();
        let fits = |values: &[f64], count: usize| values.len() == count && values.iter().all(|x| x.is_finite());
        let all_fit = displacements
            .iter()
            .all(|(weight, u)| weight.is_finite() && fits(u, 3 * nodes));
        if !all_fit || !fits(by_density, nodes) || number >= self.loads() {
            return Err(JobError::BadInput(
                "a derivative needs three values for each node of a displacement, one for each density, and one of the loads".into(),
            ));
        }
        self.take_up(cx, number)?;
        let mut change = try_collect(by_density.iter().copied())?;
        for (weight, u) in displacements {
            self.on.add_energy(cx, *weight, u, u, &mut change)?;
        }
        let (mut back, mut between) = (try_vec(0.0, nodes)?, try_vec(0.0, nodes)?);
        multiply(cx, &change, &self.slope, &mut back);
        let mut derivative = try_vec(0.0, self.zones.len())?;
        self.on.filter_transposed(cx, &back, &mut between, &mut derivative)?;
        self.of_design(derivative, 1.0)
    }

    fn check_evaluated(&self) -> Result<(), JobError> {
        if self.evaluated == Evaluated::None {
            return Err(JobError::BadInput(
                "no finished part was placed and no design evaluated".into(),
            ));
        }
        if self.copies != 1.0 || !self.orbits.is_empty() {
            return Err(JobError::BadInput(
                "a design can only be moved by any force without symmetry".into(),
            ));
        }
        Ok(())
    }

    /// Checks `force` as well.
    fn stand_ready(&mut self, cx: &Context<'_>, number: usize, force: &[f64]) -> Result<(), JobError> {
        let loads = self.loads();
        if self.placed.is_none() {
            self.check_evaluated()?;
        }
        if force.len() != 3 * self.physical.len() || !force.iter().all(|f| f.is_finite()) || number >= loads {
            return Err(JobError::BadInput(
                "a force needs three values for each node, and one of the loads".into(),
            ));
        }
        self.take_up(cx, number)
    }

    /// Gives the solver the placed part or the design with the contacts of the load `number`, unless it has them.
    fn take_up(&mut self, cx: &Context<'_>, number: usize) -> Result<(), JobError> {
        let has = match (&self.placed, self.evaluated) {
            (Some(placed), _) => placed.load,
            (None, Evaluated::Design { load }) => load,
            (None, Evaluated::None) => None,
        };
        let no_contacts = self.state.contact.is_empty();
        if has == Some(number) || (has.is_some() && no_contacts) {
            return Ok(());
        }
        if !no_contacts {
            self.on
                .set_contact(contact_of(&self.state.contact, self.loads(), number));
        }
        if let Some(placed) = &mut self.placed {
            placed.load = None;
            self.on.set_solid(cx, &self.physical, placed.level)?;
            placed.load = Some(number);
        } else {
            self.evaluated = Evaluated::Design { load: None };
            self.on.set_density(cx, &self.physical)?;
            self.evaluated = Evaluated::Design { load: Some(number) };
        }
        Ok(())
    }

    fn find_physical(&mut self, cx: &Context<'_>, beta: f64) -> Result<(), JobError> {
        self.evaluated = Evaluated::None;
        self.on.filter(cx, &self.state.design, &mut self.filtered)?;
        if self.physical.is_empty() {
            self.physical = try_vec(0.0, self.filtered.len())?;
        }
        let (physical, slope) = (&mut self.physical, &mut self.slope);
        project(cx.pool, beta, &self.filtered, physical, slope);
        for (node, (solid, void)) in self.solid.iter().zip(&self.void).enumerate() {
            if *solid || *void {
                physical[node] = if *solid { 1.0 } else { 0.0 };
                slope[node] = 0.0;
            }
        }
        if let Some(weight) = &mut self.weight {
            weight.follow(cx.pool, physical);
        }
        Ok(())
    }

    fn analyze(&mut self, cx: &Context<'_>, beta: f64) -> Result<Analysis, JobError> {
        self.find_physical(cx, beta)?;
        let (cells, nodes) = (self.state.design.len(), self.physical.len());
        // With its derivative with respect to the physical density
        let mut compliances: Vec<(f64, Vec<f64>)> = vec![];
        let mut solver_iterations = 0;
        let mut next = room_for(self.state.contact.len())?;
        if let Some(directions) = &mut self.directions {
            self.on.set_density(cx, &self.physical)?;
            let mut change = try_vec(0.0, nodes)?;
            if let Some(weight) = &self.weight {
                directions.set_weight(weight.acting());
            }
            let (loads, displacements) = directions.equations();
            solver_iterations = self.on.solve(cx, loads, displacements)?;
            let weight = self.weight.as_ref().map(|weight| (weight, &self.physical[..]));
            compliances.push((directions.goal(cx, &*self.on, weight, &mut change)?, change));
        } else {
            let (size, loads) = (3 * nodes, self.loads());
            for n in 0..loads {
                // What holds the part against one load may let it go under another, which is another matrix.
                if n == 0 || !self.state.contact.is_empty() {
                    self.on.set_contact(contact_of(&self.state.contact, loads, n));
                    self.on.set_density(cx, &self.physical)?;
                }
                let mut change = try_vec(0.0, nodes)?;
                let u = &mut self.displacement[size * n..][..size];
                let load = Weight::on_design(self.weight.as_ref(), &self.load[size * n..][..size])?;
                let iterations = self.on.solve(cx, &load, u)?;
                solver_iterations = solver_iterations.max(iterations);
                let u = &*u;
                let mut compliance = self.on.add_energy(cx, -1.0, u, u, &mut change)?;
                if let Some(weight) = &self.weight {
                    weight.add_change(cx.pool, 2.0, &self.physical, u, &mut change);
                }
                if !self.springs.is_empty() {
                    compliance += sum(cx.pool, u.len(), |piece| {
                        let (u, springs) = (&u[piece.clone()], &self.springs[piece]);
                        lanes(u.len(), |i| springs[i] * u[i] * u[i])
                    });
                }
                compliances.push((compliance, change));
                // One round for each iteration: the contact changes in few places there, and costs no solve of its own.
                let forces = self.on.contact_forces(u)?;
                next.extend(forces.iter().map(|force| *force > 0.0));
            }
        }
        if !compliances.iter().all(|(compliance, _)| compliance.is_finite()) {
            return Err(JobError::NotConverged {
                iterations: solver_iterations,
            });
        }
        let volume = dot(cx.pool, self.on.volume_shares(), &self.physical);
        let mut movement = None;
        if let Some(Movement {
            output,
            adjoint,
            filtered,
            ..
        }) = &mut self.mechanism
        {
            solver_iterations = solver_iterations.max(self.on.solve(cx, output, adjoint)?);
            let mut change = try_vec(0.0, nodes)?;
            self.on.add_energy(cx, -1.0, &self.displacement, adjoint, &mut change)?;
            if let Some(weight) = &self.weight {
                weight.add_change(cx.pool, 1.0, &self.physical, adjoint, &mut change);
            }
            let mut back = try_vec(0.0, nodes)?;
            multiply(cx, &change, &self.slope, &mut back);
            let mut change = try_vec(0.0, cells)?;
            self.on.filter_transposed(cx, &back, filtered, &mut change)?;
            movement = Some((dot(cx.pool, output, &self.displacement), change));
        }
        let mut largest = None;
        if let Some(lightest) = &mut self.lightest {
            let mut change = try_vec(0.0, nodes)?;
            let u = &self.displacement;
            let found = lightest.largest(cx, &*self.on, &self.physical, u, &mut change)?;
            let iterations = self.on.solve(cx, &found.pull, &mut lightest.adjoint)?;
            solver_iterations = solver_iterations.max(iterations);
            self.on.add_energy(cx, -1.0, u, &lightest.adjoint, &mut change)?;
            if let Some(weight) = &self.weight {
                weight.add_change(cx.pool, 1.0, &self.physical, &lightest.adjoint, &mut change);
            }
            let mut back = try_vec(0.0, nodes)?;
            multiply(cx, &change, &self.slope, &mut back);
            let mut change = try_vec(0.0, cells)?;
            self.on
                .filter_transposed(cx, &back, &mut lightest.filtered, &mut change)?;
            largest = Some((found, change));
        }

        // Back through the projection and the filter to the cells
        let mut back = try_vec(0.0, nodes)?;
        let filtered = self.compliance_filtered.chunks_exact_mut(nodes);
        for ((_, change), filtered) in compliances.iter_mut().zip(filtered) {
            multiply(cx, change, &self.slope, &mut back);
            *change = try_vec(0.0, cells)?;
            self.on.filter_transposed(cx, &back, filtered, change)?;
        }
        multiply(cx, self.on.volume_shares(), &self.slope, &mut back);
        let mut volume_change = try_vec(0.0, cells)?;
        self.on
            .filter_transposed(cx, &back, &mut self.volume_filtered, &mut volume_change)?;
        Ok(Analysis {
            compliances,
            volume,
            volume_change,
            movement,
            largest,
            solver_iterations,
            contact: next,
        })
    }
}

/// The strain where less than half of each eighth of a cell at a node lies in the part says nothing about the stress: it
/// grows without a limit as the sliver gets thinner.
fn spare_slivers(problem: &mut Problem, grid: &Grid, inside: &[[f32; 8]]) -> Result<(), JobError> {
    let mut filled = try_vec(false, grid.node_count())?;
    for (cell, eighths) in inside.iter().enumerate() {
        for (node, share) in corners(grid.cells, cell).into_iter().zip(eighths) {
            filled[node] |= *share >= 0.5;
        }
    }
    if problem.spared.is_empty() {
        problem.spared = try_vec(false, grid.node_count())?;
    }
    for (spared, filled) in problem.spared.iter_mut().zip(filled) {
        *spared |= !filled;
    }
    Ok(())
}

/// Refuses solid zones that alone need more than the volume allowed. `share` is the volume of a cell.
fn check_solid(zones: &[Zone], share: impl Fn(usize) -> f64, parameters: &Parameters) -> Result<(), JobError> {
    let volume = |of: &dyn Fn(Zone) -> bool| (0..zones.len()).filter(|c| of(zones[*c])).map(&share).sum::<f64>();
    check_solid_share(volume(&|zone| zone == Zone::Solid) / volume(&|_| true), parameters)
}

/// `solid` is the share of the volume in solid zones.
fn check_solid_share(solid: f64, parameters: &Parameters) -> Result<(), JobError> {
    // The margin is for rounding only.
    if solid > parameters.volume_fraction * (1.0 + 1e-9) {
        return Err(JobError::BadInput(format!(
            "the solid zones alone fill {:.2} % of the volume, but only {:.2} % may be filled: allow more material or make the solid zones smaller",
            100.0 * solid,
            100.0 * parameters.volume_fraction
        )));
    }
    Ok(())
}

fn check_shares(inside: &[[f32; 8]], grid: &Grid) -> Result<(), JobError> {
    if inside.len() != grid.cell_count() {
        return Err(JobError::BadInput("the shares of the cells do not fit the grid".into()));
    }
    if !inside.iter().flatten().all(|share| (0.0..=1.0).contains(share)) {
        return Err(JobError::BadInput("the share of a cell must be between 0 and 1".into()));
    }
    Ok(())
}

/// That of the load `n` in the list for all
fn contact_of(contact: &[bool], loads: usize, n: usize) -> &[bool] {
    let own = contact.len() / loads;
    &contact[own * n..own * (n + 1)]
}

fn check_saved(
    from: Option<&State>,
    cells: usize,
    nodes: usize,
    problem: &Problem,
    parameters: &Parameters,
) -> Result<(), JobError> {
    let limited = parameters.max_displacement.is_some() || parameters.max_stress.is_some();
    let contacts = problem.contacts.len() * (problem.load.len() / (3 * nodes));
    // By the method of moving asymptotes after its first iteration
    let kept = |iterations| {
        if (!problem.output.is_empty() || limited || problem.body_force != [0.0; 3]) && iterations > 0 {
            asymptotes::KEPT_ARRAYS * cells
        } else {
            0
        }
    };
    if let Some(State {
        design,
        iterations,
        beta,
        contact,
        asymptotes,
        finished,
    }) = from
        && (design.len() != cells
            || asymptotes.len() != kept(*iterations)
            || !asymptotes.iter().all(|x| x.is_finite())
            || !(contact.len() == contacts || contact.is_empty())
            || !design.iter().all(|x| (0.0..=1.0).contains(x))
            || !(beta.is_finite() && *beta >= 1.0)
            || !(finished.is_finite() && *finished > 0.0))
    {
        return Err(JobError::BadInput("the saved design does not fit this problem".into()));
    }
    Ok(())
}

struct Analysis {
    /// Under each load, with its derivative with respect to the design
    compliances: Vec<(f64, Vec<f64>)>,
    volume: f64,
    volume_change: Vec<f64>,
    /// Of the output of a mechanism, with its derivatives.
    movement: Option<(f64, Vec<f64>)>,
    /// With the derivatives of the logarithm in [`Largest::pull`] with respect to the design
    largest: Option<(Largest, Vec<f64>)>,
    solver_iterations: usize,
    /// For the next iteration, as in [`State`]
    contact: Vec<bool>,
}

fn multiply(cx: &Context<'_>, a: &[f64], b: &[f64], to: &mut [f64]) {
    change(cx.pool, [to], |piece, [to]| {
        for ((to, a), b) in to.iter_mut().zip(&a[piece.clone()]).zip(&b[piece]) {
            *to = a * b;
        }
    });
}

impl Job for Optimization {
    /// One iteration, or first a few steps that find which contacts hold and where a light part starts; [`Status::Done`] once the run
    /// has converged or reached its limit, where a step does no iteration. After an error, a cancel included, the run
    /// cannot go on, but [`Optimization::state`] still holds the last finished iteration.
    fn step(&mut self, cx: &Context<'_>) -> Result<Status, JobError> {
        cx.check_cancelled()?;
        if self.loads() > 1 {
            return Err(JobError::BadInput("an optimization takes one load only".into()));
        }
        if let Some(search) = self.search.take() {
            if search.rounds == 0 {
                self.find_physical(cx, self.state.beta)?;
            }
            self.search = self.find_contact(cx, search, None)?;
            return Ok(Status::Running);
        }
        if self.state.iterations >= self.parameters.max_iterations {
            if self.physical.is_empty() {
                self.find_physical(cx, self.state.beta)?;
            }
            return Ok(Status::Done);
        }
        let is_loaded = self.directions.is_some() || self.load.iter().any(|f| *f != 0.0);
        if !is_loaded && !self.zones.contains(&Zone::Solid) {
            return Err(JobError::BadInput(
                "the part has nothing to carry but its own weight, so the best one is none: add a force or a zone that stays solid"
                    .into(),
            ));
        }
        if self.lightest.as_ref().is_some_and(|l| !l.started) {
            self.start_light(cx)?;
            return Ok(Status::Running);
        }
        let Parameters {
            beta_interval,
            beta_max,
            ..
        } = self.parameters;
        let number = self.state.iterations + 1;
        // The state changes at the end only, so that it holds after a cancel as well.
        let mut beta = self.state.beta;
        if number.is_multiple_of(beta_interval) && beta < beta_max {
            beta *= 2.0;
        }
        let mut analysis = self.analyze(cx, beta)?;
        if !self.orbits.is_empty() {
            average(&self.orbits, &mut analysis.compliances[0].1)?;
            average(&self.orbits, &mut analysis.volume_change)?;
            if let Some((_, change)) = &mut analysis.movement {
                average(&self.orbits, change)?;
            }
            if let Some((_, change)) = &mut analysis.largest {
                average(&self.orbits, change)?;
            }
        }
        let formed = beta >= FORMED;
        let steady = analysis.largest.as_ref().map_or(0.0, |(largest, _)| largest.steady);
        let most = self.lightest.as_ref().map(|lightest| lightest.limit.most());
        let apart = most.is_some_and(|most| steady * self.state.finished > APART * most);
        let has = match &mut analysis.largest {
            Some((largest, _)) if formed => {
                let (finished, has) = self.follow_finished(cx, largest)?;
                self.state.finished = finished;
                largest.value = largest.steady * finished;
                has
            }
            largest => largest.as_ref().map(|(largest, _)| largest.value),
        };
        let change = self.update(cx, number, &mut analysis, apart)?;
        self.state.contact = analysis.contact;
        self.state.iterations = number;
        self.state.beta = beta;
        self.last = Some(Iteration {
            number,
            compliance: self.copies * analysis.compliances[0].0,
            output: analysis.movement.map(|(output, _)| self.copies * output),
            displacement: has.filter(|_| self.parameters.max_displacement.is_some()),
            stress: has.filter(|_| self.parameters.max_stress.is_some()),
            volume: analysis.volume,
            change,
            beta,
            solver_iterations: analysis.solver_iterations,
        });
        Ok(if self.converged() || number >= self.parameters.max_iterations {
            Status::Done
        } else {
            Status::Running
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::job::CancelWord;
    use crate::pool::Pool;
    use crate::problem::{Aim, Block, Condition, Contact, FaceSpring, Material, Turning, Zone};

    const PARAMETERS: Parameters = Parameters {
        volume_fraction: 0.5,
        penalty: 3.0,
        epsilon: 1e-6,
        filter_radius: 1.0,
        move_limit: 0.02,
        beta_interval: 50,
        beta_max: 128.0,
        max_iterations: 10,
        tolerance: 1e-5,
        max_compliance: None,
        max_displacement: None,
        max_stress: None,
        conservatism: None,
        bending_modes: false,
    };

    #[test]
    fn a_saved_design_must_fit_the_problem() {
        let grid = Grid {
            cells: [1; 3],
            size: [1.0; 3],
            origin: [0.0; 3],
        };
        let material = Material {
            young: 1.0,
            poisson: 0.0,
        };
        let mut problem = Problem::new(material, 1, 8).unwrap();
        problem.fixed[..3].fill(true);
        problem.load[23] = 1.0;
        let refusal = |design: &[f64], beta| {
            let from = State {
                design: design.to_vec(),
                iterations: 5,
                beta,
                contact: vec![],
                asymptotes: vec![],
                finished: 1.0,
            };
            Optimization::on_grid(&grid, problem.clone(), PARAMETERS, Some(from)).err()
        };
        let unfit = |design, beta| refusal(design, beta).unwrap().to_string().contains("saved design");
        assert_eq!(refusal(&[0.5], 2.0), None);
        assert!(unfit(&[], 2.0));
        assert!(unfit(&[0.5, 0.5], 2.0));
        assert!(unfit(&[1.5], 2.0));
        assert!(unfit(&[f64::NAN], 2.0));
        assert!(unfit(&[0.5], 0.0));

        let mut mechanism = problem.clone();
        mechanism.output = problem.load.clone();
        let refusal = |iterations, asymptotes: &[f64], max_compliance| {
            let from = State {
                design: vec![0.5],
                iterations,
                beta: 1.0,
                contact: vec![],
                asymptotes: asymptotes.to_vec(),
                finished: 1.0,
            };
            let parameters = Parameters {
                max_compliance,
                ..PARAMETERS
            };
            Optimization::on_grid(&grid, mechanism.clone(), parameters, Some(from))
                .err()
                .map_or(String::new(), |e| e.to_string())
        };
        assert_eq!(refusal(5, &[0.5, 0.5, 0.0, 1.0], Some(1.0)), "");
        assert_eq!(refusal(0, &[], Some(1.0)), "");
        assert!(refusal(5, &[], Some(1.0)).contains("saved design"));
        assert!(refusal(5, &[0.5, 0.5, f64::NAN, 1.0], Some(1.0)).contains("saved design"));
        assert!(refusal(0, &[], None).contains("needs a limit"));
    }

    /// Against differences, through projection, filter and pinned zones; the references have no zones.
    #[test]
    fn the_derivatives_hold_beside_zones() {
        check_derivatives(Part::Box, 3.0, [0.0; 3]);
    }

    #[test]
    fn the_derivatives_hold_with_cut_cells_and_springs() {
        check_derivatives(Part::Cut, 3.0, [0.0; 3]);
        check_derivatives(Part::Cut, 2.5, [0.0; 3]);
    }

    #[test]
    fn the_derivatives_hold_with_uncertain_directions() {
        check_derivatives(Part::Turning, 3.0, [0.0; 3]);
    }

    /// The stiffness of these springs follows the density on the face.
    #[test]
    fn the_derivatives_hold_with_springs_over_faces() {
        check_derivatives(Part::OnFace, 3.0, [0.0; 3]);
        check_derivatives(Part::OnFace, 2.5, [0.0; 3]);
    }

    #[test]
    fn the_derivatives_hold_with_contacts() {
        check_derivatives(Part::Touched, 3.0, [0.0; 3]);
    }

    /// The force is about as large as the others, so the derivative of the weight counts.
    #[test]
    fn the_derivatives_hold_with_weight() {
        for part in [Part::Box, Part::Turning, Part::Cut, Part::OnFace, Part::Touched] {
            check_derivatives(part, 3.0, [0.05, -0.2, 0.1]);
        }
    }

    #[derive(Clone, Copy, PartialEq)]
    enum Part {
        Box,
        /// A fixed load and two of uncertain direction.
        Turning,
        Cut,
        OnFace,
        Touched,
    }

    fn job(part: Part, penalty: f64, body_force: [f64; 3]) -> Optimization {
        let grid = Grid {
            cells: [8, 4, 3],
            size: [1.0; 3],
            origin: [0.0; 3],
        };
        let block = |min, max| vec![Block { min, max }];
        let material = Material {
            young: 100.0,
            poisson: 0.25,
        };
        let zone = |blocks, zone| Condition::Zone { blocks, zone };
        let conditions = [
            Condition::Fixed {
                blocks: block([0.0; 3], [0.0, 4.0, 3.0]),
                components: [true; 3],
            },
            Condition::Load {
                blocks: block([8.0, 0.0, 0.0], [8.0, 4.0, 3.0]),
                traction: [0.0, -1.0, 0.0],
            },
            zone(block([6.0, 0.0, 0.0], [8.0, 4.0, 3.0]), Zone::Solid),
            zone(block([2.0, 1.0, 0.0], [4.0, 3.0, 3.0]), Zone::Void),
        ];
        let mut problem = grid.problem(material, &conditions).unwrap();
        problem.body_force = body_force;
        let parameters = Parameters {
            penalty,
            max_compliance: Some(1.0),
            ..PARAMETERS
        };
        // The edge at the top in the middle, along x and y
        let mut output = vec![0.0; problem.load.len()];
        for node in (0..4).map(|k| 5 + 9 * (4 + 5 * k)) {
            output[3 * node..3 * node + 2].copy_from_slice(&[0.25, -0.1]);
        }
        if part == Part::Turning {
            let spread = |nodes: std::ops::Range<usize>| {
                let one = |node| if nodes.contains(&node) { 0.1 } else { 0.0 };
                (0..grid.node_count()).map(one).collect()
            };
            let around = Aim::Around { normal: 0, angle: 60.0 };
            problem.turning = vec![
                Turning {
                    spread: spread(150..170),
                    force: [0.0, 3.0, -4.0],
                    aim: Aim::Any,
                },
                Turning {
                    spread: spread(30..45),
                    force: [0.0, 6.0, 8.0],
                    aim: around,
                },
            ];
            let parameters = Parameters {
                max_compliance: None,
                conservatism: Some(0.6),
                ..parameters
            };
            return Optimization::on_grid(&grid, problem, parameters, None).unwrap();
        }
        problem.output = output;
        if part != Part::Box {
            if part == Part::Cut {
                problem.springs = problem.fixed.iter().map(|f| if *f { 7.0 } else { 0.0 }).collect();
            } else {
                // One value for each pair of corners of a cell, 0.3 into the cells beside the void zone and before it
                let pairs = (0..8).flat_map(|i| (i..8).map(move |j| (i, j)));
                let along = |c: usize| [0.7, 0.3][c & 1];
                let across = |same: bool| if same { 1.0 / 3.0 } else { 1.0 / 6.0 };
                let mut shape = [0.0; 36];
                for (entry, (i, j)) in shape.iter_mut().zip(pairs) {
                    *entry = along(i) * along(j) * across(i & 2 == j & 2) * across(i & 4 == j & 4);
                }
                let cells = (0..grid.cell_count()).filter(|cell| [0, 1, 4].contains(&(cell % 8)));
                let spring = |cell| FaceSpring {
                    cell,
                    shape,
                    stiffness: [f64::INFINITY, 100.0, 2.0],
                };
                problem.face_springs = cells.map(spring).collect();
                if part == Part::Touched {
                    let push = [0.0, 1.0, 0.0];
                    let touched = problem
                        .face_springs
                        .iter()
                        .map(|spring| Contact { spring: *spring, push });
                    problem.contacts = touched.collect();
                    problem.face_springs.truncate(9);
                }
            }
            problem.fixed.fill(false);
            // Two rows of cells along an edge are empty, those next to them are cut.
            let inside: Vec<[f32; 8]> = (0..grid.cell_count())
                .map(|cell| match (cell / 8 % 4, cell / 32) {
                    (0, 0 | 1) => [0.0; 8],
                    (0, _) | (1, 0) => std::array::from_fn(|q| ((cell + 3 * q) % 7) as f32 / 6.0),
                    _ => [1.0; 8],
                })
                .collect();
            problem.load.iter_mut().zip(0..).for_each(|(f, i)| {
                // Nodes of the empty rows alone
                let (j, k) = (i / 27 % 5, i / 135);
                *f = if j == 0 && k <= 1 { 0.0 } else { *f };
            });
            Optimization::on_cut_grid(&grid, &inside, problem, parameters, None).unwrap()
        } else {
            Optimization::on_grid(&grid, problem, parameters, None).unwrap()
        }
    }

    /// Without spread and without conservatism an uncertain direction changes nothing.
    #[test]
    fn a_direction_that_does_not_turn_is_a_fixed_load() {
        let (pool, cancel) = (Pool::new(), CancelWord::new());
        let cx = Context {
            pool: &pool,
            cancel: &cancel,
            id: 1,
        };
        let grid = Grid {
            cells: [6, 3, 2],
            size: [1.0; 3],
            origin: [0.0; 3],
        };
        let material = Material {
            young: 100.0,
            poisson: 0.25,
        };
        let held = Condition::Fixed {
            blocks: vec![Block {
                min: [0.0; 3],
                max: [0.0, 3.0, 2.0],
            }],
            components: [true; 3],
        };
        let mut problem = grid.problem(material, &[held]).unwrap();
        let force = [3.0, -4.0, 0.0];
        let spread: Vec<f64> = (0..grid.node_count())
            .map(|n| if n % 7 == 6 { 0.1 } else { 0.0 })
            .collect();
        problem.load[3 * 5 + 2] = 2.0;
        let mut load: Vec<f64> = spread.iter().flat_map(|s| force.map(|f| f * s)).collect();
        load.iter_mut().zip(&problem.load).for_each(|(to, f)| *to += f);
        let compliance = |problem: Problem, conservatism| {
            let parameters = Parameters {
                conservatism,
                ..PARAMETERS
            };
            let mut job = Optimization::on_grid(&grid, problem, parameters, None).unwrap();
            job.step(&cx).unwrap();
            assert!(job.load.iter().zip(&load).all(|(a, b)| (a - b).abs() < 1e-15));
            job.last().unwrap().compliance
        };
        let mut fixed = problem.clone();
        fixed.load = load.clone();
        let expected = compliance(fixed, None);
        for conservatism in [0.0, 1.0] {
            problem.turning = vec![Turning {
                spread: spread.clone(),
                force,
                aim: Aim::Around { normal: 2, angle: 0.0 },
            }];
            let found = compliance(problem.clone(), Some(conservatism));
            assert!((found / expected - 1.0).abs() < 1e-9, "{found} {expected}");
        }
    }

    #[test]
    fn a_contact_that_never_settles_is_refused() {
        let mut job = job(Part::Touched, 3.0, [0.0; 3]);
        let (pool, cancel) = (Pool::new(), CancelWord::new());
        let cx = Context {
            pool: &pool,
            cancel: &cancel,
            id: 1,
        };
        job.find_physical(&cx, 1.0).unwrap();
        job.search.as_mut().unwrap().rounds = MOST_ROUNDS - 1;
        let message = job.step(&cx).unwrap_err().to_string();
        assert!(message.contains("still changes after 20 rounds"), "{message}");
    }

    fn check_derivatives(part: Part, penalty: f64, body_force: [f64; 3]) {
        let mut job = job(part, penalty, body_force);
        let (pool, cancel) = (Pool::new(), CancelWord::new());
        let cx = Context {
            pool: &pool,
            cancel: &cancel,
            id: 1,
        };
        if matches!(part, Part::OnFace | Part::Touched) {
            for (cell, x) in job.state.design.iter_mut().enumerate().filter(|(_, x)| **x == 0.5) {
                *x = 0.3 + 0.4 * (cell * 31 % 17) as f64 / 16.0;
            }
        }
        let some: Vec<bool> = (0..job.search.as_ref().map_or(0, |s| s.holds.len()))
            .map(|i| i % 3 == 0)
            .collect();
        job.on.set_contact(&some);
        let start = job.state.design.clone();
        let direction: Vec<f64> = (0..start.len()).map(|i| (i * 7919 % 101) as f64 / 101.0).collect();
        let slope = |change: &[f64]| change.iter().zip(&direction).map(|(a, b)| a * b).sum::<f64>();
        let at = job.analyze(&cx, 4.0).unwrap();
        let mut moved = |step: f64| {
            job.state.design = start.iter().zip(&direction).map(|(x, d)| x + step * d).collect();
            let result = job.analyze(&cx, 4.0).unwrap();
            (result.compliances[0].0, result.volume, result.movement.map(|m| m.0))
        };
        let (more, less) = (moved(1e-4), moved(-1e-4));
        let mut all = vec![
            (slope(&at.compliances[0].1), more.0, less.0),
            (slope(&at.volume_change), more.1, less.1),
        ];
        if let (Some((_, change)), Some(more), Some(less)) = (at.movement, more.2, less.2) {
            all.push((slope(&change), more, less));
        }
        for (slope, more, less) in all {
            let difference = (more - less) / 2e-4;
            assert!((slope / difference - 1.0).abs() < 1e-5, "{slope} {difference}");
        }
    }

    #[test]
    fn bending_modes_are_refused_for_cubes() {
        let grid = Grid {
            cells: [2, 1, 1],
            size: [1.0; 3],
            origin: [0.0; 3],
        };
        let material = Material {
            young: 1.0,
            poisson: 0.3,
        };
        let refusal = |bending_modes| {
            let mut problem = Problem::new(material, 2, grid.node_count()).unwrap();
            problem.fixed[..3].fill(true);
            problem.load[5] = 1.0;
            let parameters = Parameters {
                bending_modes,
                ..PARAMETERS
            };
            Optimization::on_grid(&grid, problem, parameters, None)
                .err()
                .map(|e| e.to_string())
        };
        assert_eq!(refusal(false), None);
        assert!(refusal(true).unwrap().contains("not for cubes"));
    }

    #[test]
    fn solid_zones_above_the_target_volume_are_refused() {
        // 3 of 10 cells are solid; a target one rounding error below 0.3 counts as equal.
        let start = |size: f64, volume_fraction: f64| {
            let grid = Grid {
                cells: [10, 1, 1],
                size: [size; 3],
                origin: [0.0; 3],
            };
            let material = Material {
                young: 1.0,
                poisson: 0.0,
            };
            let mut problem = Problem::new(material, 10, grid.node_count()).unwrap();
            problem.fixed[..3].fill(true);
            problem.load[5] = 1.0;
            problem.zones[7..].fill(Zone::Solid);
            problem.zones[0] = Zone::Void;
            let parameters = Parameters {
                volume_fraction,
                ..PARAMETERS
            };
            Optimization::on_grid(&grid, problem, parameters, None)
                .err()
                .map(|e| e.to_string())
        };
        for size in [1e-3, 1.0, 1e3] {
            assert_eq!(
                (start(size, 0.3), start(size, 0.3 * (1.0 - 1e-15)), start(size, 0.31)),
                (None, None, None)
            );
            let refusal = start(size, 0.299).unwrap();
            assert!(refusal.contains("30.00 %") && refusal.contains("29.90 %"), "{refusal}");
        }
    }
}
