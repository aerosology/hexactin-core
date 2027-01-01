//! An optimization of a part from its surface and conditions to the densities of its grid, in short steps.

mod refined;

use crate::place::Solved;
use crate::place::{
    Acts, Effect, FaceCondition, Held, Placed, Sampling, coarser, half_alone, images, place, place_on_mesh, symmetry,
    symmetry_of_box,
};
use crate::scan::bad;
use crate::vector::{Vec3, bounds};
use crate::{Surface, Volume};
use std::borrow::Cow;
use std::ops::{Deref, DerefMut};
use topo_core::accelerator::Accelerator;
use topo_core::discretization::{Grid, Mesh};
use topo_core::job::{Context, Job, JobError, Status, try_collect, try_vec};
use topo_core::mesh::Folded;
use topo_core::opt::{Kept, Near, Optimization, Remains, Solid, State};
use topo_core::problem::{Material, Parameters, Problem};
use topo_core::symmetry::{Loads, Symmetry, Turn};

/// So far, in cells, the middle of a grid may be from that of the part it halves.
const OFF_MIDDLE: f64 = 1e-3;

/// What [`place`] takes, or with a mesh [`place_on_mesh`].
pub struct PartInGrid {
    pub surface: Surface,
    /// Its own mesh, to compute on instead of the grid, which then only shows the density.
    pub volume: Option<Volume>,
    pub grid: Grid,
    pub material: Material,
    pub conditions: Vec<FaceCondition>,
    /// Several loads, each of the forces with these numbers, counted from 0. Empty: one of all forces.
    pub together: Vec<Vec<usize>>,
    /// As [`Problem::weights`]
    pub weights: Vec<f64>,
    /// As [`Problem::worst`]
    pub worst: bool,
    pub chosen: Vec<Turn>,
    /// A mirroring of them may keep some loads and reverse others, and still only a share is computed.
    pub mirror_each: bool,
    /// Only the half with the smaller coordinates along these axes, for itself: see [`Symmetry::moving`]. Not with a mesh
    /// or a `chosen` symmetry.
    pub half: [Option<Loads>; 3],
}

#[derive(Clone, Copy)]
pub struct Coarse {
    /// With large cubes; fewer if they converge there
    pub iterations: usize,
    /// After these iterations only the cubes up to so far from the material are computed, in the unit of the part. They move along with it: see
    /// [`RENEWED`]. At least the radius of the filter.
    pub near: Option<f64>,
}

/// After every so many iterations it is determined anew which cubes are near the material.
const RENEWED: usize = 10;
/// The small cubes near the material start with at most this β, as a design with a larger one hardly moves any more: in trials the part got
/// 2 % heavier.
const SOFT: f64 = 2.0;

pub struct Start {
    pub parameters: Parameters,
    pub from: Option<State>,
    /// Whether the run does [`Optimization::keep_best`], with the `kept` design of the one that it goes on from. Designs of cubes twice as
    /// large are not kept.
    pub keeps_best: bool,
    pub kept: Option<Kept>,
    /// Starts with cubes twice as large. If the part, its conditions or the solver do not get along with these, the run goes on with the cubes
    /// of the grid. Needs a grid from [`plan`](crate::place::plan) for it.
    pub coarse: Option<Coarse>,
    /// For [`Optimization::evaluate`] instead of a run: the stress can then be asked for as well.
    pub for_evaluation: bool,
}

impl Start {
    /// So far around supports and loads the stress may be higher: one radius of the filter.
    fn spared(&self) -> Option<f64> {
        let Parameters {
            max_stress,
            filter_radius,
            ..
        } = self.parameters;
        (self.for_evaluation || max_stress.is_some()).then_some(filter_radius)
    }

    fn take_half(&mut self, conditions: &[FaceCondition], grid: &Grid, symmetry: &Symmetry) -> Result<(), JobError> {
        let cells = [grid.cell_count(), symmetry.computed(grid.cells).iter().product()];
        self.take_share(conditions, cells, |cell| symmetry.computed_cell(grid.cells, cell).0)
    }

    /// Whether the whole is computed in spite of a symmetry. An optimizer outside that is made for version 1.5 or older has designs of the
    /// whole with forces of uncertain direction.
    fn needs_whole(&self, conditions: &[FaceCondition]) -> bool {
        self.for_evaluation && conditions.iter().any(is_turning)
    }

    /// Up to version 1.5 a symmetric part with forces of uncertain direction was computed as a whole. A design saved from there becomes that
    /// of the share: `of_cell` gives for each of the `whole` cells the computed one that stands for it.
    fn take_share(
        &mut self,
        conditions: &[FaceCondition],
        [whole, computed]: [usize; 2],
        of_cell: impl Fn(usize) -> usize,
    ) -> Result<(), JobError> {
        let Some(State { design, asymptotes, .. }) = &mut self.from else {
            return Ok(());
        };
        let differs = design.len() != whole || !asymptotes.len().is_multiple_of(whole);
        if differs || whole == computed || !conditions.iter().any(is_turning) {
            return Ok(());
        }
        for values in [design, asymptotes] {
            let mut share = try_vec(0.0, values.len() / whole * computed)?;
            for (share, values) in share.chunks_exact_mut(computed).zip(values.chunks_exact(whole)) {
                for (cell, x) in values.iter().enumerate() {
                    share[of_cell(cell)] += x * computed as f64 / whole as f64;
                }
            }
            *values = share;
        }
        Ok(())
    }
}

/// A part takes two steps before its first iteration, so that a cancel works in between. Each stage frees the one
/// before.
pub enum Stage {
    Part(PartInGrid, Start),
    Placed(Grid, Placed, Symmetry, Start),
    PlacedOnMesh(Box<OnMesh>, Start),
    Running(Box<Run>),
    /// A step to the next stage ended with an error.
    Failed,
}

pub struct OnMesh {
    surface: Surface,
    volume: Volume,
    grid: Grid,
    problem: Problem,
    acts: Acts,
    /// With a symmetry
    folded: Option<Folded>,
}

/// Where the values of the nodes are shown.
enum View {
    Nodes,
    /// On a grid for a free mesh, of which only a share may be computed
    Sampled(Box<Sampling>, Option<Folded>),
    /// On the whole grid, of which only a share is computed
    Unfolded(Grid, Symmetry),
    /// On the grid with cubes half as large as those of the `coarse` one
    Refined {
        coarse: Grid,
        view: Box<View>,
    },
}

impl View {
    fn of(grid: &Grid, symmetry: &Symmetry) -> Self {
        if symmetry.is_halved() && !symmetry.is_share_alone() {
            Self::Unfolded(*grid, symmetry.clone())
        } else {
            Self::Nodes
        }
    }

    /// One value per node, or the three of a displacement under this `load`
    fn read<const N: usize>(&self, values: &[[f64; N]], load: usize, shown: &mut [[f32; N]]) -> Result<(), JobError> {
        match self {
            Self::Nodes => single(values.as_flattened(), shown.as_flattened_mut()),
            Self::Sampled(sampling, None) => sampling.read(values, shown),
            Self::Sampled(sampling, Some(folded)) => sampling.read(&folded.unfold(values, load)?, shown),
            Self::Unfolded(grid, symmetry) => {
                let mirrored = |value: [f64; N], axis: usize| match value.as_slice() {
                    [x, y, z] => {
                        let image = symmetry.displacement([*x, *y, *z], axis, load);
                        std::array::from_fn(|c| image[c])
                    }
                    _ => value,
                };
                for (to, value) in shown.iter_mut().zip(symmetry.unfold(grid, values, mirrored)) {
                    *to = value.map(|x| x as f32);
                }
            }
            Self::Refined { coarse, view } => {
                let mut there = try_vec([0.0; N], coarse.node_count())?;
                view.read(values, load, &mut there)?;
                refined::nodes(coarse.cells, &there, shown);
            }
        }
        Ok(())
    }
}

/// The solid part of which only a share may be computed, by the numbers of the whole grid or mesh
struct Shared<'a> {
    view: &'a View,
    solid: &'a Solid,
    /// It comes from this one.
    load: usize,
}

impl Solved for Shared<'_> {
    fn density(&self, node: usize) -> f64 {
        let density = &self.solid.density;
        match self.view {
            View::Sampled(_, Some(folded)) => folded.density_at(density, node),
            View::Unfolded(grid, symmetry) => density[symmetry.computed_node(grid.cells, node).0],
            _ => density[node],
        }
    }

    fn displacement(&self, node: usize) -> Vec3 {
        let u = self.solid.displacement.as_chunks::<3>().0;
        match self.view {
            View::Sampled(_, Some(folded)) => folded.displacement_at(u, node, self.load),
            View::Unfolded(grid, symmetry) => {
                let (own, beyond) = symmetry.computed_node(grid.cells, node);
                let mirrored = |u, axis| symmetry.displacement(u, axis, self.load);
                (0..3).filter(|d| beyond[*d]).fold(u[own], mirrored)
            }
            _ => u[node],
        }
    }

    fn answer(&self, node: usize) -> Vec3 {
        let answer = self.solid.answer.as_chunks::<3>().0;
        match self.view {
            View::Sampled(_, Some(folded)) => folded.answer_at(answer, node, self.load),
            _ => answer[node],
        }
    }

    fn cell(&self, cell: usize) -> (usize, bool) {
        match self.view {
            View::Sampled(_, Some(folded)) => folded.computed_cell(cell),
            View::Unfolded(grid, symmetry) => {
                let (own, beyond) = symmetry.computed_cell(grid.cells, cell);
                (own, !beyond.contains(&true))
            }
            _ => (cell, true),
        }
    }
}

/// Lets the stress be higher up to `reach` away from supports and loads, see [`Problem::spared`]. `None` where nobody asks for it.
fn spare(
    problem: &mut Problem,
    surface: &Surface,
    volume: Option<&Volume>,
    grid: &Grid,
    conditions: &[FaceCondition],
    reach: Option<f64>,
    cx: &Context<'_>,
) -> Result<(), JobError> {
    let Some(reach) = reach else {
        return Ok(());
    };
    let held = Held::new(surface, conditions, cx)?;
    problem.spared = match volume {
        Some(volume) => held.near(&volume.mesh.points, reach, cx)?,
        None => held.near_nodes(grid, reach, cx)?,
    };
    Ok(())
}

fn is_turning(condition: &FaceCondition) -> bool {
    match condition {
        FaceCondition::Within { condition, .. } => is_turning(condition),
        FaceCondition::Force { aim, .. } => aim.is_some(),
        _ => false,
    }
}

fn single(from: &[f64], to: &mut [f32]) {
    to.iter_mut().zip(from).for_each(|(to, x)| *to = *x as f32);
}

impl Stage {
    /// For a box of cubes without a part.
    pub fn of_box(
        grid: &Grid,
        problem: Problem,
        chosen: &[Turn],
        parameters: Parameters,
        from: Option<State>,
    ) -> Result<Self, JobError> {
        let symmetry = symmetry_of_box(grid, &problem, chosen)?;
        let job = Optimization::on_symmetric_grid(grid, None, problem, &symmetry, parameters, from)?;
        Ok(Self::running(job, View::of(grid, &symmetry), None))
    }

    fn running(job: Optimization, view: View, acts: Option<Acts>) -> Self {
        Self::Running(Box::new(Run {
            job: Current(Some(job)),
            view,
            acts,
            finer: None,
            around: None,
        }))
    }

    pub fn next(self, cx: &Context<'_>) -> Result<Self, JobError> {
        cx.check_cancelled()?;
        match self {
            Self::Part(part, mut start) => {
                let part = match start.coarse.take() {
                    Some(coarse) => match Run::coarse(part, &mut start, coarse, cx)? {
                        Ok(run) => return Ok(Self::Running(Box::new(run))),
                        Err(part) => match coarse.near {
                            Some(reach) => {
                                let run = Run::around(part, start, coarse.iterations, reach, cx)?;
                                return Ok(Self::Running(Box::new(run)));
                            }
                            None => part,
                        },
                    },
                    None => part,
                };
                let PartInGrid {
                    surface,
                    volume,
                    grid,
                    material,
                    conditions,
                    together,
                    weights,
                    worst,
                    chosen,
                    mirror_each,
                    half,
                } = part;
                let is_half = half.iter().any(Option::is_some);
                if is_half && (volume.is_some() || !chosen.is_empty()) {
                    return bad("half of a part cannot be placed on a mesh or with a symmetry");
                }
                if let Some(volume) = volume {
                    let folded = if chosen.is_empty() {
                        None
                    } else {
                        let mut images = images(&surface, &conditions, &together, &chosen, mirror_each, cx)?;
                        if start.needs_whole(&conditions) {
                            images.iter_mut().flatten().for_each(|image| image.loads = None);
                        }
                        Some(Folded::by_load(&volume.mesh, &images, cx)?)
                    };
                    if let Some(folded) = &folded {
                        let whole = volume.mesh.kinds.len();
                        let cells = [whole, whole / folded.copies()];
                        start.take_share(&conditions, cells, |cell| folded.computed_cell(cell).0)?;
                    }
                    let (mut problem, mut acts) =
                        place_on_mesh(&surface, &volume, material, &conditions, folded.as_ref(), false, cx)?;
                    acts.split(&mut problem, &together, &weights, worst)?;
                    spare(
                        &mut problem,
                        &surface,
                        Some(&volume),
                        &grid,
                        &conditions,
                        start.spared(),
                        cx,
                    )?;
                    let on_mesh = OnMesh {
                        surface,
                        volume,
                        grid,
                        problem,
                        acts,
                        folded,
                    };
                    return Ok(Self::PlacedOnMesh(Box::new(on_mesh), start));
                }
                let symmetry = if is_half {
                    let (low, high) = bounds(&surface.points);
                    let is_off = |d: usize| {
                        let ends = 2.0 * grid.origin[d] + grid.cells[d] as f64 * grid.size[d];
                        (ends - low[d] - high[d]).abs() > OFF_MIDDLE * grid.size[d]
                    };
                    if (0..3).any(|d| half[d].is_some() && is_off(d)) {
                        return bad("the middle of the grid is not that of the part");
                    }
                    half_alone(&surface, &conditions, &together, half, cx)?
                } else {
                    let symmetry = symmetry(&surface, &conditions, &together, &chosen, mirror_each, cx)?;
                    if start.needs_whole(&conditions) {
                        Symmetry::new(&chosen, [false; 3])
                    } else {
                        start.take_half(&conditions, &grid, &symmetry)?;
                        symmetry
                    }
                };
                let mut placed = place(&surface, &grid, material, &conditions, Some(&symmetry), cx)?
                    .split(&together, &weights, worst)?;
                spare(
                    &mut placed.problem,
                    &surface,
                    None,
                    &grid,
                    &conditions,
                    start.spared(),
                    cx,
                )?;
                Ok(Self::Placed(grid, placed, symmetry, start))
            }
            Self::Placed(grid, placed, symmetry, start) => {
                let Placed { inside, problem, acts } = placed;
                let Start {
                    parameters,
                    from,
                    keeps_best,
                    kept,
                    ..
                } = start;
                let mut job =
                    Optimization::on_symmetric_grid(&grid, Some(inside), problem, &symmetry, parameters, from)?;
                if keeps_best {
                    job.keep_best(kept)?;
                }
                let acts = acts.mirrored(&grid, &symmetry)?;
                Ok(Self::running(job, View::of(&grid, &symmetry), Some(acts)))
            }
            Self::PlacedOnMesh(on_mesh, start) => {
                let Start {
                    parameters,
                    from,
                    keeps_best,
                    kept,
                    ..
                } = start;
                let OnMesh {
                    surface,
                    volume,
                    grid,
                    problem,
                    acts,
                    mut folded,
                } = *on_mesh;
                let mut job = match &mut folded {
                    Some(folded) => {
                        let job = Optimization::on_folded_mesh(&volume.mesh, folded, problem, parameters, from)?;
                        folded.mesh = Mesh::default(); // the job has its own
                        job
                    }
                    None => Optimization::on_mesh(&volume.mesh, problem, parameters, from)?,
                };
                if keeps_best {
                    job.keep_best(kept)?;
                }
                cx.check_cancelled()?;
                let sampling = Sampling::new(&surface, volume, &grid, cx)?;
                Ok(Self::running(
                    job,
                    View::Sampled(Box::new(sampling), folded),
                    Some(acts),
                ))
            }
            Self::Running(..) => Ok(self),
            Self::Failed => Err(JobError::BadInput("this run has failed before".into())),
        }
    }
}

/// Without one only while other cells take over, and after an error in that.
struct Current(Option<Optimization>);

impl Current {
    fn take(&mut self) -> Result<Remains, JobError> {
        let job = self.0.take();
        job.map(Optimization::into_state)
            .ok_or_else(|| JobError::BadInput("this run has failed before".into()))
    }
}

impl Deref for Current {
    type Target = Optimization;

    fn deref(&self) -> &Optimization {
        self.0.as_ref().expect("a run is over after an error")
    }
}

impl DerefMut for Current {
    fn deref_mut(&mut self) -> &mut Optimization {
        self.0.as_mut().expect("a run is over after an error")
    }
}

/// A run from its first iteration on, seen as one on the cells and nodes that the page knows.
pub struct Run {
    job: Current,
    view: View,
    /// `None` for a box
    acts: Option<Acts>,
    /// While the cubes are twice as large
    finer: Option<Finer>,
    /// For a run that computes only what is near the material, once the cubes are small
    around: Option<Around>,
}

struct Finer {
    small: Small,
    /// With the large cubes
    iterations: usize,
    /// The large cubes that are computed, along x, y and z
    computed: [usize; 3],
    near: Option<f64>,
}

struct Around {
    small: Small,
    reach: f64,
    /// Before these everything is computed.
    from: usize,
    /// The number of iterations after which it was determined last what is near
    renewed: Option<usize>,
}

/// What it takes to place the small cubes, more than once
struct Small {
    part: PartInGrid,
    symmetry: Symmetry,
    /// Of the whole run
    parameters: Parameters,
    keeps_best: bool,
}

impl Small {
    fn place(&self, cx: &Context<'_>) -> Result<Placed, JobError> {
        let Self {
            part,
            symmetry,
            parameters,
            ..
        } = self;
        let mut placed = place(
            &part.surface,
            &part.grid,
            part.material,
            &part.conditions,
            Some(symmetry),
            cx,
        )?
        .split(&part.together, &part.weights, part.worst)?;
        spare(
            &mut placed.problem,
            &part.surface,
            None,
            &part.grid,
            &part.conditions,
            parameters.max_stress.map(|_| parameters.filter_radius),
            cx,
        )?;
        Ok(placed)
    }

    fn start(
        &self,
        Placed { inside, problem, acts }: Placed,
        from: Option<State>,
        near: Option<Near>,
        kept: Option<Kept>,
    ) -> Result<(Optimization, Acts), JobError> {
        let Self {
            part,
            symmetry,
            parameters,
            keeps_best,
        } = self;
        let mut job = match near {
            Some(near) => Optimization::near_material(&part.grid, inside, problem, symmetry, *parameters, from, near)?,
            None => Optimization::on_symmetric_grid(&part.grid, Some(inside), problem, symmetry, *parameters, from)?,
        };
        if *keeps_best {
            job.keep_best(kept)?;
        }
        Ok((job, acts.mirrored(&part.grid, symmetry)?))
    }
}

impl Run {
    /// Gives the part back if the run has to begin with the cubes of its grid.
    fn coarse(
        part: PartInGrid,
        start: &mut Start,
        Coarse { iterations, near }: Coarse,
        cx: &Context<'_>,
    ) -> Result<Result<Self, PartInGrid>, JobError> {
        let Start {
            parameters, keeps_best, ..
        } = *start;
        if part.volume.is_some() {
            return bad("only a part in a grid of cubes can start with larger ones");
        }
        // Otherwise `keep_best` refuses this only after the large cubes.
        if keeps_best && parameters.max_displacement.or(parameters.max_stress).is_none() {
            return bad("only a run with a limited displacement or stress can keep its best design");
        }
        if !(1..parameters.max_iterations).contains(&iterations) {
            return bad(format!(
                "the start with larger cubes must take at least one iteration and leave at least one of the {}, not take {iterations}",
                parameters.max_iterations
            ));
        }
        if let Some(reach) = near
            && !(reach.is_finite() && reach >= parameters.filter_radius)
        {
            return bad(format!(
                "what is computed near the material must reach at least as far as the filter radius {}, not {reach}",
                parameters.filter_radius
            ));
        }
        let Some(coarse) = coarser(&part.grid, &part.chosen) else {
            return bad("the grid cannot be divided into cubes twice as large: it has to be planned for it");
        };
        let symmetry = symmetry(
            &part.surface,
            &part.conditions,
            &part.together,
            &part.chosen,
            part.mirror_each,
            cx,
        )?;
        let computed = symmetry.computed(coarse.cells);
        start.take_half(&part.conditions, &part.grid, &symmetry)?;
        let from = match &start.from {
            // A design of the large cubes after all their iterations still tells where the material is.
            Some(state) if near.is_none() && state.iterations >= iterations => return Ok(Err(part)),
            Some(state) => match coarser_state(computed, state)? {
                Some(state) => Some(state),
                None => return Ok(Err(part)),
            },
            None => None,
        };
        let job = place(
            &part.surface,
            &coarse,
            part.material,
            &part.conditions,
            Some(&symmetry),
            cx,
        )
        .and_then(|placed| {
            let mut placed = placed.split(&part.together, &part.weights, part.worst)?;
            spare(
                &mut placed.problem,
                &part.surface,
                None,
                &coarse,
                &part.conditions,
                start.spared(),
                cx,
            )?;
            Optimization::on_symmetric_grid(
                &coarse,
                Some(placed.inside),
                placed.problem,
                &symmetry,
                parameters,
                from,
            )
            .map(|job| (job, placed.acts))
        });
        let (job, acts) = match job {
            Err(JobError::BadInput(_)) => return Ok(Err(part)),
            job => job?,
        };
        let view = Box::new(View::of(&coarse, &symmetry));
        Ok(Ok(Self {
            job: Current(Some(job)),
            view: View::Refined { coarse, view },
            acts: Some(acts.mirrored(&coarse, &symmetry)?),
            finer: Some(Finer {
                small: Small {
                    part,
                    symmetry,
                    parameters,
                    keeps_best,
                },
                iterations,
                computed,
                near,
            }),
            around: None,
        }))
    }

    /// With small cubes from the start: the run goes on from one that had them already, or cannot have large ones.
    fn around(part: PartInGrid, mut start: Start, from: usize, reach: f64, cx: &Context<'_>) -> Result<Self, JobError> {
        let symmetry = symmetry(
            &part.surface,
            &part.conditions,
            &part.together,
            &part.chosen,
            part.mirror_each,
            cx,
        )?;
        start.take_half(&part.conditions, &part.grid, &symmetry)?;
        let Start {
            parameters,
            from: state,
            keeps_best,
            kept,
            ..
        } = start;
        let small = Small {
            part,
            symmetry,
            parameters,
            keeps_best,
        };
        let (job, acts) = small.start(small.place(cx)?, state, Some(Near::Design), kept)?;
        Ok(Self {
            job: Current(Some(job)),
            view: View::of(&small.part.grid, &small.symmetry),
            acts: Some(acts),
            finer: None,
            around: Some(Around {
                small,
                reach,
                from,
                renewed: None,
            }),
        })
    }

    /// As [`Optimization::step`]. The first iteration with the small cubes is in one step with the change to them.
    pub fn step(&mut self, cx: &Context<'_>) -> Result<Status, JobError> {
        if let Some(finer) = &self.finer {
            let most = finer.small.parameters.max_iterations;
            let ended = |job: &Optimization| job.state().iterations >= most;
            let done = self.job.converged() || self.job.state().iterations >= finer.iterations;
            if !done || ended(&self.job) {
                match self.job.step(cx) {
                    Ok(Status::Done) if !ended(&self.job) => return Ok(Status::Running),
                    Err(JobError::BadInput(_) | JobError::NotConverged { .. }) => {}
                    status => return status,
                }
            }
            self.refine(cx)?;
        }
        let State { iterations, .. } = *self.job.state();
        let Some(around) = &self.around else {
            return self.job.step(cx);
        };
        let goes_on = iterations < around.small.parameters.max_iterations;
        let is_due = iterations >= around.from && iterations.is_multiple_of(RENEWED);
        if goes_on && is_due && around.renewed != Some(iterations) {
            self.renew(cx)?;
        }
        self.job.step(cx)
    }

    /// From the large cubes to the small ones
    fn refine(&mut self, cx: &Context<'_>) -> Result<(), JobError> {
        let Some(Finer {
            small, computed, near, ..
        }) = &self.finer
        else {
            return Ok(());
        };
        let near = match near {
            Some(reach) => {
                let physical = self.job.densities(cx)?;
                let physical = try_collect(physical.iter().map(|x| [*x as f32]))?;
                let mut there = try_vec([0.0; 1], refined::node_count(*computed))?;
                refined::nodes(*computed, &physical, &mut there);
                Some(Near::Material {
                    physical: try_collect(there.into_iter().map(|[x]| x))?,
                    reach: *reach,
                })
            }
            None => None,
        };
        let from = self.job.state();
        let mut state = State {
            design: self.per_cell(&from.design)?.into_owned(),
            iterations: from.iterations,
            beta: from.beta,
            contact: vec![],
            asymptotes: self.per_cell(&from.asymptotes)?.into_owned(),
            finished: from.finished,
        };
        if near.is_some() {
            state.begin_again(SOFT)?;
        }
        let placed = small.place(cx)?;
        let (.., accelerator) = self.job.take()?;
        let (job, acts) = small.start(placed, Some(state), near, None)?;
        self.view = View::of(&small.part.grid, &small.symmetry);
        self.put(job, acts, accelerator);
        let iterations = self.job.state().iterations;
        self.around = self.finer.take().and_then(|Finer { small, near, .. }| {
            Some(Around {
                small,
                reach: near?,
                from: iterations,
                renewed: Some(iterations),
            })
        });
        Ok(())
    }

    /// Determines anew which cells are near the material.
    fn renew(&mut self, cx: &Context<'_>) -> Result<(), JobError> {
        let Some(Around {
            small, reach, renewed, ..
        }) = &mut self.around
        else {
            return Ok(());
        };
        let near = Near::Material {
            physical: try_collect(self.job.densities(cx)?.iter().map(|x| *x as f32))?,
            reach: *reach,
        };
        let placed = small.place(cx)?;
        // Two solvers at a time would take twice the memory.
        let (state, kept, accelerator) = self.job.take()?;
        *renewed = Some(state.iterations);
        let (job, acts) = small.start(placed, Some(state), Some(near), kept)?;
        self.put(job, acts, accelerator);
        Ok(())
    }

    fn put(&mut self, mut job: Optimization, acts: Acts, accelerator: Option<Box<dyn Accelerator>>) {
        if let Some(accelerator) = accelerator {
            job.accelerate(accelerator);
        }
        self.acts = Some(acts);
        self.job = Current(Some(job));
    }

    /// As [`Optimization::accelerate`]. The small cubes take the graphics card over from the large ones.
    pub fn accelerate(&mut self, accelerator: Box<dyn Accelerator>) {
        self.job.accelerate(accelerator);
    }

    /// With the numbering of the cubes that are computed now.
    pub fn job(&self) -> &Optimization {
        &self.job
    }

    /// With the numbering of the cubes that are computed now.
    pub fn job_mut(&mut self) -> &mut Optimization {
        &mut self.job
    }

    /// What each condition of a part does to `solid`, which comes from [`Optimization::solid`] for this
    /// `level` and `load`. For a box there are none.
    pub fn effects(&self, solid: &Solid, level: f64, load: usize) -> Result<Vec<Effect>, JobError> {
        let view = match &self.view {
            View::Refined { view, .. } => view,
            view => view,
        };
        let on = Shared { view, solid, load };
        let contact = self.job.contact(load);
        self.acts
            .as_ref()
            .map_or(Ok(vec![]), |acts| acts.effects(&on, level, contact, load))
    }

    /// A run that ended at its limit goes on with the next step.
    pub fn set_max_iterations(&mut self, iterations: usize) {
        let finer = self.finer.iter_mut().map(|finer| &mut finer.small);
        let around = self.around.iter_mut().map(|around| &mut around.small);
        for small in finer.chain(around) {
            small.parameters.max_iterations = iterations;
        }
        self.job.set_max_iterations(iterations);
    }

    pub fn converged(&self) -> bool {
        self.finer.is_none() && self.job.converged()
    }

    /// An array of the [`State`] with a value per cell, for the cells of the grid that the run ends with.
    pub fn per_cell<'a>(&self, values: &'a [f64]) -> Result<Cow<'a, [f64]>, JobError> {
        Ok(match &self.finer {
            Some(finer) => Cow::Owned(refined::cells(finer.computed, values)?),
            None => Cow::Borrowed(values),
        })
    }

    /// Of the [`State`]. Empty for large cubes: which contacts hold has to be found again for the small ones.
    pub fn contact(&self) -> &[bool] {
        match &self.finer {
            Some(_) => &[],
            None => &self.job.state().contact,
        }
    }

    /// Where the values are shown.
    pub fn nodes(&self) -> usize {
        match &self.view {
            View::Nodes => self.job.physical().len(),
            View::Sampled(sampling, _) => sampling.len(),
            View::Unfolded(grid, _) => grid.node_count(),
            View::Refined { coarse, .. } => refined::node_count(coarse.cells),
        }
    }

    /// At all nodes of a free mesh, also where only a share of it is computed, from one value each or the three of a
    /// displacement under this `load` at those that are. `None` on a grid.
    pub fn on_mesh<const N: usize>(&self, computed: &[[f64; N]], load: usize) -> Result<Option<Vec<f32>>, JobError> {
        let View::Sampled(_, folded) = &self.view else {
            return Ok(None);
        };
        let whole = folded.as_ref().map(|f| f.unfold(computed, load)).transpose()?;
        let all = whole.as_ref().map_or(computed, |w| w).as_flattened();
        let mut values = try_vec(0.0, all.len())?;
        single(all, &mut values);
        Ok(Some(values))
    }

    /// Of the nodes that are computed, one value each or the three of a displacement under this `load`.
    pub fn read<const N: usize>(
        &self,
        values: &[[f64; N]],
        load: usize,
        shown: &mut [[f32; N]],
    ) -> Result<(), JobError> {
        self.view.read(values, load, shown)
    }
}

/// For cubes twice as large, of which so many are computed. `None` if the design comes from the small ones.
fn coarser_state(computed: [usize; 3], state: &State) -> Result<Option<State>, JobError> {
    let design = refined::cells_back(computed, &state.design)?;
    let asymptotes = refined::cells_back(computed, &state.asymptotes)?;
    Ok(design.zip(asymptotes).map(|(design, asymptotes)| State {
        design,
        iterations: state.iterations,
        beta: state.beta,
        contact: vec![],
        asymptotes,
        finished: state.finished,
    }))
}
