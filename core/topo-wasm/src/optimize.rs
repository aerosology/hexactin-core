use crate::arrays::{Float32Array, Float64Array, float32, float64};
use crate::graphics::Graphics;
use crate::part::{PartProblem, chosen_turns, symmetry_numbers};
use crate::{Failure, bad, context, grid, triple};
use js_sys::Function;
use topo_core::discretization::Grid;
use topo_core::job::{Status, try_vec};
use topo_core::opt::{Iteration, Kept, State, Stress};
use topo_core::problem::{Block, Condition, Material, Parameters, Zone};
use topo_core::symmetry::Turn;
use topo_geom::place::{Effect, symmetries_of_box};
use topo_geom::run::{Coarse, Run, Stage, Start};
use wasm_bindgen::prelude::*;

/// Six numbers per block: the smallest x, y and z, then the largest.
fn blocks(values: &[f64]) -> Result<Vec<Block>, Failure> {
    let (blocks, rest) = values.as_chunks::<6>();
    if blocks.is_empty() || !rest.is_empty() {
        return Err(bad("a place needs six numbers for each block"));
    }
    Ok(blocks
        .iter()
        .map(|&[x0, y0, z0, x1, y1, z1]| Block {
            min: [x0, y0, z0],
            max: [x1, y1, z1],
        })
        .collect())
}

/// JavaScript would turn -1 into 4294967295 and 2.7 into 2 on the way to an integer, so counts arrive as they are.
fn count(value: f64, name: &str) -> Result<usize, Failure> {
    if value.fract() == 0.0 && (0.0..=f64::from(u32::MAX)).contains(&value) {
        Ok(value as usize)
    } else {
        Err(bad(&format!("the {name} must be a whole number, not {value}")))
    }
}

/// A box of cells with its conditions, put together call by call.
#[wasm_bindgen]
pub struct GridProblem {
    grid: Grid,
    material: Material,
    conditions: Vec<Condition>,
    chosen: Vec<Turn>,
}

#[wasm_bindgen]
impl GridProblem {
    /// Three values each; `size` is that of one cell.
    #[wasm_bindgen(constructor)]
    pub fn new(cells: &[u32], size: &[f64], origin: &[f64], young: f64, poisson: f64) -> Result<Self, Failure> {
        Ok(Self {
            grid: grid(cells, size, origin)?,
            material: Material { young, poisson },
            conditions: Vec::new(),
            chosen: Vec::new(),
        })
    }

    /// As `PartProblem::keep_symmetric`.
    pub fn keep_symmetric(&mut self, chosen: &[u8]) -> Result<(), Failure> {
        self.chosen = chosen_turns(chosen)?;
        Ok(())
    }

    /// As `PartProblem::symmetries`.
    pub fn symmetries(&self) -> Result<Vec<u8>, Failure> {
        let problem = self.grid.problem(self.material, &self.conditions)?;
        Ok(symmetry_numbers(symmetries_of_box(&self.grid, &problem)))
    }

    pub fn fix(&mut self, place: &[f64], x: bool, y: bool, z: bool) -> Result<(), Failure> {
        self.conditions.push(Condition::Fixed {
            blocks: blocks(place)?,
            components: [x, y, z],
        });
        Ok(())
    }

    pub fn load(&mut self, place: &[f64], traction: &[f64]) -> Result<(), Failure> {
        self.conditions.push(Condition::Load {
            blocks: blocks(place)?,
            traction: triple(traction, "traction")?,
        });
        Ok(())
    }

    /// Along x, y and z, for the whole place.
    pub fn spring(&mut self, place: &[f64], stiffness: &[f64]) -> Result<(), Failure> {
        self.conditions.push(Condition::Spring {
            blocks: blocks(place)?,
            stiffness: triple(stiffness, "spring stiffness")?,
        });
        Ok(())
    }

    /// The output of a mechanism, which moves in `direction` as far as it can.
    pub fn output(&mut self, place: &[f64], direction: &[f64]) -> Result<(), Failure> {
        self.conditions.push(Condition::Output {
            blocks: blocks(place)?,
            direction: triple(direction, "direction")?,
        });
        Ok(())
    }

    pub fn solid(&mut self, place: &[f64]) -> Result<(), Failure> {
        self.zone(place, Zone::Solid)
    }

    pub fn void(&mut self, place: &[f64]) -> Result<(), Failure> {
        self.zone(place, Zone::Void)
    }
}

impl GridProblem {
    fn zone(&mut self, place: &[f64], zone: Zone) -> Result<(), Failure> {
        self.conditions.push(Condition::Zone {
            blocks: blocks(place)?,
            zone,
        });
        Ok(())
    }
}

/// Everything starts at 0, which no field accepts: a forgotten one is refused.
#[wasm_bindgen]
#[derive(Default)]
pub struct OptimizationParameters {
    pub volume_fraction: f64,
    pub penalty: f64,
    pub epsilon: f64,
    pub filter_radius: f64,
    pub move_limit: f64,
    pub beta_interval: f64,
    pub beta_max: f64,
    pub max_iterations: f64,
    pub tolerance: f64,
    /// For a mechanism only, and needed there.
    pub max_compliance: Option<f64>,
    /// The part then becomes as light as possible, and nothing in it moves farther than this.
    pub max_displacement: Option<f64>,
    /// The same with the von Mises stress, except close to supports and loads of a part.
    pub max_stress: Option<f64>,
    /// The same with the slowest natural frequency, which is then at least this. Needs `PartProblem::swinging`.
    pub least_frequency: Option<f64>,
    /// With forces of uncertain direction only, and needed there.
    pub conservatism: Option<f64>,
    /// For a free mesh only.
    pub bending_modes: bool,
    /// Without one 1e-8
    pub solver_tolerance: Option<f64>,
    /// For a part in a grid only: so many iterations are done with cubes twice as large.
    pub coarse_iterations: Option<f64>,
    /// With `coarse_iterations` only: after them only the cubes up to so far from the material are computed.
    pub near_material: Option<f64>,
    /// For a part whose designs come from outside, to `evaluate`
    pub for_evaluation: bool,
    /// With a limited displacement, stress or frequency only: as `Optimization::keep_best`
    pub keeps_best: bool,
    from: Option<State>,
    kept: Option<Kept>,
}

#[wasm_bindgen]
impl OptimizationParameters {
    #[wasm_bindgen(constructor)]
    pub fn new() -> Self {
        Self::default()
    }

    /// The run goes on from this `design`, after `iterations` iterations, with `beta`, with the `contact` that was
    /// found, with the `asymptotes` and with the factors `finished` that it reported. Otherwise it starts anew.
    pub fn go_on_from(
        &mut self,
        design: Vec<f64>,
        iterations: f64,
        beta: f64,
        contact: Option<Vec<u8>>,
        asymptotes: Option<Vec<f64>>,
        finished: Option<Vec<f64>>,
    ) -> Result<(), Failure> {
        self.from = Some(State {
            design,
            iterations: count(iterations, "number of iterations done")?,
            beta,
            contact: contact.unwrap_or_default().into_iter().map(|c| c != 0).collect(),
            asymptotes: asymptotes.unwrap_or_default(),
            finished: finished.unwrap_or_default(),
        });
        Ok(())
    }

    /// The best design of the run that this one goes on from
    pub fn keep(&mut self, iteration: &OptimizationIteration, density: Vec<f64>, contact: Option<Vec<u8>>) {
        self.kept = Some(Kept {
            iteration: iteration.into(),
            physical: density,
            contact: contact.unwrap_or_default().into_iter().map(|c| c != 0).collect(),
        });
    }
}

impl OptimizationJob {
    fn offer(&mut self) {
        if let Stage::Running(run) = &mut self.stage
            && let Some(graphics) = self.graphics.take()
        {
            run.accelerate(Box::new(graphics));
        }
    }
}

impl OptimizationParameters {
    /// Leaves no design to go on from.
    fn start(&mut self) -> Result<Start, Failure> {
        let parameters = Parameters {
            volume_fraction: self.volume_fraction,
            penalty: self.penalty,
            epsilon: self.epsilon,
            filter_radius: self.filter_radius,
            move_limit: self.move_limit,
            beta_interval: count(self.beta_interval, "β interval")?,
            beta_max: self.beta_max,
            max_iterations: count(self.max_iterations, "number of iterations")?,
            tolerance: self.tolerance,
            max_compliance: self.max_compliance,
            max_displacement: self.max_displacement,
            max_stress: self.max_stress,
            least_frequency: self.least_frequency,
            conservatism: self.conservatism,
            bending_modes: self.bending_modes,
            solver_tolerance: self.solver_tolerance,
        };
        Ok(Start {
            parameters,
            from: self.from.take(),
            keeps_best: self.keeps_best,
            kept: self.kept.take(),
            coarse: self
                .coarse_iterations
                .map(|n| {
                    Ok::<_, Failure>(Coarse {
                        iterations: count(n, "number of iterations with larger cubes")?,
                        near: self.near_material,
                    })
                })
                .transpose()?,
            for_evaluation: self.for_evaluation,
        })
    }
}

#[wasm_bindgen]
pub struct OptimizationJob {
    id: u32,
    stage: Stage,
    shown: Vec<f32>,
    /// Offered before the optimization of a part exists.
    graphics: Option<Graphics>,
}

/// Where the densities are shown.
#[wasm_bindgen]
pub struct SolidPart {
    #[wasm_bindgen(getter_with_clone)]
    pub stress: Float32Array,
    #[wasm_bindgen(getter_with_clone)]
    pub displacement: Float32Array,
    pub output: Option<f64>,
    /// Ten numbers per condition of a part: see [`packed`].
    #[wasm_bindgen(getter_with_clone)]
    pub effects: Float64Array,
}

/// Of a finished part, as `Volumes`
#[wasm_bindgen]
pub struct PlacedPart {
    #[wasm_bindgen(getter_with_clone)]
    pub volumes: Float32Array,
    /// Eight per cell of the grid
    #[wasm_bindgen(getter_with_clone)]
    pub filled: Float32Array,
}

/// As `Rough`
#[wasm_bindgen]
pub struct RoughlyMoved {
    #[wasm_bindgen(getter_with_clone)]
    pub displacement: Float32Array,
    #[wasm_bindgen(getter_with_clone)]
    pub left: Float32Array,
}

/// 0 for a zone, 1 with center, displacement and force, 2 with center, force and moment; the rest is 0.
pub(crate) fn packed(effect: Effect) -> [f64; 10] {
    let (kind, [a, b, c]) = match effect {
        Effect::None => (0.0, [[0.0; 3]; 3]),
        Effect::Moved {
            center,
            displacement,
            force,
        } => (1.0, [center, displacement, force]),
        Effect::Holds { center, force, moment } => (2.0, [center, force, moment]),
    };
    [kind, a[0], a[1], a[2], b[0], b[1], b[2], c[0], c[1], c[2]]
}

#[wasm_bindgen]
pub struct Evaluated {
    /// One for each load
    #[wasm_bindgen(getter_with_clone)]
    pub compliances: Vec<f64>,
    /// One value per cell of the design, for each load
    #[wasm_bindgen(getter_with_clone)]
    pub compliance_changes: Vec<Float64Array>,
    /// The mean stress under each load and its derivative, as for the compliance; empty unless asked for
    #[wasm_bindgen(getter_with_clone)]
    pub stresses: Vec<f64>,
    #[wasm_bindgen(getter_with_clone)]
    pub stress_changes: Vec<Float64Array>,
    pub volume: f64,
    #[wasm_bindgen(getter_with_clone)]
    pub volume_change: Float64Array,
    pub solver_iterations: usize,
}

#[wasm_bindgen]
#[derive(Clone, Copy, Default)]
pub struct OptimizationIteration {
    pub number: usize,
    pub compliance: f64,
    pub output: Option<f64>,
    pub displacement: Option<f64>,
    pub stress: Option<f64>,
    pub frequency: Option<f64>,
    pub finished_frequency: Option<f64>,
    pub volume: f64,
    pub change: f64,
    pub beta: f64,
    pub solver_iterations: usize,
}

#[wasm_bindgen]
impl OptimizationIteration {
    /// All 0
    #[wasm_bindgen(constructor)]
    pub fn new() -> Self {
        Self::default()
    }
}

impl From<&Iteration> for OptimizationIteration {
    fn from(i: &Iteration) -> Self {
        Self {
            number: i.number,
            compliance: i.compliance,
            output: i.output,
            displacement: i.displacement,
            stress: i.stress,
            frequency: i.frequency,
            finished_frequency: i.finished_frequency,
            volume: i.volume,
            change: i.change,
            beta: i.beta,
            solver_iterations: i.solver_iterations,
        }
    }
}

impl From<&OptimizationIteration> for Iteration {
    fn from(i: &OptimizationIteration) -> Self {
        Self {
            number: i.number,
            compliance: i.compliance,
            output: i.output,
            displacement: i.displacement,
            stress: i.stress,
            frequency: i.frequency,
            finished_frequency: i.finished_frequency,
            volume: i.volume,
            change: i.change,
            beta: i.beta,
            solver_iterations: i.solver_iterations,
        }
    }
}

/// As `OptimizationParameters::keep` takes it
#[wasm_bindgen]
pub struct KeptDesign {
    pub iteration: OptimizationIteration,
    #[wasm_bindgen(getter_with_clone)]
    pub density: Float64Array,
    #[wasm_bindgen(getter_with_clone)]
    pub contact: Vec<u8>,
}

#[wasm_bindgen]
impl OptimizationJob {
    #[wasm_bindgen(constructor)]
    pub fn new(id: u32, problem: &GridProblem, parameters: &mut OptimizationParameters) -> Result<Self, Failure> {
        let Start {
            parameters,
            from,
            keeps_best,
            kept,
            coarse,
            ..
        } = parameters.start()?;
        if coarse.is_some() {
            return Err(bad("only a part in a grid of cubes can start with larger ones"));
        }
        let GridProblem {
            grid,
            material,
            conditions,
            chosen,
        } = problem;
        let problem = grid.problem(*material, conditions)?;
        let mut stage = Stage::of_box(grid, problem, chosen, parameters, from)?;
        if let Stage::Running(run) = &mut stage
            && keeps_best
        {
            run.job_mut().keep_best(kept)?;
        }
        Ok(Self {
            id,
            stage,
            shown: Vec::new(),
            graphics: None,
        })
    }

    /// For a part in a grid or on its own mesh, which it takes out of `problem`.
    pub fn on_part(
        id: u32,
        problem: &mut PartProblem,
        parameters: &mut OptimizationParameters,
    ) -> Result<Self, Failure> {
        let start = parameters.start()?;
        Ok(Self {
            id,
            stage: Stage::Part(problem.take()?, start),
            shown: Vec::new(),
            graphics: None,
        })
    }

    /// True once the run has converged or reached its limit. A part is placed in the first step and its optimization
    /// created in the second; until then only `step` and `last` can be called. Bolts take some steps more.
    pub fn step(&mut self) -> Result<bool, Failure> {
        if let Stage::Running(run) = &mut self.stage {
            return Ok(run.step(&context(self.id))? == Status::Done);
        }
        self.stage = std::mem::replace(&mut self.stage, Stage::Failed).next(&context(self.id))?;
        self.offer();
        Ok(false)
    }

    /// Offers a graphics card to the solver, before the first step. Only a grid of cubes takes it.
    pub fn accelerate(&mut self, set: Function, solve: Function) {
        self.graphics = Some(Graphics { set, solve });
        self.offer();
    }

    /// Goes on with a run that has ended or was stopped, as the job `id`.
    pub fn resume(&mut self, id: u32, max_iterations: f64) -> Result<(), Failure> {
        let limit = count(max_iterations, "number of iterations")?;
        match &mut self.stage {
            Stage::Running(run) => run.set_max_iterations(limit),
            _ => return Err(not_running()),
        }
        self.id = id;
        Ok(())
    }

    /// Whether the optimization exists and more than `step` and `last` can be called.
    pub fn started(&self) -> bool {
        self.running().is_ok()
    }

    /// What follows belongs to the job `id`.
    pub fn go_on_as(&mut self, id: u32) {
        self.id = id;
    }

    /// For each cell of the design 0 if it is free, 1 if it stays solid, 2 if it stays void
    pub fn zones(&self) -> Result<Vec<u8>, Failure> {
        let number = |zone: &Zone| match zone {
            Zone::Free => 0,
            Zone::Solid => 1,
            Zone::Void => 2,
        };
        Ok(self.running()?.job().zones().iter().map(number).collect())
    }

    /// As `Optimization::evaluate`. `show_density` and `solid` then refer to this design.
    pub fn evaluate(
        &mut self,
        design: &js_sys::Float64Array,
        beta: f64,
        with_stress: bool,
    ) -> Result<Evaluated, Failure> {
        let stress = if with_stress { Stress::Mean } else { Stress::Nothing };
        let cx = context(self.id);
        let Stage::Running(run) = &mut self.stage else {
            return Err(not_running());
        };
        let mut copy = try_vec(0.0, design.length() as usize)?;
        design.copy_to(&mut copy);
        let found = run.job_mut().evaluate(&cx, copy, beta, stress)?;
        let values = |of: &[(f64, Vec<f64>)]| of.iter().map(|(value, _)| *value).collect();
        let changes = |of: &[(f64, Vec<f64>)]| of.iter().map(|(_, change)| float64(change)).collect::<Result<_, _>>();
        Ok(Evaluated {
            compliances: values(&found.compliances),
            compliance_changes: changes(&found.compliances)?,
            stresses: values(&found.stresses),
            stress_changes: changes(&found.stresses)?,
            volume: found.volume,
            volume_change: float64(&found.volume_change)?,
            solver_iterations: found.solver_iterations,
        })
    }

    /// As `Optimization::finished_stress`, NaN where the part does not carry the load. A call of its own, so that its time can be told apart.
    pub fn finished_stress(&mut self) -> Result<Vec<f64>, Failure> {
        let cx = context(self.id);
        let found = self.running_mut()?.job_mut().finished_stress(&cx)?;
        Ok(found.into_iter().map(|stress| stress.unwrap_or(f64::NAN)).collect())
    }

    /// As `Optimization::finished_frequency`
    pub fn finished_frequency(&mut self, level: f64) -> Result<Option<f64>, Failure> {
        let cx = context(self.id);
        Ok(self.running_mut()?.job_mut().finished_frequency(&cx, level)?)
    }

    /// As `Optimization::place_density`
    pub fn place_density(&mut self, density: &js_sys::Float32Array, level: f64) -> Result<PlacedPart, Failure> {
        let cx = context(self.id);
        let density = doubled(density)?;
        let volumes = self.running_mut()?.job_mut().place_density(&cx, density, level)?;
        let in_cells = volumes.in_cells.as_flattened();
        let mut filled = try_vec(0.0f32, in_cells.len())?;
        filled.iter_mut().zip(in_cells).for_each(|(to, x)| *to = *x as f32);
        Ok(PlacedPart {
            volumes: self.read_off(volumes.of_nodes.as_chunks::<1>().0, 0)?,
            filled: float32(&filled)?,
        })
    }

    /// The forces of the load `number`, counted from 0, as `displace` takes them
    pub fn load(&self, number: usize) -> Result<Float32Array, Failure> {
        let load = self.running()?.job().load(number)?;
        self.read_off(
            load.ok_or_else(|| bad("there is no such load"))?.as_chunks::<3>().0,
            number,
        )
    }

    /// As `Optimization::displace`
    pub fn displace(
        &mut self,
        number: usize,
        force: &js_sys::Float32Array,
        in_balance: bool,
    ) -> Result<Option<Float32Array>, Failure> {
        let cx = context(self.id);
        let force = doubled(force)?;
        let moved = self
            .running_mut()?
            .job_mut()
            .displace(&cx, number, &force, in_balance)?;
        moved.map(|u| self.read_off(u.as_chunks::<3>().0, number)).transpose()
    }

    /// As `Optimization::displace_roughly`
    pub fn displace_roughly(
        &mut self,
        number: usize,
        force: &js_sys::Float32Array,
        tolerance: f64,
    ) -> Result<Option<RoughlyMoved>, Failure> {
        let cx = context(self.id);
        let force = doubled(force)?;
        let rough = self
            .running_mut()?
            .job_mut()
            .displace_roughly(&cx, number, &force, tolerance)?;
        rough
            .map(|rough| {
                Ok(RoughlyMoved {
                    displacement: self.read_off(rough.displacement.as_chunks::<3>().0, number)?,
                    left: self.read_off(rough.left.as_chunks::<3>().0, number)?,
                })
            })
            .transpose()
    }

    /// As `Optimization::differentiate`, with the `displacements` one after another
    pub fn differentiate(
        &mut self,
        number: usize,
        weights: &[f64],
        displacements: &js_sys::Float32Array,
        by_density: &js_sys::Float32Array,
    ) -> Result<Float64Array, Failure> {
        let cx = context(self.id);
        let each = displacements.length() / weights.len().max(1) as u32;
        let displacements = weights.iter().zip(0..).map(|(weight, i)| {
            let own = displacements.subarray(i * each, (i + 1) * each);
            Ok((*weight, doubled(&own)?))
        });
        let displacements: Vec<_> = displacements.collect::<Result<_, Failure>>()?;
        let by_density = doubled(by_density)?;
        let found = self
            .running_mut()?
            .job_mut()
            .differentiate(&cx, number, &displacements, &by_density)?;
        float64(&found)
    }

    pub fn last(&self) -> Option<OptimizationIteration> {
        self.running().ok()?.job().last().map(|i| (&i).into())
    }

    /// Of the whole run. Nothing unless it keeps its best design and one meets the limit.
    pub fn kept(&self) -> Result<Option<KeptDesign>, Failure> {
        let Some(kept) = self.running()?.job().kept() else {
            return Ok(None);
        };
        Ok(Some(KeptDesign {
            iteration: (&kept.iteration).into(),
            density: float64(&kept.physical)?,
            contact: kept.contact.iter().map(|c| u8::from(*c)).collect(),
        }))
    }

    /// As `Optimization::show_kept`: `show_density`, `mesh_density` and `solid` are then about this design until the next step.
    pub fn show_kept(&mut self) -> Result<Option<OptimizationIteration>, Failure> {
        let shown = self.running_mut()?.job_mut().show_kept();
        Ok(shown.map(|i| (&i).into()))
    }

    /// Whether the last iteration also took the time to change the cells.
    pub fn changed_cells(&self) -> Result<bool, Failure> {
        Ok(self.running()?.changed_cells())
    }

    pub fn converged(&self) -> Result<bool, Failure> {
        Ok(self.running()?.converged())
    }

    /// Writes the current physical densities, one per node of the grid, to the place that is returned. It holds until
    /// the next call or until the job is freed.
    pub fn show_density(&mut self) -> Result<*const f32, Failure> {
        let count = self.nodes()?;
        let Stage::Running(run) = &self.stage else {
            return Err(not_running());
        };
        if self.shown.len() != count {
            self.shown = try_vec(0.0, count)?;
        }
        let density = run.job().physical().as_chunks::<1>().0;
        run.read(density, 0, self.shown.as_chunks_mut::<1>().0)?;
        Ok(self.shown.as_ptr())
    }

    /// The same at the nodes of the mesh of the part; nothing on a grid.
    pub fn mesh_density(&self) -> Result<Option<Float32Array>, Failure> {
        let run = self.running()?;
        let density = run.on_mesh(run.job().physical().as_chunks::<1>().0, 0)?;
        density.map(|d| float32(&d)).transpose()
    }

    /// What the load `number`, counted from 0, does to the part that is solid where the shown density exceeds `level`; nothing if that does not
    /// carry it.
    pub fn solid(&mut self, level: f64, number: usize) -> Result<Option<SolidPart>, Failure> {
        let cx = context(self.id);
        let Stage::Running(run) = &mut self.stage else {
            return Err(not_running());
        };
        let Some(solid) = run.job_mut().solid(&cx, level, number)? else {
            return Ok(None);
        };
        let effects: Vec<_> = run.effects(&solid, level, number)?.into_iter().map(packed).collect();
        Ok(Some(SolidPart {
            stress: self.read_off(solid.stress.as_chunks::<1>().0, number)?,
            displacement: self.read_off(solid.displacement.as_chunks::<3>().0, number)?,
            output: solid.output,
            effects: float64(effects.as_flattened())?,
        }))
    }

    pub fn nodes(&self) -> Result<usize, Failure> {
        Ok(self.running()?.nodes())
    }

    /// One per cell of the grid that is computed, also while the cubes are twice as large.
    pub fn design(&self) -> Result<Float64Array, Failure> {
        let run = self.running()?;
        float64(&run.per_cell(&run.job().state().design)?)
    }

    pub fn iterations(&self) -> Result<usize, Failure> {
        Ok(self.running()?.job().state().iterations)
    }

    pub fn beta(&self) -> Result<f64, Failure> {
        Ok(self.running()?.job().state().beta)
    }

    /// What the update of a mechanism keeps; empty without one.
    pub fn asymptotes(&self) -> Result<Float64Array, Failure> {
        let run = self.running()?;
        float64(&run.per_cell(&run.job().state().asymptotes)?)
    }

    /// Of the state, one for each load; empty without a limited displacement or stress.
    pub fn finished(&self) -> Result<Vec<f64>, Failure> {
        Ok(self.running()?.job().state().finished.clone())
    }

    /// Which contacts hold, 1 or 0 for each; empty without bolts, and while the cubes are twice as large.
    pub fn contact(&self) -> Result<Vec<u8>, Failure> {
        Ok(self.running()?.contact().iter().map(|c| u8::from(*c)).collect())
    }
}

impl OptimizationJob {
    /// Values of the nodes under a load as a copy, for the places where the densities are shown.
    fn read_off<const N: usize>(&self, values: &[[f64; N]], load: usize) -> Result<Float32Array, Failure> {
        let mut shown = try_vec([0.0; N], self.nodes()?)?;
        self.running()?.read(values, load, &mut shown)?;
        float32(shown.as_flattened())
    }

    fn running_mut(&mut self) -> Result<&mut Run, Failure> {
        match &mut self.stage {
            Stage::Running(run) => Ok(run),
            _ => Err(not_running()),
        }
    }

    fn running(&self) -> Result<&Run, Failure> {
        match &self.stage {
            Stage::Running(run) => Ok(run),
            _ => Err(not_running()),
        }
    }
}

fn doubled(values: &js_sys::Float32Array) -> Result<Vec<f64>, Failure> {
    let mut single = try_vec(0.0f32, values.length() as usize)?;
    values.copy_to(&mut single);
    let mut double = try_vec(0.0, single.len())?;
    double.iter_mut().zip(&single).for_each(|(to, x)| *to = f64::from(*x));
    Ok(double)
}

fn not_running() -> Failure {
    bad("the optimization has not started yet")
}
