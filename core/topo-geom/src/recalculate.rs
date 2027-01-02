//! The surface of a result calculated once more, on hexahedra along it. Two meshes with cells of different size tell how
//! far the values still depend on them.

mod bolted;
mod conditions;
mod finished;
mod swinging;

use crate::fitted::{FEW, Few, Fitted, closely_fitted, is_nearly_mirrored};
use crate::memory::room_for;
use crate::place::tree::Tree;
use crate::place::zone::closest;
use crate::place::{Acts, Effect, FaceCondition, Sampling, Solved, Swinging, mirrored_loads, place_on_mesh};
use crate::scan::bad;
use crate::vector::{Vec3, add, bounds, cross, dot, length, scale, sub};
use crate::{Format, Part, Surface, Volume, surface};
use bolted::Bolted;
pub use conditions::by_load;
use conditions::{On, faces_of, is_force, is_mirrored, reaches};
pub use finished::{first_size, near_sharp};
use std::cell::Cell;
use swinging::Swing;
use topo_core::discretization::{Grid, Mesh};
use topo_core::job::{Context, Job, JobError, Status, try_vec};
use topo_core::math::powi;
use topo_core::mesh::Folded;
use topo_core::opt::{Optimization, Solid, State};
use topo_core::problem::{Material, Parameters, Problem};
use topo_core::symmetry::{Image, Loads, Turn};

/// From one size of cells to the next where the surface of a result needs smaller ones.
const SMALLER: f64 = 0.93;
/// So many sizes lie between the two meshes at least, a factor of 1.4, or their values would say little about each other.
const APART: usize = 5;
/// Times as many cells it has at least: in a thin wall two sizes may give the same mesh.
const MORE: usize = 2;
/// Sizes to try for one mesh.
const TRIES: usize = 9;
/// The same where another shape is as good: if none of these fits, the others rarely do.
const TRIES_IN_SEARCH: usize = 3;
/// Computed ones, in the volume of the result. The mesh has up to a quarter more and takes about 4.5 kB for each
/// (measured), of the 4 GB that a browser gives a page. So many take about a minute, refused meshes as well.
const MOST_CELLS: f64 = 6e5;
/// How far the result may be from the faces of the part it was cut with, as a share of the part.
const ON_FACE: f64 = 1e-4;
/// The cosine of the angle between a triangle and the face of the part it lies on.
const ALONG: f64 = 0.9;
/// Shares of the points at which a mesh may be farther from the result where one mesh is enough
const FEW_ONCE: Few = [1e-2, 1e-3];
/// Everything is solid.
const LEVEL: f64 = 0.5;

/// What the load does to the result, on one mesh.
#[derive(Clone, Debug, PartialEq)]
pub struct Values {
    /// Of a cell, about
    pub size: f64,
    pub cells: usize,
    /// One per condition; none also for a support of which the result has nothing.
    pub effects: Vec<Effect>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Recalculated {
    /// Of the mesh with the smallest cells
    pub surface: Surface,
    /// Von Mises, at its points
    pub stress: Vec<f64>,
    pub displacement: Vec<Vec3>,
    /// The mesh itself, and both at its nodes
    pub volume: Volume,
    pub stress_at_nodes: Vec<f64>,
    pub moved_at_nodes: Vec<f64>,
    /// The stress at the nodes of the grid of the result, 0 beyond the cells of the grid that the result reaches into
    pub in_grid: Vec<f32>,
    /// The displacement there
    pub moved_in_grid: Vec<[f32; 3]>,
    pub values: Values,
    /// How far the place moves that moves farthest, under any of the loads
    pub farthest: f64,
    /// The lowest natural one, if it was asked for
    pub frequency: Option<f64>,
    /// With larger cells: the stress at the same points, and the rest. `None` if only one size follows the surface.
    pub larger: Option<(Vec<f64>, Values)>,
}

enum Stage {
    /// Makes the mesh for the size with this number.
    Fit(usize),
    /// Before the loads, with the number of its size
    Swing(usize, Box<Fitted>, Box<Swing>),
    /// With the number of its size, for the load with this number
    Place(usize, Box<Fitted>, usize),
    Solve(Box<Placed>),
    Done,
}

struct Placed {
    /// Of its size
    number: usize,
    load: usize,
    fitted: Fitted,
    /// If a share of the mesh is enough
    folded: Option<Folded>,
    job: Optimization,
    acts: Acts,
    /// Which conditions act on the result.
    acting: Vec<bool>,
}

/// What acts at the same time
struct LoadCase {
    conditions: Vec<FaceCondition>,
    /// Of each among all conditions
    numbers: Vec<usize>,
    /// One per condition; empty for all but bolts
    holes: Vec<Vec<Bolted>>,
    /// Normal to x, y and z
    mirrors: [Option<Mirror>; 3],
}

/// A plane normal to an axis that the part, its conditions and the result share
struct Mirror {
    at: f64,
    loads: Loads,
    /// For each condition the number of its image
    images: Vec<usize>,
}

/// One that a mesh has, with the half that is computed for it alone
struct Plane {
    axis: usize,
    at: f64,
    image: Image,
    half: Folded,
}

pub struct Recalculation {
    result: Part,
    loads: Vec<LoadCase>,
    /// At the nodes of the mesh in work, the highest of the loads so far
    highest: Vec<f64>,
    /// As in [`Recalculated`], of the loads so far
    farthest: f64,
    /// For each triangle of the result the one of the part it lies on.
    of_part: Vec<Option<u32>>,
    material: Material,
    size: f64,
    grid: Grid,
    /// How often a mesh has what is computed of it: what the mirrors promise, then what the mesh before had.
    copies: usize,
    /// Number of the first size to try for the mesh in work.
    first: usize,
    /// Without a second mesh to compare with
    once: bool,
    /// Of the points that may miss the surface
    few: Few,
    /// For the mesh in work, and for the one after it
    tries: usize,
    tries_after: usize,
    swinging: Option<Swinging>,
    /// Of the mesh in work, once it is known
    frequency: Option<f64>,
    stage: Stage,
    done: Option<Recalculated>,
}

fn corners(surface: &Surface, t: usize) -> [Vec3; 3] {
    surface.triangles[t].map(|p| surface.points[p as usize])
}

/// For each triangle of `result` the one of `part` it lies on.
pub(crate) fn found_on(result: &Surface, part: &Surface, cx: &Context<'_>) -> Result<Vec<Option<u32>>, JobError> {
    let tree = Tree::new(part.triangles.len(), &|t| corners(part, t as usize), cx)?;
    let normal = |[a, b, c]: [Vec3; 3]| {
        let across = cross(sub(b, a), sub(c, a));
        scale(across, 1.0 / length(across).max(f64::MIN_POSITIVE))
    };
    let (min, max) = bounds(&part.points);
    let extent = (0..3).fold(0.0f64, |m, d| m.max(max[d] - min[d]));
    let near = ON_FACE * extent;
    let mut all = room_for(result.triangles.len())?;
    for t in 0..result.triangles.len() {
        if t % 4096 == 0 {
            cx.check_cancelled()?;
        }
        let own = corners(result, t);
        let middle = scale(own.into_iter().fold([0.0; 3], add), 1.0 / 3.0);
        let nearest = Cell::new((near, None));
        tree.nearest(middle, &|other| {
            let there = corners(part, other as usize);
            let (off, _) = closest(middle, there);
            // Only the nearest one with the same direction counts: beside an edge others are as near.
            if dot(normal(own), normal(there)) < ALONG {
                // Ends the search where all else is too far away as well.
                return off.max(near);
            }
            if off < nearest.get().0 {
                nearest.set((off, Some(other)));
            }
            off
        });
        all.push(nearest.get().1);
    }
    Ok(all)
}

fn too_many_cells() -> JobError {
    JobError::BadInput("the surface of the result needs more cells than fit here".into())
}

/// By the numbers of the whole mesh
struct Whole<'a> {
    solid: &'a Solid,
    folded: Option<&'a Folded>,
}

impl Solved for Whole<'_> {
    fn density(&self, node: usize) -> f64 {
        let density = &self.solid.density;
        self.folded
            .map_or_else(|| density[node], |f| f.density_at(density, node))
    }

    fn displacement(&self, node: usize) -> Vec3 {
        let u = self.solid.displacement.as_chunks::<3>().0;
        self.folded.map_or_else(|| u[node], |f| f.displacement_at(u, node, 0))
    }

    fn answer(&self, node: usize) -> Vec3 {
        let answer = self.solid.answer.as_chunks::<3>().0;
        self.folded
            .map_or_else(|| answer[node], |f| f.answer_at(answer, node, 0))
    }

    fn cell(&self, cell: usize) -> (usize, bool) {
        self.folded.map_or((cell, true), |f| f.computed_cell(cell))
    }
}

/// The stress at the points of another surface along the same result.
fn read_off(from: &Surface, stress: &[f64], points: &[Vec3], cx: &Context<'_>) -> Result<Vec<f64>, JobError> {
    let tree = Tree::new(from.triangles.len(), &|t| corners(from, t as usize), cx)?;
    let mut all = room_for(points.len())?;
    for (n, p) in points.iter().enumerate() {
        if n % 4096 == 0 {
            cx.check_cancelled()?;
        }
        let nearest = Cell::new((f64::INFINITY, 0.0));
        tree.nearest(*p, &|t| {
            let (off, weights) = closest(*p, corners(from, t as usize));
            if off < nearest.get().0 {
                let at = from.triangles[t as usize].iter().zip(weights);
                nearest.set((off, at.map(|(p, w)| w * stress[*p as usize]).sum()));
            }
            off
        });
        all.push(nearest.get().1);
    }
    Ok(all)
}

impl Recalculation {
    /// `result` is closed and has been cut with `part`, whose triangles the conditions refer to. Zones do not count: the
    /// result has its shape. `size` is that of the cells to begin with, and `grid` that of the density.
    pub fn new(
        result: Surface,
        part: &Surface,
        material: Material,
        conditions: Vec<FaceCondition>,
        size: f64,
        grid: Grid,
        cx: &Context<'_>,
    ) -> Result<Self, JobError> {
        let all = conditions.into_iter().enumerate().collect();
        Self::of_loads(result, part, material, vec![all], size, grid, cx)
    }

    /// The same for loads that act one after the other, each with all of its conditions and their numbers, as from [`by_load`]. The stress
    /// is the highest of them, and the rest is that of the last one.
    pub fn of_loads(
        mut result: Surface,
        part: &Surface,
        material: Material,
        loads: Vec<Vec<(usize, FaceCondition)>>,
        size: f64,
        grid: Grid,
        cx: &Context<'_>,
    ) -> Result<Self, JobError> {
        let known = |s: &Surface| {
            s.triangles
                .as_flattened()
                .iter()
                .all(|p| (*p as usize) < s.points.len())
        };
        if !known(&result) || !known(part) {
            return bad("a triangle has a point that does not exist");
        }
        let (report, links) = surface::examine(&mut result, 0, None, cx)?;
        let of_part = found_on(&result, part, cx)?;
        let (min, max) = bounds(&part.points);
        let at = |d: usize| 0.5 * (min[d] + max[d]);
        let mut is_mirrored = [None; 3];
        let mut cases = vec![];
        for load in loads {
            let (numbers, conditions): (Vec<usize>, Vec<FaceCondition>) = load.into_iter().unzip();
            let mut holes = vec![];
            for condition in &conditions {
                holes.push(Bolted::find(part, &result, &of_part, condition, cx)?);
            }
            let mut mirrors = [None, None, None];
            for (d, loads) in mirrored_loads(part, &conditions, cx)?.into_iter().enumerate() {
                let Some((loads, images)) = loads else {
                    continue;
                };
                let known = match is_mirrored[d] {
                    Some(known) => known,
                    None => is_nearly_mirrored(&result, d, at(d), size, cx)?,
                };
                is_mirrored[d] = Some(known);
                mirrors[d] = known.then(|| Mirror {
                    at: at(d),
                    loads,
                    images,
                });
            }
            cases.push(LoadCase {
                conditions,
                numbers,
                holes,
                mirrors,
            });
        }
        // All loads share a mesh.
        for d in 0..3 {
            if cases.iter().any(|case| case.mirrors[d].is_none()) {
                cases.iter_mut().for_each(|case| case.mirrors[d] = None);
            }
        }
        let Some(first) = cases.first() else {
            return bad("there is no load");
        };
        Ok(Self {
            result: Part {
                format: Format::Stl,
                surface: result,
                report,
                volume: None,
                repair: None,
                links,
                cad_faces: None,
            },
            of_part,
            copies: 1 << first.mirrors.iter().flatten().count(),
            loads: cases,
            highest: vec![],
            farthest: 0.0,
            material,
            size,
            grid,
            first: 0,
            once: false,
            few: FEW,
            tries: TRIES,
            tries_after: TRIES,
            swinging: None,
            frequency: None,
            stage: Stage::Fit(0),
            done: None,
        })
    }

    /// Ends after the first mesh: enough where the next shape is found from the values.
    pub fn once(mut self) -> Self {
        self.once = true;
        self.few = FEW_ONCE;
        self
    }

    /// Gives a shape up early that no mesh fits, for a search that can go on with another one.
    pub fn in_search(mut self) -> Self {
        (self.tries, self.tries_after) = (TRIES_IN_SEARCH, TRIES_IN_SEARCH);
        self
    }

    /// Finds the lowest natural frequency as well.
    pub fn swinging(mut self, swinging: Swinging) -> Self {
        self.swinging = Some(swinging);
        self
    }

    pub fn fraction(&self) -> f64 {
        let (start, part) = match (self.once, self.done.is_none()) {
            (true, _) => (0.0, 1.0),
            (false, true) => (0.0, 0.3),
            (false, false) => (0.3, 0.7),
        };
        let more = |share: f64| start + share * part;
        let tried = |number: usize| more(0.3 * (number - self.first) as f64 / self.tries as f64);
        // The search for a frequency takes about as long as a few loads.
        let (swings, loads) = (if self.swinging.is_some() { 0.3 } else { 0.0 }, self.loads.len() as f64);
        let solved = |load: usize| 0.4 + swings + (0.6 - swings) * load as f64 / loads;
        match &self.stage {
            Stage::Fit(number) => tried(*number),
            Stage::Swing(.., swing) => more(0.4 + swings * swing.fraction()),
            // The next size may follow.
            Stage::Place(number, _, 0) if self.frequency.is_none() => tried(number + 1),
            Stage::Place(.., load) => more(solved(*load)),
            Stage::Solve(placed) => more(solved(placed.load)),
            Stage::Done => 1.0,
        }
    }

    pub fn take(&mut self) -> Option<Recalculated> {
        self.done.take()
    }

    fn size_of(&self, number: usize) -> f64 {
        self.size * powi(SMALLER, number as u32)
    }

    /// Whether what is computed of a mesh with this size is too much, if the mesh has that `copies` times.
    fn has_too_many(&self, number: usize, copies: usize) -> bool {
        let volume = self.done.as_ref().map_or(self.result.report.volume, |before| {
            // Of all its cells; those at the surface are smaller than their size.
            Some(before.values.cells as f64 * powi(before.values.size, 3))
        });
        volume.unwrap_or(0.0) > MOST_CELLS * copies as f64 * powi(self.size_of(number), 3)
    }

    fn is_new(&self, fitted: &Fitted) -> bool {
        let before = self.done.as_ref().map_or(0, |d| d.values.cells);
        let now = fitted.part.volume.as_ref().map_or(0, |v| v.mesh.kinds.len());
        now >= MORE * before
    }

    /// Goes on after a mesh that was refused.
    fn after(&self, number: usize, refused: JobError, smaller: bool) -> Result<Stage, JobError> {
        if smaller && number + 1 < self.first + self.tries {
            Ok(Stage::Fit(number + 1))
        } else if self.done.is_some() {
            Ok(Stage::Done)
        } else {
            Err(refused)
        }
    }

    /// The condition with the triangles of the mesh, if it acts there, and these
    fn on_mesh(&self, fitted: &Fitted, condition: &FaceCondition) -> (Option<FaceCondition>, Vec<u32>) {
        let mut own = condition.clone();
        let acts = matches!(own, FaceCondition::BodyForce { .. })
            || faces_of(&mut own).is_some_and(|triangles| {
                let mut there = std::mem::take(triangles);
                there.sort_unstable();
                let on = |t: &u32| self.of_part[*t as usize].is_some_and(|t| there.binary_search(&t).is_ok());
                let lies_on = (0u32..).zip(&fitted.lies_on);
                triangles.extend(lies_on.filter(|(_, t)| on(t)).map(|(own, _)| own));
                !triangles.is_empty()
            }) && reaches(&fitted.part.surface, &own);
        let triangles = faces_of(&mut own).cloned().unwrap_or_default();
        (acts.then_some(own), triangles)
    }

    fn conditions_on(&self, fitted: &Fitted, load: usize) -> Result<On, JobError> {
        let mut conditions = vec![];
        let mut acting = vec![];
        let mut all = vec![];
        for (n, condition) in self.loads[load].conditions.iter().enumerate() {
            let (own, triangles) = self.on_mesh(fitted, condition);
            all.push(triangles);
            acting.push(own.is_some());
            if let Some(own) = own {
                conditions.push(own);
            } else if is_force(condition) {
                return bad(format!(
                    "the result has nothing left of the faces that condition {} pulls at",
                    self.loads[load].numbers[n] + 1
                ));
            }
        }
        Ok(On {
            conditions,
            triangles: all,
            acting,
        })
    }

    /// The surface of the mesh with the holes of all bolts exactly as they are: the mesh itself follows them only nearly,
    /// too little for what a bolt asks of its hole. Moving its nodes as well would turn cells inside out. Refuses a mesh
    /// that lacks a hole or a seat even so.
    fn with_holes(
        &self,
        fitted: &Fitted,
        on: &On,
        load: usize,
        number: usize,
        cx: &Context<'_>,
    ) -> Result<Surface, JobError> {
        let mut surface = fitted.part.surface.clone();
        let holes = self.loads[load].holes.iter().zip(&on.acting).filter(|(_, acts)| **acts);
        let bolts = || on.conditions.iter().zip(holes.clone().map(|(holes, _)| holes));
        for hole in bolts().flat_map(|(_, holes)| holes) {
            hole.draw(&mut surface, &fitted.lies_on, self.size_of(number));
        }
        for (condition, holes) in bolts() {
            bolted::check(&surface, condition, holes, cx)?;
        }
        Ok(surface)
    }

    /// Where the mesh could not end at a plane, or the conditions have other sides beyond it, as at the rough end of a face or where one
    /// side of the result has lost its support, the plane does not count.
    fn planes(&self, fitted: &Fitted, on: &On, load: usize, cx: &Context<'_>) -> Result<Vec<Plane>, JobError> {
        let Some(volume) = &fitted.part.volume else {
            return Ok(vec![]);
        };
        let conditions = &self.loads[load].conditions;
        let mut shared = vec![];
        for (axis, mirror) in self.loads[load].mirrors.iter().enumerate() {
            let Some(mirror) = mirror else {
                continue;
            };
            let image = Image {
                turn: Turn::mirror(axis),
                loads: Some(mirror.loads),
            };
            match Folded::new(&volume.mesh, &[image], cx) {
                Ok(half)
                    if half.copies() > 1
                        && is_mirrored(volume, &fitted.part.surface, conditions, on, &mirror.images, &half) =>
                {
                    let at = mirror.at;
                    shared.push(Plane { axis, at, image, half });
                }
                Ok(_) | Err(JobError::BadInput(_)) => {}
                Err(other) => return Err(other),
            }
        }
        Ok(shared)
    }

    /// The share of the mesh that is enough, if any
    fn folded(&self, fitted: &Fitted, on: &On, load: usize, cx: &Context<'_>) -> Result<Option<Folded>, JobError> {
        let mut planes = self.planes(fitted, on, load, cx)?;
        if planes.len() < 2 {
            return Ok(planes.pop().map(|plane| plane.half));
        }
        let images: Vec<Image> = planes.iter().map(|plane| plane.image).collect();
        drop(planes);
        let Some(volume) = &fitted.part.volume else {
            return Ok(None);
        };
        Folded::new(&volume.mesh, &images, cx).map(Some)
    }

    /// For a part that is solid everywhere
    fn parameters(&self, problem: &Problem) -> Parameters {
        Parameters {
            volume_fraction: 1.0,
            penalty: 1.0,
            epsilon: 1e-6,
            filter_radius: 0.01 * self.size,
            move_limit: 1.0,
            beta_interval: 1,
            beta_max: 1.0,
            max_iterations: 1,
            tolerance: 1.0,
            max_compliance: (!problem.output.is_empty()).then_some(f64::MAX),
            max_displacement: None,
            max_stress: None,
            least_frequency: None,
            conservatism: (!problem.turning.is_empty()).then_some(0.0),
            bending_modes: true,
            solver_tolerance: None,
        }
    }

    fn all_solid(mesh: &Mesh) -> Result<State, JobError> {
        Ok(State {
            design: try_vec(1.0, mesh.kinds.len())?,
            iterations: 0,
            beta: 1.0,
            contact: vec![],
            asymptotes: vec![],
            finished: vec![],
        })
    }

    fn place(
        &self,
        fitted: Fitted,
        mut folded: Option<Folded>,
        surface: &Surface,
        on: On,
        [number, load]: [usize; 2],
        cx: &Context<'_>,
    ) -> Result<Placed, JobError> {
        let Some(volume) = &fitted.part.volume else {
            return bad("the mesh is missing");
        };
        let (problem, acts) = place_on_mesh(
            surface,
            volume,
            self.material,
            &on.conditions,
            folded.as_ref(),
            true,
            cx,
        )?;
        let parameters = self.parameters(&problem);
        let solid = Self::all_solid(folded.as_ref().map_or(&volume.mesh, |f| &f.mesh))?;
        let mut job = match &mut folded {
            Some(folded) => {
                let job = Optimization::on_folded_mesh(&volume.mesh, folded, problem, parameters, Some(solid))?;
                folded.mesh = Mesh::default(); // the job has its own
                job
            }
            None => Optimization::on_mesh(&volume.mesh, problem, parameters, Some(solid))?,
        };
        // It only searches what bolts push on: `solid` solves.
        job.set_max_iterations(0);
        Ok(Placed {
            number,
            load,
            job,
            fitted,
            folded,
            acts,
            acting: on.acting,
        })
    }

    /// Reads everything off once the job is done.
    fn read(&mut self, placed: Placed, cx: &Context<'_>) -> Result<Option<Stage>, JobError> {
        let Placed {
            number,
            load,
            fitted,
            folded,
            mut job,
            acts,
            acting,
        } = placed;
        let Some(solid) = job.solid(cx, LEVEL, 0)? else {
            return bad("the result does not carry the load");
        };
        let whole = Whole {
            solid: &solid,
            folded: folded.as_ref(),
        };
        let mut of_others = acts.effects(&whole, LEVEL, &job.state().contact, 0)?.into_iter();
        let effects = acting.into_iter().map(|acts| {
            let effect = if acts { of_others.next() } else { None };
            effect.unwrap_or(Effect::None)
        });
        let effects = effects.collect();
        let Solid {
            mut stress,
            mut displacement,
            ..
        } = solid;
        self.copies = 1;
        if let Some(folded) = folded {
            stress = folded.unfold(stress.as_chunks::<1>().0, 0)?.into_flattened();
            displacement = folded.unfold(displacement.as_chunks::<3>().0, 0)?.into_flattened();
            self.copies = folded.copies();
        }
        drop(job); // the arrays below may be as large
        self.keep(number, load, Box::new(fitted), [stress, displacement], effects, cx)
    }

    /// Goes on with the next load, or ends with what was found. `found`: stress and displacement at the nodes of the mesh
    fn keep(
        &mut self,
        number: usize,
        load: usize,
        fitted: Box<Fitted>,
        [mut stress, displacement]: [Vec<f64>; 2],
        effects: Vec<Effect>,
        cx: &Context<'_>,
    ) -> Result<Option<Stage>, JobError> {
        let highest = std::mem::take(&mut self.highest);
        stress
            .iter_mut()
            .zip(highest)
            .for_each(|(own, before)| *own = own.max(before));
        let moved = displacement.as_chunks::<3>().0;
        self.farthest = moved.iter().fold(self.farthest, |most, u| most.max(length(*u)));
        if load + 1 < self.loads.len() {
            self.highest = stress;
            return Ok(Some(Stage::Place(number, fitted, load + 1)));
        }
        let Part {
            surface,
            volume: Some(volume),
            ..
        } = fitted.part
        else {
            return bad("the mesh is missing");
        };
        let (stress_at_nodes, moved_at_nodes) = (stress, displacement);
        let moved = moved_at_nodes.as_chunks::<3>().0;
        let nodes = volume.node_of_point.iter().map(|n| *n as usize);
        let stress = nodes.clone().map(|n| stress_at_nodes[n]).collect();
        let at_larger = match &self.done {
            Some(before) => Some(read_off(&before.surface, &before.stress, &surface.points, cx)?),
            None => None,
        };
        let displacement = nodes.map(|n| moved[n]).collect();
        let cells = volume.mesh.kinds.len();
        let mut in_grid = try_vec(0.0, self.grid.node_count())?;
        let mut moved_in_grid = try_vec([0.0; 3], self.grid.node_count())?;
        let sampling = Sampling::new(&surface, volume.clone(), &self.grid, cx)?;
        sampling.read(stress_at_nodes.as_chunks::<1>().0, in_grid.as_chunks_mut::<1>().0);
        sampling.read(moved, &mut moved_in_grid);
        let larger = at_larger.zip(self.done.take().map(|before| before.values));
        self.done = Some(Recalculated {
            displacement,
            surface,
            stress,
            volume,
            stress_at_nodes,
            moved_at_nodes,
            in_grid,
            moved_in_grid,
            farthest: self.farthest,
            frequency: self.frequency,
            values: Values {
                size: self.size_of(number),
                cells,
                effects,
            },
            larger,
        });
        Ok(None)
    }

    /// Tries one size of cells, or solves on a mesh.
    fn next(&mut self, cx: &Context<'_>) -> Result<Stage, JobError> {
        Ok(match std::mem::replace(&mut self.stage, Stage::Done) {
            Stage::Fit(number) => {
                self.frequency = None;
                let size = self.size_of(number);
                let planes = self.loads[0].mirrors.each_ref().map(|m| Some(m.as_ref()?.at));
                let too_many = self.has_too_many(number, self.copies);
                let refused = if too_many {
                    too_many_cells()
                } else {
                    match closely_fitted(&self.result, size, planes, self.few, cx) {
                        Ok(fitted) if self.is_new(&fitted) => return Ok(Stage::Place(number, Box::new(fitted), 0)),
                        Ok(_) => JobError::BadInput("the mesh is as before".into()),
                        Err(refused @ JobError::BadInput(_)) => refused,
                        Err(other) => return Err(other),
                    }
                };
                self.after(number, refused, !too_many)?
            }
            Stage::Swing(number, fitted, swing) => self.after_swing(number, fitted, swing, cx)?,
            Stage::Place(number, fitted, load) => {
                if load == 0 {
                    self.highest.clear();
                    self.farthest = 0.0;
                }
                let on = self.conditions_on(&fitted, load)?;
                match self.with_holes(&fitted, &on, load, number, cx) {
                    Ok(surface) => {
                        if let Some(swinging) = self.swinging.as_ref().filter(|_| self.frequency.is_none()) {
                            let swing = self.swing(swinging, &fitted, &surface, on, cx)?;
                            return Ok(Stage::Swing(number, fitted, Box::new(swing)));
                        }
                        let folded = self.folded(&fitted, &on, load, cx)?;
                        // Where the mesh lacks a plane, more of it is computed than was counted on.
                        if self.has_too_many(number, folded.as_ref().map_or(1, Folded::copies)) {
                            self.after(number, too_many_cells(), false)?
                        } else {
                            Stage::Solve(Box::new(self.place(
                                *fitted,
                                folded,
                                &surface,
                                on,
                                [number, load],
                                cx,
                            )?))
                        }
                    }
                    Err(refused @ JobError::BadInput(_)) => self.after(number, refused, true)?,
                    Err(other) => return Err(other),
                }
            }
            Stage::Solve(mut placed) => {
                if placed.job.step(cx)? == Status::Running {
                    Stage::Solve(placed)
                } else {
                    let number = placed.number;
                    if let Some(next) = self.read(*placed, cx)? {
                        return Ok(next);
                    }
                    if !self.once && self.done.as_ref().is_some_and(|d| d.larger.is_none()) {
                        self.first = number + APART;
                        self.tries = self.tries_after;
                        Stage::Fit(self.first)
                    } else {
                        Stage::Done
                    }
                }
            }
            Stage::Done => Stage::Done,
        })
    }
}

impl Job for Recalculation {
    fn step(&mut self, cx: &Context<'_>) -> Result<Status, JobError> {
        cx.check_cancelled()?;
        self.stage = match self.next(cx) {
            // The values of the first mesh are worth more than none.
            Err(JobError::OutOfMemory { .. }) if self.done.is_some() => Stage::Done,
            next => next?,
        };
        Ok(match self.stage {
            Stage::Done => Status::Done,
            _ => Status::Running,
        })
    }
}
