//! The surface of a result calculated once more, on hexahedra along it. Two meshes with cells of different size tell how
//! far the values still depend on them.

mod bolted;

use crate::fitted::{Fitted, closely_fitted, is_nearly_mirrored};
use crate::memory::room_for;
use crate::place::tree::Tree;
use crate::place::zone::closest;
use crate::place::{Acts, Effect, FaceCondition, Sampling, Solved, mirrored_loads, place_on_mesh};
use crate::scan::bad;
use crate::vector::{Vec3, add, bounds, cross, dot, length, scale, sub};
use crate::{Format, Part, Surface, Volume, surface};
use bolted::Bolted;
use std::cell::Cell;
use topo_core::discretization::{Grid, Mesh};
use topo_core::job::{Context, Job, JobError, Status, try_vec};
use topo_core::math::powi;
use topo_core::mesh::Folded;
use topo_core::opt::{Optimization, Solid, State};
use topo_core::problem::{Material, Parameters};
use topo_core::symmetry::{Image, Loads, Turn};

/// From one size of cells to the next where the surface of a result needs smaller ones.
const SMALLER: f64 = 0.93;
/// So many sizes lie between the two meshes at least, a factor of 1.4, or their values would say little about each other.
const APART: usize = 5;
/// Times as many cells it has at least: in a thin wall two sizes may give the same mesh.
const MORE: usize = 2;
/// Sizes to try for one mesh.
const TRIES: usize = 9;
/// Computed ones, in the volume of the result. The mesh has up to a quarter more and takes about 4.5 kB for each
/// (measured), of the 4 GB that a browser gives a page. So many take about a minute, refused meshes as well.
const MOST_CELLS: f64 = 6e5;
/// How far the result may be from the faces of the part it was cut with, as a share of the part.
const ON_FACE: f64 = 1e-4;
/// The cosine of the angle between a triangle and the face of the part it lies on.
const ALONG: f64 = 0.9;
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
    /// With larger cells: the stress at the same points, and the rest. `None` if only one size follows the surface.
    pub larger: Option<(Vec<f64>, Values)>,
}

enum Stage {
    /// Makes the mesh for the size with this number.
    Fit(usize),
    /// With the number of its size
    Place(usize, Box<Fitted>),
    Solve(Box<Placed>),
    Done,
}

struct Placed {
    /// Of its size
    number: usize,
    fitted: Fitted,
    /// If a share of the mesh is enough
    folded: Option<Folded>,
    job: Optimization,
    acts: Acts,
    /// Which conditions act on the result.
    acting: Vec<bool>,
}

/// A plane normal to an axis that the part, its conditions and the result share
struct Mirror {
    at: f64,
    loads: Loads,
    /// For each condition the number of its image
    images: Vec<usize>,
}

/// The conditions on the triangles of a mesh.
struct On {
    conditions: Vec<FaceCondition>,
    /// Of all conditions
    triangles: Vec<Vec<u32>>,
    /// Which of all act on the result: the others are not among the conditions.
    acting: Vec<bool>,
}

pub struct Recalculation {
    result: Part,
    conditions: Vec<FaceCondition>,
    /// One per condition; empty for all but bolts
    holes: Vec<Vec<Bolted>>,
    /// For each triangle of the result the one of the part it lies on.
    of_part: Vec<Option<u32>>,
    /// Normal to x, y and z
    mirrors: [Option<Mirror>; 3],
    material: Material,
    size: f64,
    grid: Grid,
    /// How often a mesh has what is computed of it: what the mirrors promise, then what the mesh before had.
    copies: usize,
    /// Number of the first size to try for the mesh in work.
    first: usize,
    stage: Stage,
    done: Option<Recalculated>,
}

fn corners(surface: &Surface, t: usize) -> [Vec3; 3] {
    surface.triangles[t].map(|p| surface.points[p as usize])
}

/// For each triangle of `result` the one of `part` it lies on.
fn found_on(result: &Surface, part: &Surface, cx: &Context<'_>) -> Result<Vec<Option<u32>>, JobError> {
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

/// The faces of anything but a zone.
fn faces_of(condition: &mut FaceCondition) -> Option<&mut Vec<u32>> {
    match condition {
        FaceCondition::Fixed { triangles, .. }
        | FaceCondition::Force { triangles, .. }
        | FaceCondition::ForceAt { triangles, .. }
        | FaceCondition::Output { triangles, .. }
        | FaceCondition::Spring { triangles, .. }
        | FaceCondition::Bolt { triangles, .. } => Some(triangles),
        FaceCondition::Zone { .. }
        | FaceCondition::ZoneIn { .. }
        | FaceCondition::ZoneInside { .. }
        | FaceCondition::BodyForce { .. } => None,
        FaceCondition::Within { condition, .. } => faces_of(condition),
    }
}

fn is_force(condition: &FaceCondition) -> bool {
    match condition {
        FaceCondition::Force { .. } | FaceCondition::ForceAt { .. } => true,
        FaceCondition::Within { condition, .. } => is_force(condition),
        _ => false,
    }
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

/// Whether each condition has the same sides of cells on the computed half as its image has beyond.
fn is_mirrored(volume: &Volume, surface: &Surface, on: &On, images: &[usize], half: &Folded) -> bool {
    // For each condition those on the computed half and those beyond, each side by its computed nodes
    let sides = on.triangles.iter().map(|triangles| {
        let mut both = [vec![], vec![]];
        for on_side in triangles.chunk_by(|a, b| {
            let side = |t: &u32| volume.side_of_triangle[*t as usize];
            side(a) == side(b)
        }) {
            let points = on_side.iter().flat_map(|t| surface.triangles[*t as usize]);
            let mut nodes: Vec<u32> = points
                .map(|p| half.computed_node(volume.node_of_point[p as usize]))
                .collect();
            nodes.sort_unstable();
            nodes.dedup();
            let cell = volume.cell_of_triangle[on_side[0] as usize];
            both[usize::from(!half.computed_cell(cell as usize).1)].push(nodes);
        }
        for sides in &mut both {
            sides.sort_unstable();
        }
        both
    });
    let sides: Vec<_> = sides.collect();
    sides
        .iter()
        .zip(images)
        .all(|([own, _], image)| *own == sides[*image][1])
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
        mut result: Surface,
        part: &Surface,
        material: Material,
        conditions: Vec<FaceCondition>,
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
        let mut holes = vec![];
        for condition in &conditions {
            holes.push(Bolted::find(part, &result, &of_part, condition, cx)?);
        }
        let (min, max) = bounds(&part.points);
        let mut mirrors = [None, None, None];
        for (d, loads) in mirrored_loads(part, &conditions, cx)?.into_iter().enumerate() {
            let at = 0.5 * (min[d] + max[d]);
            if let Some((loads, images)) = loads
                && is_nearly_mirrored(&result, d, at, size, cx)?
            {
                mirrors[d] = Some(Mirror { at, loads, images });
            }
        }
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
            conditions,
            holes,
            of_part,
            copies: 1 << mirrors.iter().flatten().count(),
            mirrors,
            material,
            size,
            grid,
            first: 0,
            stage: Stage::Fit(0),
            done: None,
        })
    }

    pub fn fraction(&self) -> f64 {
        let (start, part) = if self.done.is_none() { (0.0, 0.3) } else { (0.3, 0.7) };
        let more = |share: f64| start + share * part;
        let tried = |number: usize| more(0.3 * (number - self.first) as f64 / TRIES as f64);
        match &self.stage {
            Stage::Fit(number) => tried(*number),
            // The next size may follow.
            Stage::Place(number, _) => tried(number + 1),
            Stage::Solve(..) => more(0.4),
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
        if smaller && number + 1 < self.first + TRIES {
            Ok(Stage::Fit(number + 1))
        } else if self.done.is_some() {
            Ok(Stage::Done)
        } else {
            Err(refused)
        }
    }

    fn conditions_on(&self, fitted: &Fitted) -> Result<On, JobError> {
        let mut conditions = vec![];
        let mut acting = vec![];
        let mut all = vec![];
        for (n, condition) in self.conditions.iter().enumerate() {
            let mut own = condition.clone();
            let acts = matches!(own, FaceCondition::BodyForce { .. })
                || faces_of(&mut own).is_some_and(|triangles| {
                    let mut there = std::mem::take(triangles);
                    there.sort_unstable();
                    let on = |t: &u32| self.of_part[*t as usize].is_some_and(|t| there.binary_search(&t).is_ok());
                    let lies_on = (0u32..).zip(&fitted.lies_on);
                    triangles.extend(lies_on.filter(|(_, t)| on(t)).map(|(own, _)| own));
                    !triangles.is_empty()
                });
            all.push(faces_of(&mut own).cloned().unwrap_or_default());
            if acts {
                conditions.push(own);
            } else if is_force(condition) {
                return bad(format!(
                    "the result has nothing left of the faces that condition {} pulls at",
                    n + 1
                ));
            }
            acting.push(acts);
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
    fn with_holes(&self, fitted: &Fitted, on: &On, number: usize, cx: &Context<'_>) -> Result<Surface, JobError> {
        let mut surface = fitted.part.surface.clone();
        let holes = self.holes.iter().zip(&on.acting).filter(|(_, acts)| **acts);
        let bolts = || on.conditions.iter().zip(holes.clone().map(|(holes, _)| holes));
        for hole in bolts().flat_map(|(_, holes)| holes) {
            hole.draw(&mut surface, &fitted.lies_on, self.size_of(number));
        }
        for (condition, holes) in bolts() {
            bolted::check(&surface, condition, holes, cx)?;
        }
        Ok(surface)
    }

    /// The share of the mesh that is enough, if any. Where the mesh could not end at a plane, or the conditions have other
    /// sides beyond it, as at the rough end of a face or where one side of the result has lost its support, the plane does not count.
    fn folded(&self, fitted: &Fitted, on: &On, cx: &Context<'_>) -> Result<Option<Folded>, JobError> {
        let Some(volume) = &fitted.part.volume else {
            return Ok(None);
        };
        let mut shared: Vec<(Image, Folded)> = vec![];
        for (d, mirror) in self.mirrors.iter().enumerate() {
            let Some(mirror) = mirror else {
                continue;
            };
            let image = Image {
                turn: Turn::mirror(d),
                loads: Some(mirror.loads),
            };
            match Folded::new(&volume.mesh, &[image], cx) {
                Ok(half)
                    if half.copies() > 1 && is_mirrored(volume, &fitted.part.surface, on, &mirror.images, &half) =>
                {
                    shared.push((image, half));
                }
                Ok(_) | Err(JobError::BadInput(_)) => {}
                Err(other) => return Err(other),
            }
        }
        if shared.len() < 2 {
            return Ok(shared.pop().map(|(_, half)| half));
        }
        let images: Vec<Image> = shared.iter().map(|(image, _)| *image).collect();
        drop(shared);
        Folded::new(&volume.mesh, &images, cx).map(Some)
    }

    fn place(
        &self,
        fitted: Fitted,
        mut folded: Option<Folded>,
        surface: &Surface,
        on: On,
        number: usize,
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
        let parameters = Parameters {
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
            conservatism: (!problem.turning.is_empty()).then_some(0.0),
            bending_modes: true,
            solver_tolerance: None,
        };
        let solid = State {
            design: try_vec(1.0, folded.as_ref().map_or(&volume.mesh, |f| &f.mesh).kinds.len())?,
            iterations: 0,
            beta: 1.0,
            contact: vec![],
            asymptotes: vec![],
            finished: 1.0,
        };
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
            job,
            fitted,
            folded,
            acts,
            acting: on.acting,
        })
    }

    /// Reads everything off once the job is done.
    fn read(&mut self, placed: Placed, cx: &Context<'_>) -> Result<(), JobError> {
        let Placed {
            number,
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
        let Part {
            surface,
            volume: Some(volume),
            ..
        } = fitted.part
        else {
            return bad("the mesh is missing");
        };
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
        let (stress_at_nodes, moved_at_nodes) = (stress, displacement);
        let moved = moved_at_nodes.as_chunks::<3>().0;
        let nodes = volume.node_of_point.iter().map(|n| *n as usize);
        let stress = nodes.clone().map(|n| stress_at_nodes[n]).collect();
        drop(job); // the arrays below may be as large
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
            values: Values {
                size: self.size_of(number),
                cells,
                effects,
            },
            larger,
        });
        Ok(())
    }

    /// Tries one size of cells, or solves on a mesh.
    fn next(&mut self, cx: &Context<'_>) -> Result<Stage, JobError> {
        Ok(match std::mem::replace(&mut self.stage, Stage::Done) {
            Stage::Fit(number) => {
                let size = self.size_of(number);
                let planes = self.mirrors.each_ref().map(|m| Some(m.as_ref()?.at));
                let too_many = self.has_too_many(number, self.copies);
                let refused = if too_many {
                    too_many_cells()
                } else {
                    match closely_fitted(&self.result, size, planes, cx) {
                        Ok(fitted) if self.is_new(&fitted) => return Ok(Stage::Place(number, Box::new(fitted))),
                        Ok(_) => JobError::BadInput("the mesh is as before".into()),
                        Err(refused @ JobError::BadInput(_)) => refused,
                        Err(other) => return Err(other),
                    }
                };
                self.after(number, refused, !too_many)?
            }
            Stage::Place(number, fitted) => {
                let on = self.conditions_on(&fitted)?;
                match self.with_holes(&fitted, &on, number, cx) {
                    Ok(surface) => {
                        let folded = self.folded(&fitted, &on, cx)?;
                        // Where the mesh lacks a plane, more of it is computed than was counted on.
                        if self.has_too_many(number, folded.as_ref().map_or(1, Folded::copies)) {
                            self.after(number, too_many_cells(), false)?
                        } else {
                            Stage::Solve(Box::new(self.place(*fitted, folded, &surface, on, number, cx)?))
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
                    self.read(*placed, cx)?;
                    if self.done.as_ref().is_some_and(|d| d.larger.is_none()) {
                        self.first = number + APART;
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
