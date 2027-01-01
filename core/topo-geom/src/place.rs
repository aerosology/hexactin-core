//! A part in a grid of cubes: the grid around it, the share of each cell, and conditions on its faces as numbers per
//! node and cell. The same conditions for a part on its own mesh, and its density read off on a grid.

mod acts;
mod bolt;
mod bolts;
mod clip;
mod cubes;
mod enclosed;
mod groups;
pub(crate) mod lever;
mod on_mesh;
mod sampling;
mod shape;
mod shares;
mod spared;
mod spot;
mod spread;
pub(crate) mod straight;
mod symmetry;
mod thin;
pub(crate) mod tree;
pub(crate) mod zone;

use crate::Surface;
use crate::memory::{CHUNK, make_room, room_for};
use crate::scan::bad;
use crate::vector::{Vec3, cross, length, sub};
use acts::On;
pub(crate) use acts::Solved;
pub(crate) use acts::refuse_loads;
pub use acts::{Acts, Effect};
pub use bolt::{Hole, holes};
use bolts::{Seat, Sunk, add_contacts, bolts, check_floor, pockets};
pub use cubes::cubes;
use enclosed::Enclosed;
use groups::Groups;
pub use on_mesh::place_on_mesh;
pub use sampling::{Sampling, mesh_size, sampling_grid, sampling_layer};
use shape::{Layers, Shape};
pub use spared::Held;
pub use spot::Spot;
use spread::{Cell, Spread};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
pub use symmetry::{Allowed, half_alone, images, symmetries, symmetries_of_box, symmetry, symmetry_of_box, turns};
pub(crate) use symmetry::{is_mirrored, mirrored_loads};
use topo_core::discretization::{Grid, number, place as place_of};
use topo_core::job::{Context, JobError, try_vec};
use topo_core::pool::Parts;
use topo_core::problem::{Aim, FaceSpring, Material, PAIRS, Problem, Turning, Zone};
use topo_core::symmetry::{Symmetry, Turn};
pub use zone::Body;
use zone::{ROUNDING, Reach};

#[derive(Clone, Debug, PartialEq)]
pub struct Plan {
    pub grid: Grid,
    pub cells: usize,
    /// Triangles behind which the part is thinner than three cells, and the nearly as thin ones connected to them.
    pub thin: Vec<u32>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Per {
    Total,
    Area,
}

/// On triangles of the surface; refused without any, or if they have no area. Forces and outputs act only where no zone
/// of [`Zone::Void`] takes the cell behind the triangle, and a total is that of the rest; refused if nothing is left.
#[derive(Clone, Debug, PartialEq)]
pub enum FaceCondition {
    /// Holds the chosen components of the face itself, see [`FaceSpring`].
    Fixed { triangles: Vec<u32>, components: [bool; 3] },
    /// The same direction on every triangle. Refused on a body that is not held along x, y and z. On a crumb of less
    /// than one cell, which the grid cut off, it goes to the held cells beside it.
    Force {
        triangles: Vec<u32>,
        force: [f64; 3],
        per: Per,
        /// Where its direction is uncertain.
        aim: Option<Aim>,
    },
    /// The whole force acts at a place that may lie beside the part, as the weight of something heavy does at its center of
    /// gravity. So the triangles take its moment as well, without becoming any stiffer. Else like `Force`.
    ForceAt {
        triangles: Vec<u32>,
        force: [f64; 3],
        at: Vec3,
    },
    /// Makes the part a [mechanism](Problem::output): the mean movement of the triangles in this direction, whose
    /// length counts as well, is to become large. Several outputs add up. It needs to be held like a force.
    Output { triangles: Vec<u32>, direction: [f64; 3] },
    /// Against the ground along x, y and z: force per length, or that per area.
    Spring {
        triangles: Vec<u32>,
        stiffness: [f64; 3],
        per: Per,
    },
    /// Loose bolts through round holes along x, y or z, whose walls the triangles are. Head and nut are rigid, lie on
    /// the flat faces around the ends without a gap or a preload, and only push. The bolt holds the wall across its
    /// axis in a narrow band halfway through, so the part may tilt. A head that is not wider than the countersink of
    /// its hole lies in it and holds along the axis only.
    Bolt {
        triangles: Vec<u32>,
        /// The diameter of head and nut; without one, twice that of each hole.
        head: Option<f64>,
        /// Whether something pushes at the end with the smaller coordinate and at the other. An end without a flat face
        /// or a countersink has nothing.
        ends: [bool; 2],
    },
    /// What lies in the part at most `depth` away from the triangles. The last zone on a cell counts.
    Zone {
        triangles: Vec<u32>,
        depth: f64,
        /// Only what lies straight behind them, along their normals and so around a hole along its radius, and not what
        /// lies beside their rim. A cell that the rim passes counts.
        straight: bool,
        zone: Zone,
    },
    /// The cells of the part with their center in the body, wherever it lies. The last zone on a cell counts.
    ZoneIn { body: Body, zone: Zone },
    /// The same inside of a surface, which must be closed, such as that of another part.
    ZoneInside { surface: Arc<Surface>, zone: Zone },
    /// A force per volume of solid material on the whole part: its density times an acceleration, its weight above all.
    /// Several add up, and with several loads it acts together with each, unless one of them names it. Refused on a body that is not held along x, y
    /// and z; crumbs as with [`FaceCondition::Force`] weigh nothing.
    BodyForce { force: [f64; 3] },
    /// Any other on triangles, on what lies in the spot only. Refused if it has nothing of the triangles. A bolt takes a
    /// [`Spot::Stretch`] of its hole only. Where that ends inside the hole, a head or nut sits in a pocket as wide as
    /// itself, which stays empty up to the end of the hole, whatever the zones say.
    Within { spot: Spot, condition: Box<Self> },
}

/// What [`Optimization::on_cut_grid`](topo_core::opt::Optimization::on_cut_grid) needs, in the numbering of the grid.
#[derive(Clone, Debug, PartialEq)]
pub struct Placed {
    pub inside: Vec<[f32; 8]>,
    pub problem: Problem,
    pub acts: Acts,
}

impl Placed {
    /// As [`Acts::split`]
    pub(crate) fn split(mut self, together: &[Vec<usize>], weights: &[f64], worst: bool) -> Result<Self, JobError> {
        self.acts.split(&mut self.problem, together, weights, worst)?;
        Ok(self)
    }
}

/// The solver needs about 860 bytes for each that it computes and 100 for each other one (measured), and a browser gives a
/// page at most 4 GiB: enough for this many with three mirror planes.
const MOST_CELLS: f64 = 2e7;

/// How far the part may reach beyond the grid, in cells, for the single precision of files.
const BEYOND: f64 = 1e-3;

/// The grid with cubes twice as large in the same place, if it falls onto itself after the turns in `chosen` as well.
pub fn coarser(grid: &Grid, chosen: &[Turn]) -> Option<Grid> {
    (for_coarse_start(grid.cells.map(|c| c as f64), chosen) == grid.cells.map(|c| c as f64)).then(|| Grid {
        cells: grid.cells.map(|c| c / 2),
        size: grid.size.map(|h| 2.0 * h),
        origin: grid.origin,
    })
}

fn for_coarse_start(count: [f64; 3], chosen: &[Turn]) -> [f64; 3] {
    symmetry::counts(count.map(|n| (0.5 * n).ceil()), chosen).map(|n| 2.0 * n)
}

/// Lays cubes with this edge around the part, which must be closed. The grid falls onto itself after the turns in
/// `chosen`, and with `coarse_start` also has a [`coarser`] one.
pub fn plan(
    surface: &Surface,
    cell: f64,
    chosen: &[Turn],
    coarse_start: bool,
    cx: &Context<'_>,
) -> Result<Plan, JobError> {
    cx.check_cancelled()?;
    check_cell(cell)?;
    let shape = Shape::new(surface, cx)?;
    let extent = sub(shape.max, shape.min);
    let count = cubes_along(extent, cell);
    let count = if coarse_start {
        for_coarse_start(count, chosen)
    } else {
        symmetry::counts(count, chosen)
    };
    lay(surface, &shape, count, [cell; 3], cx)
}

/// As [`plan`], but for a plane problem: one layer of cells as thick as the part along z, and square along x and y.
pub fn plan_layer(surface: &Surface, cell: f64, chosen: &[Turn], cx: &Context<'_>) -> Result<Plan, JobError> {
    cx.check_cancelled()?;
    check_cell(cell)?;
    let shape = Shape::new(surface, cx)?;
    let extent = sub(shape.max, shape.min);
    let mut count = symmetry::counts(cubes_along([extent[0], extent[1], 0.0], cell), chosen);
    count[2] = 1.0;
    lay(surface, &shape, count, [cell, cell, extent[2]], cx)
}

fn check_cell(cell: f64) -> Result<(), JobError> {
    if cell.is_finite() && cell > 0.0 {
        Ok(())
    } else {
        bad(format!("the size of a cell must be positive, not {cell}"))
    }
}

fn cubes_along(extent: Vec3, cell: f64) -> [f64; 3] {
    extent.map(|x| (x / cell - BEYOND).ceil().max(1.0))
}

fn lay(surface: &Surface, shape: &Shape, count: [f64; 3], size: Vec3, cx: &Context<'_>) -> Result<Plan, JobError> {
    let total: f64 = count.iter().product();
    if total > MOST_CELLS {
        return bad("the grid would have more than 20 million cells: choose larger cells");
    }
    let grid = Grid {
        cells: count.map(|n| n as usize),
        size,
        // What the cells are longer than the part is shared between both ends.
        origin: [0, 1, 2].map(|d| shape.min[d] - 0.5 * (count[d] * size[d] - (shape.max[d] - shape.min[d]))),
    };
    grid.check()?;
    let layers = Layers::new(shape, &grid, cx)?;
    let filled = AtomicUsize::new(0);
    shares::each_run(shape, &layers, &grid, cx, &|_, shares| {
        filled.fetch_add(shares.iter().filter(|s| in_part(s)).count(), Relaxed);
    })?;
    let cells = filled.into_inner();
    if cells == 0 {
        return bad("the part has no volume, or the cells are far larger than the part");
    }
    let thin = thin::thin(surface, shape, &grid, cx)?;
    Ok(Plan { grid, cells, thin })
}

fn center_of(grid: &Grid, cell: usize) -> Vec3 {
    let at = place_of(grid.cells, cell);
    [0, 1, 2].map(|d| grid.origin[d] + (at[d] as f64 + 0.5) * grid.size[d])
}

fn in_part(shares: &[f32; 8]) -> bool {
    shares.iter().any(|s| *s > 0.0)
}

/// Less of a cell or of its side than this may come from the single precision of a file. Neither a condition nor the
/// joint between two bodies hangs on it.
const SLIVER: f64 = 1e-4;

fn carries(shares: &[f32; 8]) -> bool {
    volume(shares) >= SLIVER
}

fn volume(shares: &[f32; 8]) -> f64 {
    shares.iter().map(|s| f64::from(*s)).sum::<f64>() / 8.0
}

/// Refuses a grid that does not hold the whole part.
fn shape_in(surface: &Surface, grid: &Grid, cx: &Context<'_>) -> Result<Shape, JobError> {
    grid.check()?;
    if grid.cells.iter().map(|c| *c as f64).product::<f64>() > MOST_CELLS {
        return bad("the grid has more than 20 million cells");
    }
    let shape = Shape::new(surface, cx)?;
    for d in 0..3 {
        let place = |x: f64| (x - grid.origin[d]) / grid.size[d];
        if !(place(shape.min[d]) >= -BEYOND && place(shape.max[d]) <= grid.cells[d] as f64 + BEYOND) {
            return bad("the part reaches beyond the grid");
        }
    }
    Ok(shape)
}

/// Puts the part and its conditions onto a grid. Refuses points that are no numbers and triangles without a point, as
/// the surface may come from the page. With a `symmetry`, zones count for their images as well, and no load goes there
/// into a void one.
pub fn place(
    surface: &Surface,
    grid: &Grid,
    material: Material,
    conditions: &[FaceCondition],
    symmetry: Option<&Symmetry>,
    cx: &Context<'_>,
) -> Result<Placed, JobError> {
    cx.check_cancelled()?;
    let shape = shape_in(surface, grid, cx)?;
    let conditions = Checked::new(conditions, &shape, cx)?;

    let layers = Layers::new(&shape, grid, cx)?;
    let mut inside = try_vec([0.0; 8], grid.cell_count())?;
    let parts = Parts::new(&mut inside);
    shares::each_run(&shape, &layers, grid, cx, &|first, shares| {
        // SAFETY: every run has its own cells and comes once.
        unsafe { parts.part(first, shares.len()) }.copy_from_slice(shares);
    })?;
    drop(layers);
    if !inside.iter().any(in_part) {
        return bad("the part has no volume");
    }

    let nodes = grid.node_count();
    let mut problem = Problem::new(material, grid.cell_count(), nodes)?;
    let spread = Spread::new(grid, &inside, cx);
    let mut acts = Acts::new(material.young, &conditions, &shape);
    let bolts = bolts(surface, &shape, &conditions, cx)?;
    let pockets = pockets(&bolts);
    let is_emptied = |cell| pockets.iter().any(|pocket| pocket.has(center_of(grid, cell)));
    for (n, (one, bolts)) in conditions.iter().zip(&bolts).enumerate() {
        let before = (problem.face_springs.len(), problem.contacts.len());
        cx.check_cancelled()?;
        let Checked { condition, place, .. } = one;
        match condition {
            FaceCondition::Fixed { components, .. } => {
                let corners = one.corners(&shape);
                add_springs(&spread, corners, place, held(*components), &mut problem.face_springs)?;
            }
            FaceCondition::Spring { stiffness, per, .. } => {
                let share = one.share(&shape, per);
                let stiffness = stiffness.map(|k| k * share);
                let corners = one.corners(&shape);
                add_springs(&spread, corners, place, stiffness, &mut problem.face_springs)?;
            }
            FaceCondition::Bolt { .. } => {
                let bolts = bolts.as_ref().expect("every bolt was found above");
                for (pieces, stiffness) in &bolts.bands {
                    let corners = pieces.iter().map(|(_, corners)| *corners);
                    add_springs(&spread, corners, place, *stiffness, &mut problem.face_springs)?;
                }
                for head in &bolts.heads {
                    let mut springs = vec![];
                    match &head.on {
                        Seat::OnFaces(pieces) => {
                            let corners = pieces.iter().map(|(_, corners)| *corners);
                            add_springs(&spread, corners, place, head.stiffness, &mut springs)?;
                        }
                        Seat::Sunk(sunk) => {
                            let corners = sunk.floor.iter().copied();
                            let home = |p| Ok(under_pocket(&spread, sunk, p));
                            let mut all = vec![];
                            add_springs_on(&spread, corners.clone(), &home, head.stiffness, &mut all)?;
                            let left = |p| {
                                let cell = under_pocket(&spread, sunk, p);
                                Ok(cell.filter(|c| !is_emptied(number(grid.cells, *c))))
                            };
                            add_springs_on(&spread, corners, &left, head.stiffness, &mut springs)?;
                            check_floor(&all, &springs, place)?;
                        }
                    }
                    add_contacts(&mut problem, springs, head.push)?;
                }
            }
            FaceCondition::BodyForce { force } => acts.weigh(n, &mut problem, *force),
            // They need to know what is held.
            FaceCondition::Force { .. } | FaceCondition::ForceAt { .. } | FaceCondition::Output { .. } => {}
            FaceCondition::Within { .. } => unreachable!("`Checked` has taken the spot off"),
            FaceCondition::ZoneIn { body, zone } => {
                let mut reached = false;
                for (cell, shares) in inside.iter().enumerate() {
                    if cell % CHUNK == 0 {
                        cx.check_cancelled()?;
                    }
                    if in_part(shares) && body.has(center_of(grid, cell)) {
                        problem.zones[cell] = *zone;
                        reached = true;
                    }
                }
                if !reached {
                    return bad(reaches_nothing(place));
                }
            }
            FaceCondition::ZoneInside { surface, zone } => {
                let mut reached = false;
                Enclosed::new(surface, place, cx)?.cells(grid, cx, &mut |cell| {
                    if in_part(&inside[cell]) {
                        problem.zones[cell] = *zone;
                        reached = true;
                    }
                })?;
                if !reached {
                    return bad(reaches_nothing(place));
                }
            }
            FaceCondition::Zone {
                depth, straight, zone, ..
            } => {
                let mut reached = false;
                let corners = |n| one.piece(&shape, n).map(|p| sub(p, grid.origin));
                Reach::new(one.count(), &corners, *depth, *straight, grid.origin, cx)?.cells(
                    grid,
                    cx,
                    &mut |cell| {
                        if in_part(&inside[cell]) {
                            problem.zones[cell] = *zone;
                            reached = true;
                        }
                    },
                )?;
                if !reached {
                    return bad(format!(
                        "{place} reaches nothing: no center of a cell in the part is that close to its faces; make it deeper or the cells smaller"
                    ));
                }
            }
        }
        acts.add_new_springs(n, &problem, before, |cell| acts::corners_of(grid, cell))?;
    }
    if !pockets.is_empty() {
        for (cell, zone) in problem.zones.iter_mut().enumerate() {
            if in_part(&inside[cell]) && is_emptied(cell) {
                *zone = Zone::Void;
            }
        }
    }
    if let Some(symmetry) = symmetry {
        symmetry.join_zones(grid, &mut problem.zones)?;
    }
    add_loads(&spread, &conditions, &shape, &mut problem, &mut acts, cx)?;
    if acts.weighs() {
        match Groups::new(grid, &inside, &problem, cx)?.weightless(&inside) {
            Ok(cells) => problem.weightless = cells,
            Err(JobError::BadInput(message)) => acts.refuse_loose(&problem, message)?,
            Err(other) => return Err(other),
        }
    }
    if grid.cells[2] == 1 && problem.contacts.is_empty() && is_held_along_z(&shape, &conditions) {
        problem
            .fixed
            .iter_mut()
            .skip(2)
            .step_by(3)
            .for_each(|held| *held = true);
        problem
            .face_springs
            .iter_mut()
            .for_each(|spring| spring.stiffness[2] = 0.0);
        acts.free_along_z();
        problem.face_springs.retain(|spring| spring.stiffness != [0.0; 3]);
    }
    Ok(Placed { inside, problem, acts })
}

/// The cosine of the angle to z below which a triangle counts as a part of an upright wall
const UPRIGHT: f64 = 1e-6;

/// Whether every face is held along z, apart from upright walls. Then nothing in a single layer of cells moves along z,
/// which the nodes can hold exactly.
fn is_held_along_z(shape: &Shape, conditions: &[Checked<'_>]) -> bool {
    let mut held = vec![false; shape.triangles.len()];
    for one in conditions {
        if let (FaceCondition::Fixed { components, .. }, None) = (one.condition, &one.spot)
            && components[2]
        {
            one.triangles.iter().for_each(|t| held[*t as usize] = true);
        }
    }
    let upright = |[a, b, c]: [Vec3; 3]| {
        let across = cross(sub(b, a), sub(c, a));
        across[2].abs() <= UPRIGHT * length(across)
    };
    held.iter()
        .zip(&shape.triangles)
        .all(|(held, corners)| *held || upright(*corners))
}

fn held(components: [bool; 3]) -> [f64; 3] {
    components.map(|held| if held { f64::INFINITY } else { 0.0 })
}

/// Each with the number of its triangle in the [`Shape`].
type Pieces = Vec<(u32, [Vec3; 3])>;

/// The cell behind the floor of a pocket at `p`, the last one along the axis with its center not in the height of the
/// pocket; `None` where the part has nothing there. In numbers of cells.
fn under_pocket(spread: &Spread<'_>, sunk: &Sunk, p: Vec3) -> Option<Cell> {
    let Grid { cells, size, origin } = *spread.grid;
    if !(0..3).all(|d| d == sunk.axis || (0.0..=cells[d] as f64).contains(&p[d])) {
        return None;
    }
    let mut cell = [0, 1, 2].map(|d| (p[d].max(0.0) as usize).min(cells[d] - 1));
    let center = |k: usize| origin[sunk.axis] + (k as f64 + 0.5) * size[sunk.axis];
    let k = &mut cell[sunk.axis];
    if sunk.is_beyond(center(*k)) {
        *k = if sunk.is_up() { k.checked_sub(1)? } else { *k + 1 };
    }
    (cell[sunk.axis] < cells[sunk.axis] && carries(&spread.inside[number(cells, cell)])).then_some(cell)
}

fn add_springs(
    spread: &Spread<'_>,
    triangles: impl Iterator<Item = [Vec3; 3]> + Clone,
    place: &str,
    stiffness: [f64; 3],
    springs: &mut Vec<FaceSpring>,
) -> Result<(), JobError> {
    let home = |p| spread.home(p, place).map(Some);
    add_springs_on(spread, triangles, &home, stiffness, springs)
}

/// One for every cell that `home` gives, in the order of the cells.
fn add_springs_on(
    spread: &Spread<'_>,
    triangles: impl Iterator<Item = [Vec3; 3]> + Clone,
    home: &spread::Home<'_>,
    stiffness: [f64; 3],
    springs: &mut Vec<FaceSpring>,
) -> Result<(), JobError> {
    const NONE: u32 = u32::MAX;
    // The number of the spring of every cell. Found first, so that the list of the large springs needs no more memory
    // than in the end.
    let mut at = try_vec(NONE, spread.inside.len())?;
    let mut reached = 0;
    spread.over(triangles.clone(), home, &mut |cell, _, _| {
        let at = &mut at[number(spread.grid.cells, cell)];
        reached += usize::from(*at == NONE);
        *at = 0;
        Ok(())
    })?;
    make_room(springs, reached)?;
    for (cell, at) in at.iter_mut().enumerate().filter(|(_, at)| **at != NONE) {
        *at = springs.len() as u32;
        let shape = [0.0; 36];
        springs.push(FaceSpring { cell, shape, stiffness });
    }
    spread.over(triangles, home, &mut |cell, weights, area| {
        let at = at[number(spread.grid.cells, cell)];
        for ((i, j), entry) in PAIRS.into_iter().zip(&mut springs[at as usize].shape) {
            *entry += area * weights[i] * weights[j];
        }
        Ok(())
    })
}

impl FaceCondition {
    fn load(&self, output: bool) -> Option<(&[f64; 3], &Per)> {
        match self {
            Self::Force { force, per, .. } if !output && *force != [0.0; 3] => Some((force, per)),
            Self::ForceAt { force, .. } if !output && *force != [0.0; 3] => Some((force, &Per::Total)),
            Self::Output { direction, .. } if output => Some((direction, &Per::Total)),
            _ => None,
        }
    }

    fn aim(&self) -> Option<Aim> {
        match self {
            Self::Force { aim, .. } => *aim,
            _ => None,
        }
    }
}

/// Comes after all springs: a force needs something to rest on.
fn add_loads(
    spread: &Spread<'_>,
    conditions: &[Checked<'_>],
    shape: &Shape,
    problem: &mut Problem,
    acts: &mut Acts,
    cx: &Context<'_>,
) -> Result<(), JobError> {
    let loads = |output| {
        conditions
            .iter()
            .enumerate()
            .filter_map(move |(n, one)| one.condition.load(output).map(|(load, per)| (n, one, load, per)))
    };
    if loads(false).chain(loads(true)).next().is_none() {
        return Ok(());
    }
    // The solver cannot notice a force on a held face: no node is held.
    let mut held = try_vec([false; 3], shape.triangles.len())?;
    for one in conditions {
        if let (FaceCondition::Fixed { components, .. }, None) = (one.condition, &one.spot) {
            for t in &one.triangles {
                (0..3).for_each(|c| held[*t as usize][c] |= components[c]);
            }
        }
    }
    let does = |(_, one, load, _): (usize, &Checked<'_>, &[f64; 3], &Per)| {
        let mut axes = one.condition.aim().map_or(load.map(|f| f != 0.0), Aim::axes);
        if let FaceCondition::ForceAt { at, .. } = one.condition {
            let arm = sub(*at, acts::center(one, shape));
            // Its moment pushes the faces across the force as well.
            if length(cross(arm, *load)) > ROUNDING * length(sub(shape.max, shape.min)) * length(*load) {
                axes = [true; 3];
            }
        }
        let in_held_spot = |t: &u32, c: usize| {
            conditions
                .iter()
                .any(|other| match (other.condition, &other.spot, &one.spot) {
                    (FaceCondition::Fixed { components, .. }, Some((there, _)), Some((spot, _))) => {
                        components[c] && there.covers(spot) && other.triangles.binary_search(t).is_ok()
                    }
                    _ => false,
                })
        };
        let free = |t: &u32| (0..3).any(|c| axes[c] && !held[*t as usize][c] && !in_held_spot(t, c));
        one.reached().iter().any(|t| free(t) && shape.area(&[*t]) > 0.0)
    };
    let in_vain = |output| loads(output).count() > 0 && !loads(output).any(does);
    if in_vain(false) {
        return bad("all forces act on faces that are held in their direction, where they do nothing");
    }
    if in_vain(true) {
        return bad("the output is on faces that are held in its direction, so it cannot move");
    }

    let grid = spread.grid;
    let groups = Groups::new(grid, spread.inside, problem, cx)?;
    let nodes = grid.cells.map(|c| c + 1);
    if loads(true).next().is_some() {
        problem.output = try_vec(0.0, problem.load.len())?;
    }
    for (to, output) in [(&mut problem.load, false), (&mut problem.output, true)] {
        for (n, one, load, per) in loads(output) {
            let Checked { condition, place, .. } = one;
            let carrier = |p| {
                let carrier = groups.carrier(spread.home(p, place)?, p);
                carrier.map(Some).or_else(|axis| {
                    bad(format!(
                        "{place} acts on a body that nothing holds in the {axis} direction: add a support to it"
                    ))
                })
            };
            let is_void = |cell| problem.zones[number(grid.cells, cell)] == Zone::Void;
            let (mut left, mut lost) = (0.0, false);
            spread.over(one.corners(shape), &carrier, &mut |cell, _, area| {
                if is_void(cell) {
                    lost = true;
                } else {
                    left += area;
                }
                Ok(())
            })?;
            if left == 0.0 {
                return bad(all_void(place));
            }
            let share = match per {
                Per::Total if lost => 1.0 / left,
                _ => one.share(shape, per),
            };
            let each = |visit: &mut dyn FnMut(usize, f64)| {
                spread.over(one.corners(shape), &carrier, &mut |cell, weights, area| {
                    if is_void(cell) {
                        return Ok(());
                    }
                    for (corner, weight) in weights.iter().enumerate() {
                        let node = number(nodes, [0, 1, 2].map(|d| cell[d] + (corner >> d & 1)));
                        visit(node, area * weight);
                    }
                    Ok(())
                })
            };
            let mut spread = try_vec(0.0, grid.node_count())?;
            each(&mut |node, weight| spread[node] += share * weight)?;
            let reached = spread.iter().enumerate().filter(|(_, weight)| **weight != 0.0);
            let mut weights = room_for(reached.clone().count())?;
            weights.extend(reached.map(|(node, weight)| (node as u32, *weight)));
            if let Some(aim) = condition.aim() {
                problem.turning.push(Turning {
                    spread,
                    force: *load,
                    aim,
                });
            } else if !matches!(condition, FaceCondition::ForceAt { .. }) {
                each(&mut |node, weight| {
                    for (c, load) in load.iter().enumerate() {
                        to[3 * node + c] += load * share * weight;
                    }
                })?;
            }
            let mut on = acts::load(weights, *load);
            if let FaceCondition::ForceAt { at, .. } = condition {
                let place_of = |node| {
                    let steps = place_of(nodes, node as usize);
                    [0, 1, 2].map(|d| grid.origin[d] + steps[d] as f64 * grid.size[d])
                };
                on = on.acting_at(*at, place_of, place)?;
                on.add_to(to);
            }
            acts.set(n, on);
        }
    }
    Ok(())
}

fn reaches_nothing(place: &str) -> String {
    format!("{place} reaches nothing: no center of a cell of the part lies in it")
}

fn all_void(place: &str) -> String {
    format!("{place} acts only on faces in a void zone, where there is nothing to act on")
}

/// A condition whose numbers are sound.
struct Checked<'a> {
    condition: &'a FaceCondition,
    triangles: Vec<u32>,
    /// With what it leaves of the triangles.
    spot: Option<(Spot, Pieces)>,
    place: String,
}

impl Checked<'_> {
    fn count(&self) -> usize {
        self.spot
            .as_ref()
            .map_or(self.triangles.len(), |(_, pieces)| pieces.len())
    }

    fn piece(&self, shape: &Shape, n: u32) -> [Vec3; 3] {
        match &self.spot {
            Some((_, pieces)) => pieces[n as usize].1,
            None => shape.triangles[self.triangles[n as usize] as usize],
        }
    }

    fn corners<'s>(&'s self, shape: &'s Shape) -> impl Iterator<Item = [Vec3; 3]> + Clone + 's {
        (0..self.count() as u32).map(|n| self.piece(shape, n))
    }

    /// The triangles that it acts on, wholly or partly.
    fn reached(&self) -> Vec<u32> {
        let Some((_, pieces)) = &self.spot else {
            return self.triangles.clone();
        };
        let mut reached: Vec<u32> = pieces.iter().map(|(t, _)| *t).collect();
        reached.dedup();
        reached
    }

    /// What a value counts for on each unit of area.
    fn share(&self, shape: &Shape, per: &Per) -> f64 {
        match per {
            Per::Total => 1.0 / area(self.corners(shape)),
            Per::Area => 1.0,
        }
    }
}

fn area(triangles: impl Iterator<Item = [Vec3; 3]>) -> f64 {
    let twice = |[a, b, c]: [Vec3; 3]| length(cross(sub(b, a), sub(c, a)));
    0.5 * triangles.map(twice).sum::<f64>()
}

impl<'a> Checked<'a> {
    fn new(conditions: &'a [FaceCondition], shape: &Shape, cx: &Context<'_>) -> Result<Vec<Self>, JobError> {
        let mut order = try_vec(0, shape.ids.len())?;
        for (at, id) in shape.ids.iter().enumerate() {
            order[*id as usize] = at as u32;
        }
        let one = |(number, condition): (usize, &'a FaceCondition)| {
            cx.check_cancelled()?;
            let good = |x: &f64| x.is_finite() && *x >= 0.0;
            let (condition, spot) = match condition {
                FaceCondition::Within { spot, condition } => (&**condition, Some(*spot)),
                whole => (whole, None),
            };
            let without_faces = match condition {
                FaceCondition::ZoneIn { body, .. } => {
                    Some(("zone", body.is_sound(), "its body needs a place and a size"))
                }
                // Its surface is checked where it is used.
                FaceCondition::ZoneInside { .. } => Some(("zone", true, "")),
                FaceCondition::BodyForce { force } => {
                    let is_sound = force.iter().all(|f| f.is_finite());
                    Some(("body force", is_sound, "the force is not a number"))
                }
                _ => None,
            };
            if let Some((what, is_sound, wrong)) = without_faces {
                let place = format!("condition {} ({what})", number + 1);
                if spot.is_some() {
                    return bad(format!("{place}: a spot needs faces"));
                }
                if !is_sound {
                    return bad(format!("{place}: {wrong}"));
                }
                return Ok(Self {
                    condition,
                    triangles: vec![],
                    spot: None,
                    place,
                });
            }
            let (what, triangles, wrong) = match condition {
                FaceCondition::Fixed { triangles, components } => (
                    "support",
                    triangles,
                    (!components.contains(&true)).then_some("it holds no direction"),
                ),
                FaceCondition::Force { triangles, force, .. } => (
                    "force",
                    triangles,
                    (!force.iter().all(|f| f.is_finite())).then_some("the force is not a number"),
                ),
                FaceCondition::ForceAt { triangles, force, at } => (
                    "force",
                    triangles,
                    (!force.iter().chain(at).all(|x| x.is_finite()))
                        .then_some("the force or the place it acts at is not a number"),
                ),
                FaceCondition::Output { triangles, direction } => (
                    "output",
                    triangles,
                    (!direction.iter().all(|x| x.is_finite()) || *direction == [0.0; 3])
                        .then_some("it needs a direction"),
                ),
                FaceCondition::Spring {
                    triangles, stiffness, ..
                } => (
                    "spring",
                    triangles,
                    (!stiffness.iter().all(good)).then_some("a spring needs a stiffness of zero or more"),
                ),
                FaceCondition::Bolt { triangles, head, ends } => (
                    "bolt",
                    triangles,
                    if !ends.contains(&true) {
                        Some("nothing pushes at either end")
                    } else if !head.is_none_or(|d| good(&d)) {
                        Some("the diameter of the head must be positive")
                    } else {
                        None
                    },
                ),
                FaceCondition::Zone { triangles, depth, .. } => (
                    "zone",
                    triangles,
                    (!(good(depth) && *depth > 0.0)).then_some("the depth must be positive"),
                ),
                FaceCondition::Within { .. } => {
                    return bad(format!("condition {}: a spot in a spot", number + 1));
                }
                FaceCondition::ZoneIn { .. } | FaceCondition::ZoneInside { .. } | FaceCondition::BodyForce { .. } => {
                    unreachable!("has no faces and is done")
                }
            };
            let place = format!("condition {} ({what})", number + 1);
            let wrong = wrong.or(spot.and_then(|spot| match (condition, spot) {
                (FaceCondition::Bolt { .. }, Spot::Ball { .. }) => Some("a bolt needs the wall of its hole all around"),
                _ => spot.fault(),
            }));
            if let Some(wrong) = wrong {
                return bad(format!("{place}: {wrong}"));
            }
            if triangles.is_empty() {
                return bad(format!("{place} has no faces"));
            }
            let mut own = room_for(triangles.len())?;
            for t in triangles {
                match order.get(*t as usize) {
                    Some(at) => own.push(*at),
                    None => return bad(format!("{place}: the part has no triangle {t}")),
                }
            }
            own.sort_unstable();
            own.dedup();
            // Also when it is too small for a number: a total could not be divided by it.
            if !shape.area(&own).is_normal() {
                return bad(format!("{place}: its faces have no area"));
            }
            let spot = match spot {
                Some(spot) => Some((spot, spot.pieces(shape, &own)?)),
                None => None,
            };
            if let Some((_, pieces)) = &spot
                && !area(pieces.iter().map(|(_, corners)| *corners)).is_normal()
            {
                return bad(format!("{place}: its circle or stretch does not reach its faces"));
            }
            Ok(Self {
                condition,
                triangles: own,
                spot,
                place,
            })
        };
        conditions.iter().enumerate().map(one).collect()
    }
}
