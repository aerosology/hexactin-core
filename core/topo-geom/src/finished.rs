//! A finished part in a grid of cubes, solid where its density exceeds a level: its slowest vibrations, and how many times a load it carries before it
//! buckles. Only the cells with material are computed, and of a symmetric part a share.

mod around;

use crate::place::{Allowed, FaceCondition, Placed, Together, place, symmetries, turns};
use crate::run::PartInGrid;
use crate::scan::bad;
use around::Around;
use topo_core::accelerator::Accelerator;
use topo_core::discretization::{Grid, number, place as at_place};
use topo_core::finished::buckling::{self, Buckling};
use topo_core::finished::vibrations::{self, Vibrations};
use topo_core::grid::{nodes_of, shares_of_cells};
use topo_core::job::{Context, JobError, try_collect, try_vec};
use topo_core::masses::Component;
use topo_core::opt::{Near, Optimization};
use topo_core::problem::{self, Parameters, Problem};
use topo_core::symmetry::{Loads, Mirrored, Symmetry, Turn};

/// Densities further apart are not images of each other: those of one that is computed by half are equal, those of a mesh of its own nearly so.
const SAME: f64 = 1e-5;
/// Three are usual: a part that buckles first here may do so there as well.
const BUCKLINGS: usize = 3;
const VIBRATIONS: usize = 6;

pub struct FinishedPart {
    /// Of which the symmetry is found here, whatever is chosen
    pub part: PartInGrid,
    /// Which of its loads acts, counted from 0
    pub load: usize,
    /// Of each node of the grid
    pub density: Vec<f64>,
    pub level: f64,
}

/// What an analysis needs that no design is made with
fn parameters(grid: &Grid) -> Parameters {
    Parameters {
        volume_fraction: 1.0,
        penalty: 3.0,
        epsilon: 1e-6,
        filter_radius: 1.5 * grid.size[0],
        move_limit: 1.0,
        beta_interval: 1,
        beta_max: 1.0,
        max_iterations: 1,
        tolerance: 1.0,
        max_compliance: None,
        max_displacement: None,
        max_stress: None,
        least_frequency: None,
        conservatism: None,
        bending_modes: false,
        solver_tolerance: None,
    }
}

fn is_bolt(condition: &FaceCondition) -> bool {
    match condition {
        FaceCondition::Within { condition, .. } => is_bolt(condition),
        _ => matches!(condition, FaceCondition::Bolt { .. }),
    }
}

/// Whether the densities are the same on both sides of the middle along `axis`, with a border between cells there
fn is_mirrored(density: &[f64], cells: [usize; 3], axis: usize) -> bool {
    let count = cells.map(|n| n + 1);
    let image = |node: usize| {
        let mut at = at_place(count, node);
        at[axis] = cells[axis] - at[axis];
        density[number(count, at)]
    };
    let same = |(node, own): (usize, &f64)| (own - image(node)).abs() <= SAME;
    cells[axis].is_multiple_of(2) && density.iter().enumerate().all(same)
}

impl FinishedPart {
    fn check(&self) -> Result<(), JobError> {
        self.part.grid.check()?;
        if self.density.len() != self.part.grid.node_count() || !self.density.iter().all(|x| x.is_finite()) {
            return bad("the density does not fit the grid");
        }
        if self.load >= self.part.together.len().max(1) {
            return bad(&format!("there is no load {}", self.load));
        }
        Ok(())
    }

    /// The planes on both sides of which part, density and supports are the same, and each load of `together` is the same as well, or reversed if it
    /// `may_reverse`
    fn planes(&self, together: &[Vec<usize>], may_reverse: bool, cx: &Context<'_>) -> Result<Vec<usize>, JobError> {
        let mut planes: Vec<usize> = (0..3)
            .filter(|d| is_mirrored(&self.density, self.part.grid.cells, *d))
            .collect();
        // What a bolt touches is only known for the whole part.
        if planes.is_empty() || self.has_bolts() {
            return Ok(vec![]);
        }
        let allowed = symmetries(&self.part.surface, &self.part.conditions, together, cx)?;
        let keeps = |turn: Turn| {
            let own = turns().into_iter().zip(allowed).find(|(one, _)| *one == turn);
            own.is_some_and(|(_, allowed)| match allowed {
                Allowed::ByAll => true,
                Allowed::Reversing | Allowed::ByEach => may_reverse,
                Allowed::No | Allowed::ByPart => false,
            })
        };
        planes.retain(|d| keeps(Turn::mirror(*d)));
        Ok(planes)
    }

    fn has_bolts(&self) -> bool {
        self.part.conditions.iter().any(is_bolt)
    }

    /// The share of the part beside these `planes`, on which the loads `groups` act
    fn share(
        &self,
        planes: &[usize],
        groups: &[Vec<usize>],
        card: Option<Box<dyn Accelerator>>,
        cx: &Context<'_>,
    ) -> Result<Share, JobError> {
        let PartInGrid {
            surface,
            grid,
            material,
            conditions,
            swinging,
            ..
        } = &self.part;
        let kind = |kind: usize| -> Mirrored {
            let place = |d: usize| planes.iter().position(|plane| *plane == d);
            [0, 1, 2].map(|d| {
                place(d).map(|n| match kind >> n & 1 {
                    0 => Loads::Kept,
                    _ => Loads::Reversed,
                })
            })
        };
        let kinds: Vec<Mirrored> = (0..1 << planes.len()).map(kind).collect();
        let turns: Vec<Turn> = planes.iter().map(|d| Turn::mirror(*d)).collect();
        let symmetry = Symmetry::new(&turns, [0, 1, 2].map(|d| planes.contains(&d)));
        let together = Together {
            groups,
            weights: &[],
            worst: false,
            swinging: swinging.as_ref(),
        };
        let placed = place(
            surface,
            grid,
            *material,
            &together.with_pulls(conditions),
            Some(&symmetry),
            cx,
        );
        let Placed {
            inside,
            mut problem,
            mut acts,
        } = placed.map_err(|why| Together::told(conditions, why))?;
        together.split(conditions, &mut acts, &mut problem)?;
        let share = Grid {
            cells: symmetry.computed(grid.cells),
            ..*grid
        };
        let of_share = |node| {
            let at = at_place(share.cells.map(|n| n + 1), node);
            self.density[number(grid.cells.map(|n| n + 1), at)]
        };
        let density: Vec<f64> = try_collect((0..share.node_count()).map(of_share))?;
        let swinging = problem.swinging.take();
        if let Some(problem::Swinging { carried, .. }) = &swinging {
            self.join_loads(&mut problem, carried, &inside)?;
        }
        let loads = problem.load.len() / (3 * grid.node_count());
        if loads < kinds.len() {
            problem.load = problem.load.repeat(kinds.len().div_ceil(loads));
        }
        let reversed = |load: usize| kinds[load % kinds.len()].map(|like| like == Some(Loads::Reversed));
        let symmetry = symmetry.with_reversed((0..loads.max(kinds.len())).map(reversed).collect());
        // A cell with a solid corner counts, however thin the strut is.
        let solid = |rho: &f64| if *rho > self.level { 8.0 } else { 0.0 };
        let near = Near::Material {
            physical: try_collect(density.iter().map(solid))?,
            // No further cell
            reach: 0.5 * grid.size[0],
            goes_on: false,
        };
        let mut job = Optimization::near_material(grid, inside, problem, &symmetry, parameters(grid), None, near)?;
        if let Some(card) = card {
            job.accelerate(card);
        }
        Ok(Share {
            job,
            grid: share,
            kinds,
            density,
            symmetry,
            swinging,
        })
    }

    /// The loads of a part that swings only say which bodies count: those that carry something, or all if nothing but its weight acts. So one of
    /// them all will do, unless bolts need to know the load.
    fn join_loads(&self, problem: &mut Problem, carried: &[Component], inside: &[[f32; 8]]) -> Result<(), JobError> {
        let size = 3 * self.part.grid.node_count();
        let mut carries = try_vec(0.0, size)?;
        for (node, share) in carried.iter().flat_map(|one| &one.shares) {
            carries[3 * *node as usize] = f64::from(u8::from(*share > 0.0));
        }
        if self.has_bolts() {
            problem.load.extend(carries);
            if problem.body_force.len() > 1 {
                problem.body_force.push([0.0; 3]);
            }
            return Ok(());
        }
        for load in problem.load.chunks_exact(size) {
            let most = load.iter().fold(0.0, |most: f64, f| most.max(f.abs()));
            let shares = load.iter().map(|f| if most > 0.0 { f.abs() / most } else { 0.0 });
            carries
                .iter_mut()
                .zip(shares)
                .for_each(|(to, share)| *to = share.max(*to));
        }
        let weighs = !std::mem::take(&mut problem.body_force).is_empty();
        if weighs || carries.iter().all(|f| *f == 0.0) {
            let at_part = nodes_of(&self.part.grid, &shares_of_cells(inside)?)?;
            let counts = at_part
                .iter()
                .zip(&self.density)
                .map(|(at, rho)| *at && *rho > self.level);
            for (to, _) in carries
                .as_chunks_mut::<3>()
                .0
                .iter_mut()
                .zip(counts)
                .filter(|(_, counts)| *counts)
            {
                *to = [1.0; 3];
            }
        }
        problem.load = carries;
        Ok(())
    }

    pub fn buckling(
        mut self,
        card: Option<Box<dyn Accelerator>>,
        cx: &Context<'_>,
    ) -> Result<Find<Buckling>, JobError> {
        self.check()?;
        self.part.swinging = None;
        let together = &self.part.together;
        let load = together.get(self.load).map_or(vec![], |own| vec![own.clone()]);
        let Share {
            job,
            grid,
            kinds,
            density,
            symmetry,
            ..
        } = self.share(&self.planes(&load, false, cx)?, &load, card, cx)?;
        let on = (grid, self.part.material);
        Ok(Find {
            search: Buckling::new(cx, job, on, kinds, (density, self.level), BUCKLINGS)?,
            grid: self.part.grid,
            symmetry,
            solved: 0.0,
        })
    }

    /// With the masses of `part.swinging`
    pub fn vibrations(
        self,
        card: Option<Box<dyn Accelerator>>,
        cx: &Context<'_>,
    ) -> Result<Find<Vibrations>, JobError> {
        self.check()?;
        let PartInGrid { together, swinging, .. } = &self.part;
        let Some(masses) = swinging else {
            return bad("the mass per volume is missing");
        };
        masses.check()?;
        let planes = match masses.masses[..] {
            [] => self.planes(together, true, cx)?,
            _ => vec![],
        };
        let Share {
            job,
            grid,
            kinds,
            density,
            symmetry,
            swinging,
        } = self.share(&planes, together, card, cx)?;
        let Some(swinging) = swinging else {
            return bad("the mass per volume is missing");
        };
        // What bolts touch depends on the load.
        let first = if self.has_bolts() { self.load } else { 0 };
        let density = (density, self.level);
        Ok(Find {
            search: Vibrations::new(cx, job, grid, (kinds, first), density, &swinging, VIBRATIONS)?,
            grid: self.part.grid,
            symmetry,
            solved: 0.0,
        })
    }
}

struct Share {
    /// Of which the loads from the first on stand for the `kinds`
    job: Optimization,
    grid: Grid,
    kinds: Vec<Mirrored>,
    density: Vec<f64>,
    symmetry: Symmetry,
    swinging: Option<problem::Swinging>,
}

pub struct Find<S> {
    search: S,
    /// The whole one
    grid: Grid,
    symmetry: Symmetry,
    /// So many forces
    solved: f64,
}

#[derive(Clone, Debug)]
pub struct Bucklings {
    /// The smallest factor first
    pub all: Vec<Buckled>,
    /// As [`Buckling::at_most`]
    pub at_most: Option<f64>,
}

/// As [`buckling::Buckled`], for each node of the whole grid: around the part its movement and strain go on as its side moves, as its smooth surface
/// lies beyond its nodes in places.
#[derive(Clone, Debug)]
pub struct Buckled {
    pub factor: f64,
    pub shape: Vec<[f32; 3]>,
    pub strain: Vec<f32>,
    pub thickness: Option<f64>,
}

/// As [`vibrations::Vibration`], with a shape as in [`Buckled`]
#[derive(Clone, Debug)]
pub struct Vibration {
    pub frequency: f64,
    pub shape: Vec<[f32; 3]>,
    pub moving: [f64; 3],
}

impl Find<Buckling> {
    /// Solves for one force.
    pub fn step(&mut self, cx: &Context<'_>) -> Result<Option<Bucklings>, JobError> {
        self.solved += 1.0;
        let Some(found) = self.search.step(cx)? else {
            return Ok(None);
        };
        let around = Around::new(&self.grid, &self.symmetry, self.search.nodes())?;
        let whole = |one: buckling::Buckled| {
            Ok(Buckled {
                factor: one.factor,
                shape: around.movement(one.shape.as_chunks::<3>().0, one.kind)?,
                strain: around.values(&one.strain)?,
                thickness: one.thickness,
            })
        };
        Ok(Some(Bucklings {
            all: found.into_iter().map(whole).collect::<Result<_, JobError>>()?,
            at_most: self.search.at_most(),
        }))
    }

    pub fn fraction(&self) -> f64 {
        self.solved / (self.solved + 30.0)
    }
}

impl Find<Vibrations> {
    /// Solves for one force. At the end the slowest first
    pub fn step(&mut self, cx: &Context<'_>) -> Result<Option<Vec<Vibration>>, JobError> {
        self.solved += 1.0;
        let Some(found) = self.search.step(cx)? else {
            return Ok(None);
        };
        let around = Around::new(&self.grid, &self.symmetry, self.search.nodes())?;
        let whole = |one: vibrations::Vibration| {
            Ok(Vibration {
                frequency: one.frequency,
                shape: around.movement(one.shape.as_chunks::<3>().0, one.kind)?,
                moving: one.moving,
            })
        };
        found.into_iter().map(whole).collect::<Result<_, JobError>>().map(Some)
    }

    pub fn fraction(&self) -> f64 {
        self.solved / (self.solved + 20.0)
    }
}
