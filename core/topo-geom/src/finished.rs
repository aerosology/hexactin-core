//! A finished part in a grid of cubes, solid where its density exceeds a level: how many times a load it carries before it buckles. Only the cells
//! with material are computed, and of a symmetric part a share.

mod around;

use crate::place::{Allowed, FaceCondition, Placed, Together, place, symmetries, turns};
use crate::run::PartInGrid;
use crate::scan::bad;
use around::Around;
use topo_core::accelerator::Accelerator;
use topo_core::buckling::{Buckled, Buckling};
use topo_core::discretization::{Grid, number, place as at_place};
use topo_core::job::{Context, JobError, try_collect};
use topo_core::opt::{Near, Optimization};
use topo_core::problem::Parameters;
use topo_core::symmetry::{Loads, Mirrored, Symmetry, Turn};

/// Densities further apart are not images of each other: those of one that is computed by half are equal, those of a mesh of its own nearly so.
const SAME: f64 = 1e-5;
/// Three are usual: a part that buckles first here may do so there as well.
const WANTED: usize = 3;
/// Usual numbers of forces that are solved for, for the progress
const FORCES: f64 = 60.0;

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

    /// The planes on both sides of which part, density, supports and load are the same
    fn planes(&self, together: &[Vec<usize>], cx: &Context<'_>) -> Result<Vec<usize>, JobError> {
        let mut planes: Vec<usize> = (0..3)
            .filter(|d| is_mirrored(&self.density, self.part.grid.cells, *d))
            .collect();
        // What a bolt touches is only known for the whole part.
        if planes.is_empty() || self.part.conditions.iter().any(is_bolt) {
            return Ok(vec![]);
        }
        let allowed = symmetries(&self.part.surface, &self.part.conditions, together, cx)?;
        let keeps = |turn: Turn| {
            turns()
                .iter()
                .zip(allowed)
                .any(|(one, allowed)| *one == turn && allowed == Allowed::ByAll)
        };
        planes.retain(|d| keeps(Turn::mirror(*d)));
        Ok(planes)
    }

    pub fn buckling(self, card: Option<Box<dyn Accelerator>>, cx: &Context<'_>) -> Result<FindBuckling, JobError> {
        self.check()?;
        let Self {
            part,
            load,
            density,
            level,
        } = &self;
        let PartInGrid {
            surface,
            grid,
            material,
            conditions,
            together,
            ..
        } = part;
        let load = together.get(*load).map_or(vec![], |own| vec![own.clone()]);
        let planes = self.planes(&load, cx)?;
        let kinds: Vec<Mirrored> = (0..1usize << planes.len())
            .map(|kind| {
                let mut like = [None; 3];
                for (n, d) in planes.iter().enumerate() {
                    like[*d] = Some(if kind >> n & 1 == 0 {
                        Loads::Kept
                    } else {
                        Loads::Reversed
                    });
                }
                like
            })
            .collect();
        let turns: Vec<Turn> = planes.iter().map(|d| Turn::mirror(*d)).collect();
        let symmetry = Symmetry::new(&turns, [0, 1, 2].map(|d| planes.contains(&d)));
        let reversed = kinds.iter().map(|like| like.map(|like| like == Some(Loads::Reversed)));
        let symmetry = symmetry.with_reversed(reversed.collect());
        let Placed {
            inside,
            mut problem,
            mut acts,
        } = place(surface, grid, *material, conditions, Some(&symmetry), cx)?;
        let of_all = Together {
            groups: &load,
            weights: &[],
            worst: false,
            swinging: None,
        };
        of_all.split(conditions, &mut acts, &mut problem)?;
        problem.load = problem.load.repeat(kinds.len());
        let share = Grid {
            cells: symmetry.computed(grid.cells),
            ..*grid
        };
        let of_share = |node| density[number(grid.cells.map(|n| n + 1), at_place(share.cells.map(|n| n + 1), node))];
        let density: Vec<f64> = try_collect((0..share.node_count()).map(of_share))?;
        // A cell with a solid corner counts, however thin the strut is.
        let solid = |rho: &f64| if *rho > *level { 8.0 } else { 0.0 };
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
        let search = Buckling::new(cx, job, (share, *material), kinds, (density, *level), WANTED)?;
        Ok(FindBuckling {
            search,
            grid: *grid,
            symmetry,
            solved: 0,
        })
    }
}

pub struct FindBuckling {
    search: Buckling,
    grid: Grid,
    symmetry: Symmetry,
    solved: usize,
}

#[derive(Clone, Debug)]
pub struct Found {
    /// The smallest factor first, with a movement and a strain for each node of the whole grid: around the part they go on as its side moves, as its
    /// smooth surface lies beyond its nodes in places.
    pub bucklings: Vec<Shown>,
    /// As [`Buckling::at_most`]
    pub at_most: Option<f64>,
}

#[derive(Clone, Debug)]
pub struct Shown {
    pub factor: f64,
    pub shape: Vec<[f32; 3]>,
    pub strain: Vec<f32>,
    pub thickness: Option<f64>,
}

impl FindBuckling {
    /// Solves for one force.
    pub fn step(&mut self, cx: &Context<'_>) -> Result<Option<Found>, JobError> {
        self.solved += 1;
        let Some(found) = self.search.step(cx)? else {
            return Ok(None);
        };
        let around = Around::new(&self.grid, &self.symmetry, self.search.nodes())?;
        let shown = |Buckled {
                         factor,
                         kind,
                         shape,
                         strain,
                         thickness,
                     }: Buckled| {
            Ok(Shown {
                factor,
                shape: around.movement(shape.as_chunks::<3>().0, kind)?,
                strain: around.values(&strain)?,
                thickness,
            })
        };
        Ok(Some(Found {
            bucklings: found.into_iter().map(shown).collect::<Result<_, JobError>>()?,
            at_most: self.search.at_most(),
        }))
    }

    pub fn fraction(&self) -> f64 {
        let solved = self.solved as f64;
        solved / (solved + 0.5 * FORCES)
    }
}
