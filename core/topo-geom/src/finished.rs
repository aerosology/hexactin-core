//! A finished part in a grid of cubes, solid where its density exceeds a level: its slowest vibrations, and how many times a load it carries before it
//! buckles. Only the cells with material are computed, and of a symmetric part a share.

mod around;

use crate::place::{
    Allowed, FaceCondition, Placed, Together, is_load, masses_fall_onto_themselves, place, refuse_loads, symmetries,
    symmetry, turns,
};
use crate::run::{PartInGrid, is_centered};
use crate::scan::bad;
use around::Around;
use topo_core::accelerator::Accelerator;
use topo_core::discretization::{Grid, number, place as at_place};
use topo_core::finished::buckling::{self, Buckling};
use topo_core::finished::vibrations::{self, Vibrations};
use topo_core::job::{Context, JobError, try_collect};
use topo_core::opt::{Near, Optimization};
use topo_core::problem::Parameters;
use topo_core::symmetry::{Symmetry, Turn};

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
            return bad(format!("there is no load {}", self.load));
        }
        Ok(())
    }

    /// Of several loads only the chosen one stays. What acts in the others alone becomes a force of 0, and every condition keeps its number.
    fn leave_out_others(&mut self) -> Result<(), JobError> {
        let PartInGrid {
            conditions, together, ..
        } = &mut self.part;
        let is_weight = |n: usize| matches!(conditions.get(n), Some(FaceCondition::BodyForce { .. }));
        refuse_loads(
            conditions.len(),
            |n| conditions.get(n).is_some_and(is_load),
            is_weight,
            together,
        )?;
        let Some(chosen) = together.get(self.load).cloned() else {
            return Ok(());
        };
        for other in together.iter().flatten().filter(|n| !chosen.contains(n)) {
            conditions[*other] = FaceCondition::BodyForce { force: [0.0; 3] };
        }
        *together = vec![chosen];
        Ok(())
    }

    /// The mirrorings that lay part, density, supports and masses onto themselves, and each load of `together` as well, or reversed if it
    /// `may_reverse`
    fn mirrorings(&self, together: &[Vec<usize>], may_reverse: bool, cx: &Context<'_>) -> Result<Vec<Turn>, JobError> {
        let PartInGrid {
            surface,
            grid,
            conditions,
            swinging,
            ..
        } = &self.part;
        let centered = is_centered(surface, grid);
        let is_alike = |d: &usize| centered[*d] && is_mirrored(&self.density, grid.cells, *d);
        let all: Vec<Turn> = (0..3).filter(is_alike).map(Turn::mirror).collect();
        if all.is_empty() {
            return Ok(all);
        }
        let allowed = symmetries(surface, conditions, together, cx)?;
        let mut fit = vec![];
        for turn in all {
            let own = turns().into_iter().zip(allowed).find(|(one, _)| *one == turn);
            let keeps = own.is_some_and(|(_, allowed)| match allowed {
                Allowed::ByAll => true,
                Allowed::Reversing | Allowed::ByEach => may_reverse,
                Allowed::No | Allowed::ByPart => false,
            });
            let masses = swinging.as_ref().map_or(&[][..], |swinging| &swinging.masses);
            let fall = || masses_fall_onto_themselves(surface, masses, turn, cx);
            if keeps && fall().map_err(|why| Together::told(&[], why))? {
                fit.push(turn);
            }
        }
        Ok(fit)
    }

    /// The share of the part that is computed, on which the loads `together` act, with its density
    fn share(
        &self,
        together: &[Vec<usize>],
        may_reverse: bool,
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
        let chosen = self.mirrorings(together, may_reverse, cx)?;
        let symmetry = symmetry(surface, conditions, together, &chosen, may_reverse, cx)?.with_all_kinds();
        let together = Together {
            groups: together,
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
            density,
            symmetry,
        })
    }

    pub fn buckling(
        mut self,
        card: Option<Box<dyn Accelerator>>,
        cx: &Context<'_>,
    ) -> Result<Find<Buckling>, JobError> {
        self.check()?;
        self.part.swinging = None;
        self.leave_out_others()?;
        let Share {
            job,
            grid,
            density,
            symmetry,
        } = self.share(&self.part.together, false, card, cx)?;
        let on = (grid, self.part.material);
        Ok(Find {
            search: Buckling::new(cx, job, on, (density, self.level), BUCKLINGS)?,
            grid: self.part.grid,
            symmetry,
            solved: 0.0,
        })
    }

    /// With the masses of `part.swinging`. The loads say what bolts touch, and which bodies count.
    pub fn vibrations(
        mut self,
        card: Option<Box<dyn Accelerator>>,
        cx: &Context<'_>,
    ) -> Result<Find<Vibrations>, JobError> {
        self.check()?;
        let Some(swinging) = &self.part.swinging else {
            return bad("the mass per volume is missing");
        };
        swinging.check()?;
        let mut together = std::mem::take(&mut self.part.together);
        if !together.is_empty() {
            together.swap(0, self.load);
        }
        let Share {
            job,
            grid,
            density,
            symmetry,
        } = self.share(&together, true, card, cx)?;
        Ok(Find {
            search: Vibrations::new(cx, job, &grid, (density, self.level), VIBRATIONS)?,
            grid: self.part.grid,
            symmetry,
            solved: 0.0,
        })
    }
}

struct Share {
    job: Optimization,
    grid: Grid,
    density: Vec<f64>,
    symmetry: Symmetry,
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
        let kinds = self.search.kinds();
        let whole = |one: buckling::Buckled| {
            Ok(Buckled {
                factor: one.factor,
                shape: around.movement(one.shape.as_chunks::<3>().0, kinds[one.kind])?,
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
        let kinds = self.search.kinds();
        let whole = |one: vibrations::Vibration| {
            Ok(Vibration {
                frequency: one.frequency,
                shape: around.movement(one.shape.as_chunks::<3>().0, kinds[one.kind])?,
                moving: one.moving,
            })
        };
        found.into_iter().map(whole).collect::<Result<_, JobError>>().map(Some)
    }

    pub fn fraction(&self) -> f64 {
        self.solved / (self.solved + 20.0)
    }
}
