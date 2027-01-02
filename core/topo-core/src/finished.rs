//! A finished part in a grid of cubes, as the searches for its vibrations and its buckling see it: what forces do to it, at its own nodes only.

pub mod buckling;
pub mod vibrations;

use crate::at_part::AtPart;
use crate::discretization::Grid;
use crate::eigen::{Found, Part, Search, Start, smooth_of_all_kinds};
use crate::grid::corners;
use crate::job::{Context, JobError, room_for, try_collect, try_vec};
use crate::opt::{Optimization, Rough};

/// Of a cell with a smaller share of material nothing is counted.
const SLIVER: f64 = 0.01;

/// The cells with material, and the nodes at them by their numbers in the grid, in rising order
pub(crate) fn with_material(grid: &Grid, filled: &[[f64; 8]]) -> Result<(Vec<u32>, Vec<u32>), JobError> {
    let mut at = try_vec(false, grid.node_count())?;
    let mut cells = room_for(filled.len())?;
    for (cell, eighths) in filled.iter().enumerate() {
        if eighths.iter().sum::<f64>() > 8.0 * SLIVER {
            cells.push(cell as u32);
            corners(grid.cells, cell).into_iter().for_each(|node| at[node] = true);
        }
    }
    let mut nodes = room_for(at.iter().filter(|at| **at).count())?;
    nodes.extend((0u32..).zip(&at).filter(|(_, at)| **at).map(|(node, _)| node));
    Ok((cells, nodes))
}

/// What acts on the part while it moves, three values for each of its nodes
trait Acts {
    fn on(&self, cx: &Context<'_>, kind: usize, u: &[f64]) -> Result<Vec<f64>, JobError>;
    /// As [`Part::excess`]
    fn excess(&self, _: &Context<'_>, _u: &[f64]) -> Result<Option<Vec<f64>>, JobError> {
        Ok(None)
    }
}

/// A part that was placed in the `job`, whose [kinds](Optimization::kinds) of movements are looked for
struct Moving<A> {
    job: Optimization,
    at: AtPart,
    acts: A,
}

impl<A> Moving<A> {
    /// The number of a kind of movements for the `job`
    fn number(&self, kind: usize) -> usize {
        self.job.loads() + kind
    }

    fn of_all(&self, cx: &Context<'_>, part: &[f64]) -> Result<Vec<f64>, JobError> {
        let mut all = try_vec(0.0, 3 * self.at.count())?;
        self.at.of_all(cx, part, &mut all);
        Ok(all)
    }

    /// Movements of each kind for a search to begin with
    fn smooth(&self, grid: &Grid) -> Result<Vec<Start>, JobError> {
        let places = try_collect(self.at.nodes.iter().map(|node| grid.place_of(*node as usize)))?;
        smooth_of_all_kinds(&places, self.job.kinds().len())
    }
}

impl<A: Acts> Moving<A> {
    /// Goes on with the `search`, and refuses a part that its supports do not hold. Those found at the end
    fn step(&mut self, cx: &Context<'_>, search: &mut Search) -> Result<Option<Vec<Found>>, JobError> {
        let found = match search.step(cx, self) {
            Err(JobError::NotConverged { .. }) => return Err(loose()),
            found => found?,
        };
        if let Some(Found { kind, shape, .. }) = search.doubtful(cx)? {
            let force = self.acts.on(cx, kind, &shape)?;
            drop(shape);
            let force = self.of_all(cx, &force)?;
            self.job
                .displace(cx, self.number(kind), &force, false)?
                .ok_or_else(loose)?;
        }
        Ok(found)
    }
}

impl<A: Acts> Part for Moving<A> {
    fn kinds(&self) -> usize {
        self.job.kinds().len()
    }

    fn displace(&mut self, cx: &Context<'_>, kind: usize, force: &[f64], tolerance: f64) -> Result<Rough, JobError> {
        let force = self.of_all(cx, force)?;
        let moved = self.job.displace_roughly(cx, self.number(kind), &force, tolerance)?;
        let Rough { displacement, left } = moved.ok_or_else(loose)?;
        Ok(Rough {
            displacement: self.at.of_part(cx, &displacement)?,
            left: self.at.of_part(cx, &left)?,
        })
    }

    fn forces(&self, cx: &Context<'_>, kind: usize, u: &[f64]) -> Result<Vec<f64>, JobError> {
        self.acts.on(cx, kind, u)
    }

    fn excess(&self, cx: &Context<'_>, _: usize, u: &[f64]) -> Result<Option<Vec<f64>>, JobError> {
        self.acts.excess(cx, u)
    }
}

fn loose() -> JobError {
    JobError::BadInput(
        "no solution was found: the part can still move on its supports, hangs together too loosely or is too thin for its cells"
            .into(),
    )
}
