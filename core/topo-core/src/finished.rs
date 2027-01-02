//! A finished part in a grid of cubes, as the searches for its vibrations and its buckling see it: what forces do to it, at its own nodes only.

pub mod buckling;
pub mod vibrations;

use crate::discretization::{Grid, place};
use crate::eigen::{Part, Start, smooth_of_all_kinds};
use crate::grid::corners;
use crate::job::{Context, JobError, room_for, try_collect, try_vec};
use crate::opt::{Optimization, Rough};
use crate::vector::change;

/// Of a cell with a smaller share of material nothing is counted.
const SLIVER: f64 = 0.01;
const NONE: u32 = u32::MAX;

/// Of the nodes of a grid those at the part, of which the movements are
struct AtPart {
    /// Their numbers in the grid
    nodes: Vec<u32>,
    /// For each node of the grid its number among them, or [`NONE`]
    own: Vec<u32>,
}

impl AtPart {
    fn new(nodes: Vec<u32>, count: usize) -> Result<Self, JobError> {
        let mut own = try_vec(NONE, count)?;
        (0u32..).zip(&nodes).for_each(|(n, node)| own[*node as usize] = n);
        Ok(Self { nodes, own })
    }

    /// Three values for each of these nodes, from those of all
    fn of_part(&self, cx: &Context<'_>, all: &[f64]) -> Result<Vec<f64>, JobError> {
        let mut own = try_vec(0.0, 3 * self.nodes.len())?;
        let all = all.as_chunks::<3>().0;
        change(cx.pool, [own.as_chunks_mut::<3>().0], |piece, [to]| {
            to.iter_mut()
                .zip(&self.nodes[piece])
                .for_each(|(to, node)| *to = all[*node as usize]);
        });
        Ok(own)
    }

    /// The same for all from those of the part; 0 for the others
    fn of_all(&self, cx: &Context<'_>, part: &[f64]) -> Result<Vec<f64>, JobError> {
        let mut all = try_vec(0.0, 3 * self.own.len())?;
        let part = part.as_chunks::<3>().0;
        change(cx.pool, [all.as_chunks_mut::<3>().0], |piece, [to]| {
            for (to, node) in to.iter_mut().zip(&self.own[piece]).filter(|(_, node)| **node != NONE) {
                *to = part[*node as usize];
            }
        });
        Ok(all)
    }

    fn places(&self, grid: &Grid) -> Result<Vec<[f64; 3]>, JobError> {
        let count = grid.cells.map(|c| c + 1);
        let of = |node: &u32| {
            let at = place(count, *node as usize);
            std::array::from_fn(|d| grid.origin[d] + at[d] as f64 * grid.size[d])
        };
        try_collect(self.nodes.iter().map(of))
    }

    /// Movements of each kind for a search to begin with
    fn smooth(&self, grid: &Grid, kinds: usize) -> Result<Vec<Start>, JobError> {
        smooth_of_all_kinds(&self.places(grid)?, kinds)
    }
}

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

struct Moving<A> {
    job: Optimization,
    at: AtPart,
    acts: A,
    kinds: usize,
    /// The load of the `job` that stands for the first kind; those after it stand for the others.
    first: usize,
}

impl<A: Acts> Part for Moving<A> {
    fn kinds(&self) -> usize {
        self.kinds
    }

    fn displace(&mut self, cx: &Context<'_>, kind: usize, force: &[f64], tolerance: f64) -> Result<Rough, JobError> {
        let force = self.at.of_all(cx, force)?;
        let moved = self.job.displace_roughly(cx, self.first + kind, &force, tolerance)?;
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
