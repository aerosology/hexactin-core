//! Of the nodes of a grid or mesh those at the part, for vectors that need no others.

use crate::job::{Context, JobError, try_vec};
use crate::vector::change;

const NONE: u32 = u32::MAX;

pub(crate) struct AtPart {
    /// Their numbers among all, in rising order
    pub nodes: Vec<u32>,
    /// For each of all its number among them, or [`NONE`]
    own: Vec<u32>,
}

impl AtPart {
    /// `count`: of all
    pub fn new(nodes: Vec<u32>, count: usize) -> Result<Self, JobError> {
        let mut own = try_vec(NONE, count)?;
        (0u32..).zip(&nodes).for_each(|(n, node)| own[*node as usize] = n);
        Ok(Self { nodes, own })
    }

    /// Of all nodes
    pub fn count(&self) -> usize {
        self.own.len()
    }

    pub fn number(&self, node: u32) -> Option<u32> {
        self.own.get(node as usize).copied().filter(|own| *own != NONE)
    }

    /// Three values for each of these nodes, from those of all
    pub fn of_part(&self, cx: &Context<'_>, all: &[f64]) -> Result<Vec<f64>, JobError> {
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
    pub fn of_all(&self, cx: &Context<'_>, part: &[f64], all: &mut [f64]) {
        let part = part.as_chunks::<3>().0;
        change(cx.pool, [all.as_chunks_mut::<3>().0], |piece, [to]| {
            for (to, node) in to.iter_mut().zip(&self.own[piece]) {
                *to = if *node == NONE { [0.0; 3] } else { part[*node as usize] };
            }
        });
    }
}
