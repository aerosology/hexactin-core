//! What hangs together, for the solid part on a grid and on a free mesh.

use crate::job::{JobError, try_vec};

/// Trees of nodes, each named by its root.
pub struct Bodies(Vec<u32>);

impl Bodies {
    /// Each node for itself
    pub fn new(nodes: usize) -> Result<Self, JobError> {
        let mut own = try_vec(0, nodes)?;
        (0u32..).zip(&mut own).for_each(|(node, body)| *body = node);
        Ok(Self(own))
    }

    pub fn root(&mut self, node: usize) -> usize {
        let mut at = node;
        while self.0[at] as usize != at {
            self.0[at] = self.0[self.0[at] as usize];
            at = self.0[at] as usize;
        }
        at
    }

    pub fn join(&mut self, a: usize, b: usize) {
        let (a, b) = (self.root(a), self.root(b));
        self.0[a.max(b)] = a.min(b) as u32;
    }
}
