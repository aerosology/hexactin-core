//! What hangs together, for the solid part on a grid and on a free mesh.

use crate::discretization::range_of;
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

/// For every node whether a cell around it can have solid material, see [`share_above`](crate::discretization::share_above),
/// that hangs together with one of the places `at`. All nodes of such a cell hang together: with one void node between them
/// two bodies still hold each other through the cells on both sides of it. `cells` are the nodes of each cell.
pub fn around<C: Iterator<Item = usize> + Clone>(
    density: &[f64],
    level: f64,
    cells: impl Iterator<Item = C> + Clone,
    at: &dyn Fn(usize) -> bool,
) -> Result<Vec<bool>, JobError> {
    let cells = cells.filter(|cell| {
        let density = cell.clone().map(|node| density[node]);
        // A solver takes half of the range for a piece of a cell. So a thin neck may carry with no node above the level.
        let half = 0.5 * range_of(density.clone());
        density.fold(0.0, f64::max) + 0.5 * half > level
    });
    let mut bodies = Bodies::new(density.len())?;
    for mut cell in cells.clone() {
        if let Some(first) = cell.next() {
            cell.for_each(|other| bodies.join(first, other));
        }
    }
    let mut is_at = try_vec(false, density.len())?;
    (0..density.len())
        .filter(|node| at(*node))
        .for_each(|node| is_at[bodies.root(node)] = true);
    let mut around = try_vec(false, density.len())?;
    for node in cells.flatten() {
        around[node] = is_at[bodies.root(node)];
    }
    Ok(around)
}
