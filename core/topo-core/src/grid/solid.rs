//! What of a grid is solid where the density exceeds a level: its bodies, and the volume around each node.

use super::elasticity::{FAR, NEAR, stored_row};
use super::{Cubes, corners, nodes};
use crate::discretization::{Volumes, number, place, range_of, share_above};
use crate::job::{JobError, try_vec};

/// Trees of nodes, each named by its root.
struct Bodies(Vec<u32>);

impl Bodies {
    fn root(&mut self, node: usize) -> usize {
        let mut at = node;
        while self.0[at] as usize != at {
            self.0[at] = self.0[self.0[at] as usize];
            at = self.0[at] as usize;
        }
        at
    }

    fn join(&mut self, a: usize, b: usize) {
        let (a, b) = (self.root(a), self.root(b));
        self.0[a.max(b)] = a.min(b) as u32;
    }
}

/// Nodes at a support or spring. A component that is fixed all over, as in a plane problem, supports nothing.
fn held(cubes: &Cubes) -> Result<Vec<bool>, JobError> {
    let mut at_place = try_vec(false, cubes.layout.len)?;
    let mut all = try_vec(false, cubes.shares.len())?;
    for (fixed, springs) in cubes.held.fixed.iter().zip(&cubes.held.springs) {
        // Nodes beside the part are among them.
        if fixed.len() < all.len() {
            fixed.iter().for_each(|place| at_place[*place as usize] = true);
        }
        springs.iter().for_each(|(place, _)| at_place[*place as usize] = true);
    }
    for (node, place) in nodes(&cubes.layout) {
        all[node] = at_place[place];
    }
    for face in &cubes.held.faces {
        for node in corners(cubes.layout.cells, number(cubes.layout.cells, face.cell)) {
            all[node] = true;
        }
    }
    Ok(all)
}

pub fn volumes(cubes: &Cubes, physical: &[f64], level: f64, load: &[f64]) -> Result<Volumes, JobError> {
    let (cells, count) = (cubes.layout.cells, cubes.shares.len());
    let is_solid = |node: usize| physical[node] > level && cubes.shares[node] > 0.0;
    let mut bodies = Bodies(try_vec(0, count)?);
    (0u32..).zip(&mut bodies.0).for_each(|(node, body)| *body = node);
    let of_cell = |cell: usize| {
        let nodes = corners(cells, cell);
        (nodes, nodes.into_iter().filter(|node| is_solid(*node)))
    };
    let inside = &cubes.density.inside;
    let share = |cell: usize, q: usize| {
        let ([i, j, k], row) = (place(cells, cell), stored_row(&cubes.layout));
        inside
            .get((8 * (j + cells[1] * k) + q) * row + i)
            .map_or(1.0, |share| f64::from(*share))
    };
    let in_part = |cell: &usize| (0..8).any(|q| share(*cell, q) > 0.0);
    for cell in (0..cubes.layout.cell_count()).filter(in_part) {
        let (_, mut solid) = of_cell(cell);
        if let Some(first) = solid.next() {
            solid.for_each(|other| bodies.join(first, other));
        }
    }

    let held = held(cubes)?;
    // By root: whether a support and whether a load is at the body
    let mut joined = try_vec([false; 2], count)?;
    for cell in (0..cubes.layout.cell_count()).filter(in_part) {
        let (nodes, mut solid) = of_cell(cell);
        if let Some(first) = solid.next() {
            let body = &mut joined[bodies.root(first)];
            body[0] |= nodes.iter().any(|node| held[*node]);
            body[1] |= nodes.iter().any(|node| load[3 * node..3 * node + 3] != [0.0; 3]);
        }
    }

    let mut volumes = Volumes {
        of_nodes: try_vec(0.0, count)?,
        in_cells: try_vec([0.0; 8], cubes.layout.cell_count())?,
    };
    let eighth = cubes.size.iter().product::<f64>() * cubes.edge.powi(3) / 8.0;
    // Of corner `a` at the Gauss point `q`
    let weight = |a: usize, q: usize| (0..3).fold(1.0, |w, d| w * if (a ^ q) >> d & 1 == 0 { NEAR } else { FAR });
    let weights: [[f64; 8]; 8] = std::array::from_fn(|q| std::array::from_fn(|a| weight(a, q)));
    for cell in (0..cubes.layout.cell_count()).filter(in_part) {
        let (nodes, mut solid) = of_cell(cell);
        if !solid
            .next()
            .is_some_and(|first| joined[bodies.root(first)] == [true; 2])
        {
            continue;
        }
        let density = nodes.map(|node| physical[node]);
        let range = range_of(density.into_iter());
        for (q, weights) in weights.iter().enumerate() {
            let middle = density.iter().zip(weights).map(|(rho, w)| rho * w).sum();
            let filled = share(cell, q) * share_above(level, middle, 0.5 * range);
            volumes.in_cells[cell][q] = filled;
            // Not to the nodes in the void: hardly anything but it holds them.
            let to = nodes.iter().zip(weights).filter(|(node, _)| is_solid(**node));
            let whole: f64 = to.clone().map(|(_, weight)| weight).sum();
            for (node, weight) in to {
                volumes.of_nodes[*node] += eighth * filled * weight / whole;
            }
        }
    }
    Ok(volumes)
}
