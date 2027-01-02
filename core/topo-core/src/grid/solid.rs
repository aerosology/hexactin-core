//! What of a grid is solid where the density exceeds a level: its bodies, and the volume around each node.

use super::elasticity::{FAR, NEAR};
use super::layout::Beam;
use super::{Cubes, corners, holds};
use crate::bodies::{Bodies, around};
use crate::discretization::{Volumes, number, place, range_of, share_above};
use crate::job::{JobError, try_vec};
use crate::math::powi;

/// Of the shape function of corner `a` at the Gauss point `q`, by point and corner
fn weights() -> [[f64; 8]; 8] {
    let weight = |a: usize, q: usize| (0..3).fold(1.0, |w, d| w * if (a ^ q) >> d & 1 == 0 { NEAR } else { FAR });
    std::array::from_fn(|q| std::array::from_fn(|a| weight(a, q)))
}

/// The share of an eighth of a cell in the part
fn share(cubes: &Cubes, cell: usize, q: usize) -> f64 {
    let [i, j, k] = place(cubes.layout.cells, cell);
    let inside = &cubes.density.inside;
    let share = |at: Beam| {
        inside
            .get(at.eighth + q * at.row)
            .map_or(1.0, |share| f64::from(*share))
    };
    cubes.layout.beam(i, j, k).map_or(0.0, share)
}

fn eighth(cubes: &Cubes) -> f64 {
    cubes.size.iter().product::<f64>() * powi(cubes.edge, 3) / 8.0
}

/// The integral of the shape function of each node over the part, without the cells that weigh nothing
pub fn node_volumes(cubes: &Cubes) -> Result<Vec<f64>, JobError> {
    let mut volumes = try_vec(0.0, cubes.shares.len())?;
    let (eighth, weights) = (eighth(cubes), weights());
    for cell in (0..cubes.layout.cell_count()).filter(|cell| cubes.weightless.binary_search(cell).is_err()) {
        let nodes = corners(cubes.layout.cells, cell);
        for (q, weights) in weights.iter().enumerate() {
            let volume = eighth * share(cubes, cell, q);
            for (node, weight) in nodes.iter().zip(weights) {
                volumes[*node] += volume * weight;
            }
        }
    }
    Ok(volumes)
}

/// What holds a node or a body
#[derive(Clone, Copy, Default)]
struct Support {
    /// Along x, y and z. A plane at which the grid is mirrored does not count, as the whole part has nothing there; what a
    /// support has on it alone is not counted either.
    along: [bool; 3],
    /// Whether there is a support or spring. A component that is fixed all over, as in a plane problem, is none.
    real: bool,
}

impl Support {
    fn add(&mut self, other: Self) {
        (0..3).for_each(|c| self.along[c] |= other.along[c]);
        self.real |= other.real;
    }
}

/// Of each node
fn supports(cubes: &Cubes) -> Result<Vec<Support>, JobError> {
    let mut at_place = try_vec(Support::default(), cubes.layout.len)?;
    let mut all = try_vec(Support::default(), cubes.shares.len())?;
    let with_place = cubes.layout.nodes().count();
    let everywhere = cubes.held.fixed.each_ref().map(|fixed| fixed.len() >= with_place);
    // Nodes beside the part are among them.
    for (c, fixed) in cubes.held.fixed.iter().enumerate() {
        fixed.iter().for_each(|place| at_place[*place as usize].along[c] = true);
    }
    let count = cubes.layout.cells.map(|cells| cells + 1);
    for (node, at) in cubes.layout.nodes() {
        let on_plane = |d: usize| place(count, node)[d] + 1 == count[d];
        let by_plane =
            |c: usize| (0..3).any(|d| cubes.mirrored[d].is_some_and(|like| holds(like, d, c)) && on_plane(d));
        let along = std::array::from_fn(|c| at_place[at].along[c] && !by_plane(c));
        let real = (0..3).any(|c| along[c] && !everywhere[c]);
        all[node] = Support { along, real };
    }
    at_place.fill(Support::default());
    for (c, springs) in cubes.held.springs.iter().enumerate() {
        springs
            .iter()
            .for_each(|(place, _)| at_place[*place as usize].along[c] = true);
    }
    for (node, at) in cubes.layout.nodes() {
        let along = at_place[at].along;
        all[node].add(Support {
            along,
            real: along != [false; 3],
        });
    }
    for (face, along) in cubes.held.faces.iter().zip(cubes.layers.directions()) {
        for node in corners(cubes.layout.cells, number(cubes.layout.cells, face.cell)) {
            all[node].add(Support { along, real: true });
        }
    }
    Ok(all)
}

fn is_in_part(cubes: &Cubes, cell: usize) -> bool {
    (0..8).any(|q| share(cubes, cell, q) > 0.0)
}

pub fn around_bodies(
    cubes: &Cubes,
    physical: &[f64],
    level: f64,
    at: &dyn Fn(usize) -> bool,
) -> Result<Vec<bool>, JobError> {
    let cells = (0..cubes.layout.cell_count()).filter(|cell| is_in_part(cubes, *cell));
    let cells = cells.map(|cell| corners(cubes.layout.cells, cell).into_iter());
    around(physical, level, cells, at)
}

/// Of the bodies that join a node with a `load` with a support, or without one of those that are held along x, y and z, so
/// that they can carry themselves.
pub fn volumes(cubes: &Cubes, physical: &[f64], level: f64, load: Option<&[f64]>) -> Result<Volumes, JobError> {
    let (cells, count) = (cubes.layout.cells, cubes.shares.len());
    let is_solid = |node: usize| physical[node] > level && cubes.shares[node] > 0.0;
    let mut bodies = Bodies::new(count)?;
    let of_cell = |cell: usize| {
        let nodes = corners(cells, cell);
        (nodes, nodes.into_iter().filter(|node| is_solid(*node)))
    };
    let in_part = |cell: &usize| is_in_part(cubes, *cell);
    for cell in (0..cubes.layout.cell_count()).filter(in_part) {
        let (_, mut solid) = of_cell(cell);
        if let Some(first) = solid.next() {
            solid.for_each(|other| bodies.join(first, other));
        }
    }

    let supports = supports(cubes)?;
    // By root: what holds the body, and whether it has a load
    let mut of_body = try_vec((Support::default(), false), count)?;
    for cell in (0..cubes.layout.cell_count()).filter(in_part) {
        let (nodes, mut solid) = of_cell(cell);
        if let Some(first) = solid.next() {
            let (support, loaded) = &mut of_body[bodies.root(first)];
            nodes.iter().for_each(|node| support.add(supports[*node]));
            *loaded |= load.is_some_and(|load| nodes.iter().any(|node| load[3 * node..3 * node + 3] != [0.0; 3]));
        }
    }
    let counts = |(support, loaded): (Support, bool)| match load {
        Some(_) => support.real && loaded,
        None => support.along == [true; 3],
    };

    let mut volumes = Volumes {
        of_nodes: try_vec(0.0, count)?,
        in_cells: try_vec([0.0; 8], cubes.layout.cell_count())?,
        idle: try_vec(false, count)?,
    };
    let (eighth, weights) = (eighth(cubes), weights());
    for cell in (0..cubes.layout.cell_count()).filter(in_part) {
        let (nodes, mut solid) = of_cell(cell);
        let Some(first) = solid.next() else {
            continue;
        };
        if !counts(of_body[bodies.root(first)]) {
            of_cell(cell).1.for_each(|node| volumes.idle[node] = true);
            continue;
        }
        let density = nodes.map(|node| physical[node]);
        let range = range_of(density.into_iter());
        for (q, weights) in weights.iter().enumerate() {
            let middle = density.iter().zip(weights).map(|(rho, w)| rho * w).sum();
            let filled = share(cubes, cell, q) * share_above(level, middle, 0.5 * range);
            volumes.in_cells[cell][q] = filled;
            if cubes.weightless.binary_search(&cell).is_ok() {
                continue;
            }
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
