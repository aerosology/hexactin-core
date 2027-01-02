//! Shared by the tests of cut parts, of springs over faces and of contacts.

use topo_core::discretization::Grid;
use topo_core::job::{CancelWord, Context, Job, JobError};
use topo_core::opt::{Iteration, Optimization};
use topo_core::pool::NativePool;
use topo_core::problem::{Material, Parameters, Problem};

pub const MATERIAL: Material = Material {
    young: 100.0,
    poisson: 0.25,
};

/// For one analysis of the full part.
pub const SOLID: Parameters = Parameters {
    volume_fraction: 1.0,
    penalty: 3.0,
    epsilon: 1e-6,
    filter_radius: 0.6,
    move_limit: 0.02,
    beta_interval: 5,
    beta_max: 128.0,
    max_iterations: 20,
    tolerance: 1e-9,
    max_compliance: None,
    max_displacement: None,
    max_stress: None,
    least_frequency: None,
    conservatism: None,
    bending_modes: false,
    solver_tolerance: None,
};

pub fn iterate(job: &mut Optimization, steps: usize) -> Result<Vec<Iteration>, JobError> {
    let (pool, cancel) = (NativePool::new(4).unwrap(), CancelWord::new());
    let cx = Context {
        pool: &pool,
        cancel: &cancel,
        id: 1,
    };
    (0..steps).map(|_| job.step(&cx).map(|_| job.last().unwrap())).collect()
}

pub fn index(count: [usize; 3], [i, j, k]: [usize; 3]) -> usize {
    i + count[0] * (j + count[1] * k)
}

pub fn corners(grid: &Grid, at: [usize; 3]) -> [usize; 8] {
    std::array::from_fn(|c| index(grid.cells.map(|n| n + 1), std::array::from_fn(|d| at[d] + (c >> d & 1))))
}

pub fn unloaded(grid: &Grid) -> Problem {
    Problem::new(MATERIAL, grid.cell_count(), grid.node_count()).unwrap()
}

/// Calls `each(cell, place, weights)` for `n` points along each edge of every cell, with the shape functions there.
#[allow(dead_code)]
pub fn points(grid: &Grid, n: [usize; 3], mut each: impl FnMut([usize; 3], [f64; 3], usize, [f64; 8])) {
    for cell in 0..grid.cell_count() {
        let [nx, ny, _] = grid.cells;
        let at = [cell % nx, cell / nx % ny, cell / nx / ny];
        for p in 0..n.iter().product() {
            let p = [p % n[0], p / n[0] % n[1], p / n[0] / n[1]];
            let u: [f64; 3] = std::array::from_fn(|d| (p[d] as f64 + 0.5) / n[d] as f64);
            let place = std::array::from_fn(|d| grid.origin[d] + (at[d] as f64 + u[d]) * grid.size[d]);
            let eighth = (0..3).map(|d| usize::from(u[d] > 0.5) << d).sum();
            let weights = std::array::from_fn(|c| {
                (0..3)
                    .map(|d| if c >> d & 1 == 1 { u[d] } else { 1.0 - u[d] })
                    .product()
            });
            each(at, place, eighth, weights);
        }
    }
}
