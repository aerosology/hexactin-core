//! The surface around the dense part of a grid.

use std::collections::{HashMap, HashSet};
use std::f64::consts::PI;
use topo_core::discretization::Grid;
use topo_core::job::{CancelWord, Context, JobError};
use topo_core::pool::Pool;
use topo_geom::{Surface, iso_surface};

fn surface(grid: &Grid, density: &[f32], level: f64) -> Result<Surface, JobError> {
    let (pool, cancel) = (Pool::new(), CancelWord::new());
    let cx = Context {
        pool: &pool,
        cancel: &cancel,
        id: 1,
    };
    iso_surface(grid, density, level, &cx)
}

fn cubes(cells: [usize; 3], size: f64) -> Grid {
    Grid {
        cells,
        size: [size; 3],
        origin: [0.0; 3],
    }
}

fn density(grid: &Grid, at: impl Fn([f64; 3]) -> f64) -> Vec<f32> {
    let [nx, ny, nz] = grid.cells;
    let mut out = vec![];
    for k in 0..=nz {
        for j in 0..=ny {
            for i in 0..=nx {
                let node = [i, j, k];
                out.push(at([0, 1, 2].map(|d| grid.origin[d] + node[d] as f64 * grid.size[d])) as f32);
            }
        }
    }
    out
}

fn volume(surface: &Surface) -> f64 {
    let point = |p: u32| surface.points[p as usize];
    surface
        .triangles
        .iter()
        .map(|t| {
            let [a, b, c] = t.map(point);
            (a[0] * (b[1] * c[2] - b[2] * c[1])
                + a[1] * (b[2] * c[0] - b[0] * c[2])
                + a[2] * (b[0] * c[1] - b[1] * c[0]))
                / 6.0
        })
        .sum()
}

/// Every edge has two triangles that run along it in opposite directions.
fn assert_closed(surface: &Surface) {
    let mut sides: HashMap<(u32, u32), usize> = HashMap::new();
    for [a, b, c] in &surface.triangles {
        for side in [(*a, *b), (*b, *c), (*c, *a)] {
            assert_ne!(side.0, side.1);
            *sides.entry(side).or_default() += 1;
        }
    }
    for ((a, b), count) in &sides {
        assert_eq!((*count, sides.get(&(*b, *a))), (1, Some(&1)), "at the edge {a} {b}");
    }
}

fn noise(count: usize, seed: u64) -> Vec<f64> {
    let mut state = seed;
    let next = || {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (state >> 40) as f64 / (1u64 << 24) as f64
    };
    std::iter::repeat_with(next).take(count).collect()
}

#[test]
fn every_pattern_of_dense_nodes_gives_a_closed_surface() {
    // One cell with each of its 256 patterns, next to cells with other ones.
    let grid = cubes([4, 3, 3], 1.0);
    for pattern in 0..256usize {
        let mut nodes: Vec<f32> = noise(80, pattern as u64).iter().map(|x| *x as f32).collect();
        for corner in 0..8 {
            let at = 1 + (corner & 1) + 5 * (1 + (corner >> 1 & 1)) + 20 * (1 + (corner >> 2));
            nodes[at] = if pattern >> corner & 1 == 1 { 0.9 } else { 0.1 };
        }
        let surface = surface(&grid, &nodes, 0.5).unwrap();
        assert_closed(&surface);
        assert!(volume(&surface) > 0.0);
    }
    // Whole numbers: many densities lie exactly at the level.
    let nodes: Vec<f32> = noise(21 * 21 * 21, 7)
        .iter()
        .map(|x| (4.0 * x).floor() as f32 / 2.0)
        .collect();
    let exact = surface(&cubes([20; 3], 1.0), &nodes, 0.5).unwrap();
    assert_closed(&exact);
    let places: HashSet<_> = exact.points.iter().map(|p| p.map(f64::to_bits)).collect();
    assert_eq!(places.len(), exact.points.len(), "two points in one place");
}

#[test]
fn a_ball_has_its_volume_on_every_grid() {
    let error = |cells: usize| {
        let grid = cubes([cells; 3], 10.0 / cells as f64);
        let ball = density(&grid, |p| {
            0.5 + 0.1 * (3.0 - p.iter().map(|x| (x - 5.0) * (x - 5.0)).sum::<f64>().sqrt())
        });
        let surface = surface(&grid, &ball, 0.5).unwrap();
        assert_closed(&surface);
        (volume(&surface) / (36.0 * PI) - 1.0).abs()
    };
    let (coarse, fine) = (error(20), error(40));
    assert!(coarse < 0.02 && fine < 0.3 * coarse, "{coarse} {fine}");
}

#[test]
fn a_full_grid_is_wrapped_half_a_cell_outside() {
    let grid = Grid {
        cells: [3, 2, 1],
        size: [2.0, 3.0, 4.0],
        origin: [-1.0, 5.0, 100.0],
    };
    let full = surface(&grid, &[1.0; 24], 0.5).unwrap();
    assert_closed(&full);
    for d in 0..3 {
        let along = || full.points.iter().map(|p| p[d]);
        let low = grid.origin[d] - 0.5 * grid.size[d];
        let high = grid.origin[d] + (grid.cells[d] as f64 + 0.5) * grid.size[d];
        assert_eq!(
            (along().fold(f64::MAX, f64::min), along().fold(f64::MIN, f64::max)),
            (low, high)
        );
    }
    assert!(volume(&full) > 6.0 * 24.0);
}

#[test]
fn the_unit_does_not_matter() {
    let nodes: Vec<f32> = noise(6 * 6 * 6, 3).iter().map(|x| *x as f32).collect();
    let plain = surface(&cubes([5; 3], 1.0), &nodes, 0.4).unwrap();
    for scale in [1e-3, 25.4, 1e3] {
        let other = surface(&cubes([5; 3], scale), &nodes, 0.4).unwrap();
        assert_eq!(other.triangles, plain.triangles);
        for (p, q) in other.points.iter().zip(&plain.points) {
            assert!((0..3).all(|d| (p[d] / scale - q[d]).abs() < 1e-12 * 6.0));
        }
    }
}

#[test]
fn nothing_dense_has_no_surface_and_nonsense_is_refused() {
    let grid = cubes([2, 2, 2], 1.0);
    assert_eq!(surface(&grid, &[0.3; 27], 0.5).unwrap(), Surface::default());
    assert!(surface(&grid, &[0.3; 26], 0.5).is_err());
    assert!(surface(&grid, &[f32::NAN; 27], 0.5).is_err());
    assert!(surface(&grid, &[0.3; 27], 0.0).is_err());
    assert!(surface(&cubes([0, 2, 2], 1.0), &[], 0.5).is_err());
}
