//! Alone in its file, because it counts every allocation of the program.

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
use topo_core::discretization::Grid;
use topo_core::opt::Optimization;
use topo_core::problem::{Aim, Material, Parameters, Problem, Turning};

struct Counting;

static USED: AtomicUsize = AtomicUsize::new(0);

// SAFETY: passes everything on to the allocator of the system.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        USED.fetch_add(layout.size(), Relaxed);
        // SAFETY: the caller's promise.
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, at: *mut u8, layout: Layout) {
        USED.fetch_sub(layout.size(), Relaxed);
        // SAFETY: the caller's promise.
        unsafe { System.dealloc(at, layout) }
    }
}

#[global_allocator]
static COUNTING: Counting = Counting;

/// Bytes per cell of a box of 40 × 40 × 40 cells of which `filled` layers belong to the part, with `uncertain` forces
/// beside a fixed one, or an output.
fn bytes_per_cell(filled: Option<usize>, uncertain: usize, mechanism: bool) -> f64 {
    let grid = Grid {
        cells: [40; 3],
        size: [1.0; 3],
        origin: [0.0; 3],
    };
    let nodes = grid.node_count();
    let material = Material {
        young: 1.0,
        poisson: 0.3,
    };
    let mut problem = Problem::new(material, grid.cell_count(), nodes).unwrap();
    problem.fixed[..9].fill(true);
    problem.load[300] = 1.0;
    let one = Turning {
        spread: vec![1.0; nodes],
        force: [1.0, 0.0, 0.0],
        aim: Aim::Any,
    };
    problem.turning = vec![one; uncertain];
    if mechanism {
        problem.output = problem.load.clone();
    }
    let parameters = Parameters {
        volume_fraction: 0.5,
        penalty: 3.0,
        epsilon: 1e-6,
        filter_radius: 2.0,
        move_limit: 0.02,
        beta_interval: 50,
        beta_max: 128.0,
        max_iterations: 10,
        tolerance: 1e-5,
        max_compliance: mechanism.then_some(1.0),
        max_displacement: None,
        max_stress: None,
        least_frequency: None,
        conservatism: (uncertain > 0).then_some(1.0),
        bending_modes: false,
        solver_tolerance: None,
    };
    let inside: Option<Vec<_>> = filled.map(|layers| {
        (0..grid.cell_count())
            .map(|cell| [if cell / 1600 < layers { 1.0 } else { 0.0 }; 8])
            .collect()
    });
    let before = USED.load(Relaxed);
    // The problem moves into the job; what the job keeps of it counts for both kinds alike.
    let job = match &inside {
        Some(inside) => Optimization::on_cut_grid(&grid, inside, problem, parameters, None),
        None => Optimization::on_grid(&grid, problem, parameters, None),
    }
    .unwrap();
    let used = USED.load(Relaxed).wrapping_sub(before) as isize;
    drop(job);
    used as f64 / grid.cell_count() as f64
}

/// One test, because others would count along.
#[test]
fn shares_need_little_memory_and_the_page_knows_the_rest() {
    let full = bytes_per_cell(None, 0, false);
    for layers in [40, 10] {
        let more = bytes_per_cell(Some(layers), 0, false) - full;
        println!("{full:.1} bytes per cell, {more:.1} more with {layers} layers");
        assert!(more <= 64.0, "{more}");
    }
    let mechanism = bytes_per_cell(None, 0, true);
    println!("{mechanism:.1} bytes per cell of a mechanism");
    assert!(full <= 860.0 && mechanism <= 860.0, "{full} {mechanism}");
    for uncertain in 1..=4 {
        let more = bytes_per_cell(None, uncertain, false) - full;
        println!("{more:.1} more with {uncertain} uncertain forces");
        let expected = 200.0 * uncertain as f64;
        assert!((0.8 * expected..=expected).contains(&more), "{more}");
    }
}
