//! What a page counts for a run of which symmetry leaves out a share, against what the allocator gives out. Alone in its
//! file, because it counts for the whole process.

mod support;

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
use support::*;
use topo_core::job::{CancelWord, Context, Status};
use topo_core::mesh;
use topo_core::pool::NativePool;
use topo_core::problem::{Material, Parameters};
use topo_core::symmetry::Turn;
use topo_geom::body_fitted;
use topo_geom::place::{FaceCondition, Per, plan, sampling_grid};
use topo_geom::run::{PartInGrid, Stage, Start};

struct Counting;

static NOW: AtomicUsize = AtomicUsize::new(0);
static MOST: AtomicUsize = AtomicUsize::new(0);

// SAFETY: every call goes to the allocator of the system unchanged.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        MOST.fetch_max(NOW.fetch_add(layout.size(), Relaxed) + layout.size(), Relaxed);
        // SAFETY: the caller keeps the rules of the trait.
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, at: *mut u8, layout: Layout) {
        NOW.fetch_sub(layout.size(), Relaxed);
        // SAFETY: as above.
        unsafe { System.dealloc(at, layout) }
    }
}

#[global_allocator]
static COUNTING: Counting = Counting;

/// Per cell in cubes, all of which are full.
const PER_CELL: f64 = 860.0;
/// Per cell in cubes or node of a mesh that is left out: the part is put onto all of them.
const LEFT_OUT: [f64; 2] = [100.0, 350.0];

/// The estimate for the whole block and its number of cells or nodes, and what a run takes that computes it up to
/// so many mirror planes.
fn measured(planes: usize, fitted: bool) -> (f64, f64, f64) {
    let size = [96.0, 64.0, 64.0];
    let part = open("", &text(&cuboid([0.0; 3], size, 1))).unwrap();
    let (pool, cancel) = (NativePool::new(4).unwrap(), CancelWord::new());
    let cx = &Context {
        pool: &pool,
        cancel: &cancel,
        id: 1,
    };
    let chosen: Vec<Turn> = (0..planes).map(Turn::mirror).collect();
    let (surface, volume, grid) = if fitted {
        let made = body_fitted(&part, 30.0, 2.0, cx).unwrap().part;
        let volume = made.volume.unwrap();
        let grid = sampling_grid(&made.surface, &volume).unwrap();
        (made.surface, Some(volume), grid)
    } else {
        let grid = plan(&part.surface, 1.0, &chosen, false, cx).unwrap().grid;
        (part.surface, None, grid)
    };
    let (whole, count) = match &volume {
        Some(v) => (mesh::memory(&v.mesh) as f64, v.mesh.points.len() as f64),
        None => (PER_CELL * grid.cell_count() as f64, grid.cell_count() as f64),
    };
    let side = |axis: usize, at: f64| where_all(&surface, |p| (p[axis] - at).abs() < 1e-6);
    let pull = |at: f64, force: f64| FaceCondition::Force {
        triangles: side(1, at),
        force: [0.0, force, 0.0],
        per: Per::Total,
        aim: None,
    };
    let conditions = vec![
        FaceCondition::Fixed {
            triangles: [side(0, 0.0), side(0, size[0])].concat(),
            components: [true; 3],
        },
        pull(0.0, -100.0),
        pull(size[1], 100.0),
    ];
    let part = PartInGrid {
        surface,
        volume,
        grid,
        material: Material {
            young: 1000.0,
            poisson: 0.3,
        },
        conditions,
        together: vec![],
        weights: vec![],
        worst: false,
        swinging: None,
        chosen,
        mirror_each: false,
        half: [None; 3],
    };
    let parameters = Parameters {
        volume_fraction: 0.4,
        penalty: 3.0,
        epsilon: 1e-6,
        filter_radius: if fitted { 5.0 } else { 2.5 },
        move_limit: 0.05,
        beta_interval: 10,
        beta_max: 4.0,
        max_iterations: 2,
        tolerance: 1e-5,
        max_compliance: None,
        max_displacement: None,
        max_stress: None,
        least_frequency: None,
        conservatism: None,
        bending_modes: fitted,
        solver_tolerance: None,
    };
    let start = Start {
        parameters,
        from: None,
        keeps_best: false,
        kept: None,
        coarse: None,
        for_evaluation: false,
    };
    let before = NOW.load(Relaxed);
    MOST.store(before, Relaxed);
    let mut stage = Stage::Part(part, start);
    let mut run = loop {
        stage = match stage.next(cx).unwrap() {
            Stage::Running(run) => break run,
            next => next,
        };
    };
    while run.step(cx).unwrap() == Status::Running {}
    (whole, count, (MOST.load(Relaxed) - before) as f64)
}

#[test]
fn what_symmetry_leaves_out_needs_little() {
    for (fitted, left_out) in [false, true].into_iter().zip(LEFT_OUT) {
        for planes in 0..=3 {
            let (whole, count, most) = measured(planes, fitted);
            let share = 0.5f64.powi(planes as i32);
            let estimate = share * whole + (1.0 - share) * left_out * count;
            println!(
                "fitted: {fitted}, {planes} planes: {:.0} bytes each, estimate {:.0}",
                most / count,
                estimate / count
            );
            assert!(most <= estimate && estimate < 1.5 * most, "{most} {estimate}");
        }
    }
}
