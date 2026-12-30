//! What a recalculated result keeps when memory runs out. Alone in its file, because the limit holds for the whole process.

mod support;

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
use support::*;
use topo_core::discretization::Grid;
use topo_core::job::{CancelWord, Context, Job, JobError, Status};
use topo_core::pool::NativePool;
use topo_core::problem::Material;
use topo_geom::place::{FaceCondition, Per};
use topo_geom::recalculate::{Recalculated, Recalculation};

struct Limited;

static NOW: AtomicUsize = AtomicUsize::new(0);
static MOST: AtomicUsize = AtomicUsize::new(0);
static LIMIT: AtomicUsize = AtomicUsize::new(usize::MAX);
/// Smaller arrays are given out in any case, as not all of them can be refused.
const LARGE: usize = 1 << 20;

// SAFETY: every call goes to the allocator of the system unchanged, or is refused as the trait allows.
unsafe impl GlobalAlloc for Limited {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let now = NOW.fetch_add(layout.size(), Relaxed) + layout.size();
        if layout.size() > LARGE && now > LIMIT.load(Relaxed) {
            NOW.fetch_sub(layout.size(), Relaxed);
            return std::ptr::null_mut();
        }
        MOST.fetch_max(now, Relaxed);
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
static LIMITED: Limited = Limited;

/// Calls `after_first` once the first mesh is solved.
fn recalculate(after_first: impl Fn()) -> Result<Recalculated, JobError> {
    let part = open("", &text(&cuboid([0.0; 3], [30.0, 10.0, 10.0], 1)))
        .unwrap()
        .surface;
    let end = |at: f64| where_all(&part, |p| (p[0] - at).abs() < 1e-6);
    let conditions = vec![
        FaceCondition::Fixed {
            triangles: end(0.0),
            components: [true; 3],
        },
        FaceCondition::Force {
            triangles: end(30.0),
            // Shares no symmetry: solving the whole takes far more than the mesher, which cannot be refused memory.
            force: [30.0, 20.0, -100.0],
            per: Per::Total,
            aim: None,
        },
    ];
    let steel = Material {
        young: 210_000.0,
        poisson: 0.3,
    };
    let grid = Grid {
        cells: [30, 10, 10],
        size: [1.0; 3],
        origin: [0.0; 3],
    };
    let (pool, cancel) = (NativePool::new(4).unwrap(), CancelWord::new());
    let cx = &Context {
        pool: &pool,
        cancel: &cancel,
        id: 1,
    };
    let mut job = Recalculation::new(part.clone(), &part, steel, conditions, 0.7, grid, cx)?;
    let mut told = false;
    while job.step(cx)? == Status::Running {
        if job.fraction() >= 0.3 && !told {
            told = true;
            after_first();
        }
    }
    Ok(job.take().unwrap())
}

#[test]
fn the_values_of_the_first_mesh_stay_when_memory_runs_out_for_the_second() {
    let first = AtomicUsize::new(0);
    let both = recalculate(|| first.store(MOST.load(Relaxed), Relaxed)).unwrap();
    let first = first.load(Relaxed);
    assert!(MOST.load(Relaxed) > 2 * first);
    let one = recalculate(|| LIMIT.store(first, Relaxed)).unwrap();
    LIMIT.store(usize::MAX, Relaxed);
    assert_eq!((&one.values, one.larger.is_none()), (&both.larger.unwrap().1, true));
}
