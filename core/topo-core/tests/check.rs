//! The system check against the exact solution, against itself on other thread counts, and against the reference that
//! the browser tests use too.

use std::f64::consts::PI;
use topo_core::check::{Outcome, Params, SystemCheck};
use topo_core::job::{CancelWord, Context, Job, JobError, Status};
use topo_core::pool::NativePool;

fn solve(params: Params, threads: usize) -> Result<Outcome, JobError> {
    let pool = NativePool::new(threads).unwrap();
    let cancel = CancelWord::new();
    let cx = Context {
        pool: &pool,
        cancel: &cancel,
        id: 1,
    };
    let mut check = SystemCheck::new(params)?;
    while check.step(&cx)? == Status::Running {}
    Ok(check.outcome())
}

/// Fourier series of -Δu = 1 at the center of the unit cube.
fn exact_center() -> f64 {
    let odd = || (0..150).map(|k| (f64::from(2 * k + 1), if k % 2 == 0 { 1.0 } else { -1.0 }));
    let mut sum = 0.0;
    for (l, sl) in odd() {
        for (m, sm) in odd() {
            for (n, sn) in odd() {
                sum += sl * sm * sn / (l * m * n * (l * l + m * m + n * n));
            }
        }
    }
    64.0 / PI.powi(5) * sum
}

#[test]
fn converges_to_the_exact_solution() {
    let exact = exact_center();
    let error = |cells| (solve(Params::new(cells), 4).unwrap().center - exact).abs() / exact;
    let (coarse, fine) = (error(16), error(32));
    assert!(fine < 2e-3, "{fine}");
    assert!(
        (3.5..4.5).contains(&(coarse / fine)),
        "second order: half the cell size, a quarter of the error: {coarse} {fine}"
    );
}

#[test]
fn the_number_of_threads_changes_nothing() {
    let one = solve(Params::new(40), 1).unwrap();
    for threads in [2, 3, 8] {
        assert_eq!(solve(Params::new(40), threads).unwrap(), one);
    }
}

#[test]
fn matches_the_reference_shared_with_the_browser_tests() {
    let text = include_str!("../../../fixtures/system-check.json");
    let out = solve(Params::new(32), 4).unwrap();
    for expected in [
        format!("\"iterations\": {}", out.iterations),
        format!("\"center\": {}", out.center),
        format!("\"checksum\": \"{:016x}\"", out.checksum),
    ] {
        assert!(text.contains(&expected), "{expected} is not in {text}");
    }
}

#[test]
fn a_cancel_stops_before_the_next_iteration() {
    let (pool, cancel) = (NativePool::new(2).unwrap(), CancelWord::new());
    let cx = Context {
        pool: &pool,
        cancel: &cancel,
        id: 3,
    };
    let mut check = SystemCheck::new(Params::new(16)).unwrap();
    assert_eq!(check.step(&cx), Ok(Status::Running));
    cancel.request(3);
    assert_eq!(check.step(&cx), Err(JobError::Cancelled));
    assert_eq!(check.iterations(), 1);
}

#[test]
fn unusable_sizes_are_refused() {
    for cells in [0, 2, 33, 1000] {
        assert!(
            matches!(SystemCheck::new(Params::new(cells)), Err(JobError::BadInput(_))),
            "{cells}"
        );
    }
}
