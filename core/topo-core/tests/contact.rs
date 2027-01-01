//! Faces that something rigid only touches: they hold where the part pushes, and nowhere else.

mod common;

use common::{SOLID, corners, iterate, points, unloaded};
use std::collections::BTreeSet;
use topo_core::discretization::Grid;
use topo_core::job::{CancelWord, Context, Job, JobError, Status};
use topo_core::opt::{Optimization, State};
use topo_core::pool::NativePool;
use topo_core::problem::{Contact, FaceSpring, Parameters, Problem};

const GRID: Grid = Grid {
    cells: [6, 4, 4],
    size: [1.0; 3],
    origin: [0.0; 3],
};
const RIGID: f64 = f64::INFINITY;
/// Of [`GRID`], on the lower and on the upper side.
const PIECES: usize = 6 * 4;

const EVEN: Parameters = Parameters {
    volume_fraction: 0.5,
    filter_radius: 1.5,
    ..SOLID
};

/// Of the lowest layer facing down, or of the highest facing up.
fn side(grid: &Grid, [i, j]: [usize; 2], up: bool, stiffness: [f64; 3]) -> FaceSpring {
    let [nx, ny, nz] = grid.cells;
    let k = if up { nz - 1 } else { 0 };
    let area = grid.size[0] * grid.size[1];
    let mut shape = [0.0; 36];
    let pairs = (0..8).flat_map(|a| (a..8).map(move |b| (a, b)));
    for (entry, (a, b)) in shape.iter_mut().zip(pairs) {
        let on = |c: usize| (c >> 2 == 1) == up;
        let along = |bit: usize| if (a ^ b) & bit == 0 { 1.0 / 3.0 } else { 1.0 / 6.0 };
        *entry = if on(a) && on(b) {
            area * along(1) * along(2)
        } else {
            0.0
        };
    }
    FaceSpring {
        cell: i + nx * (j + ny * k),
        shape,
        stiffness,
    }
}

/// A block between two rigid plates, held sideways at its lower side, with this force per volume on the cells that
/// `loaded` chooses.
fn block(grid: &Grid, force: [f64; 3], loaded: impl Fn([usize; 3]) -> bool) -> Problem {
    let mut problem = unloaded(grid);
    let [nx, ny, _] = grid.cells;
    let places = || (0..ny).flat_map(|j| (0..nx).map(move |i| [i, j]));
    problem.face_springs = places().map(|at| side(grid, at, false, [RIGID, RIGID, 0.0])).collect();
    problem.contacts = [false, true]
        .into_iter()
        .flat_map(|up| {
            places().map(move |at| Contact {
                spring: side(grid, at, up, [0.0, 0.0, RIGID]),
                push: [0.0, 0.0, if up { 1.0 } else { -1.0 }],
            })
        })
        .collect();
    points(grid, [2; 3], |at, _, _, weights| {
        if loaded(at) {
            let volume = grid.size.iter().product::<f64>() / 8.0;
            for (node, weight) in corners(grid, at).into_iter().zip(weights) {
                for (c, force) in force.iter().enumerate() {
                    problem.load[3 * node + c] += force * volume * weight;
                }
            }
        }
    });
    problem
}

fn run(grid: &Grid, problem: Problem, parameters: Parameters, iterations: usize) -> Optimization {
    let mut job = Optimization::on_grid(grid, problem, parameters, None).unwrap();
    until(&mut job, iterations).unwrap();
    job
}

fn step(job: &mut Optimization, threads: usize) -> Result<Status, JobError> {
    let (pool, cancel) = (NativePool::new(threads).unwrap(), CancelWord::new());
    job.step(&Context {
        pool: &pool,
        cancel: &cancel,
        id: 1,
    })
}

/// Steps to find the contact do not count.
fn until(job: &mut Optimization, iterations: usize) -> Result<(), JobError> {
    for _ in 0..iterations + 20 {
        if job.state().iterations == iterations {
            return Ok(());
        }
        step(job, 4)?;
    }
    panic!("the contact takes too long");
}

/// Whether all pieces below hold, or all above.
fn holding(job: &Optimization) -> (usize, usize) {
    let count = |of: &[bool]| of.iter().filter(|h| **h).count();
    let (below, above) = job.state().contact.split_at(PIECES);
    (count(below), count(above))
}

#[test]
fn only_the_side_that_is_pushed_on_holds() {
    for (force, expected) in [(1.0, (0, PIECES)), (-1.0, (PIECES, 0))] {
        let problem = block(&GRID, [0.0, 0.0, force], |_| true);
        let job = run(&GRID, problem.clone(), EVEN, 1);
        assert_eq!(holding(&job), expected);
        // The block must move as with this side held for good and nothing on the other.
        let mut held = problem.clone();
        let up = |c: &&Contact| (c.push[2] > 0.0) == (force > 0.0);
        held.face_springs
            .extend(problem.contacts.iter().filter(up).map(|c| c.spring));
        held.contacts.clear();
        let reference = run(&GRID, held, EVEN, 1);
        let [one, other] = [&job, &reference].map(|j| j.last().unwrap().compliance);
        // The side that lets go keeps a trace of its stiffness, `LOOSE`.
        assert!((one / other - 1.0).abs() < 1e-6, "{one} {other}");
    }
}

/// Pushed down at one end, the block tilts: the plate above has to hold the other.
fn tilting(grid: &Grid, force: f64) -> Problem {
    let count = grid.cells[0];
    let mut problem = block(grid, [0.0, 0.0, -force], |at| 3 * at[0] >= 2 * count);
    // The plate below ends halfway.
    problem
        .contacts
        .retain(|c| c.push[2] > 0.0 || 2 * (c.spring.cell % count) < count);
    problem
}

#[test]
fn a_load_that_turns_around_swaps_the_places_that_hold() {
    // The columns along x in which the plates hold, below and above
    let columns = |force: f64| {
        let problem = tilting(&GRID, force);
        let job = run(&GRID, problem.clone(), EVEN, 1);
        let held = |up: bool| {
            let contacts = problem.contacts.iter().zip(&job.state().contact);
            let held = contacts.filter(|(c, holds)| **holds && (c.push[2] > 0.0) == up);
            held.map(|(c, _)| c.spring.cell % GRID.cells[0])
                .collect::<BTreeSet<_>>()
        };
        (held(false), held(true))
    };
    // The block rests on the end of the plate below, and its other end pushes up.
    let (below, above) = columns(1.0);
    assert!(below.contains(&2) && !below.contains(&0), "{below:?}");
    assert!(above.contains(&0) && !above.contains(&5), "{above:?}");
    // Now the loaded end pushes up.
    let (_, above) = columns(-1.0);
    assert!(above.contains(&5), "{above:?}");
}

#[test]
fn the_contact_depends_neither_on_the_size_of_the_force_nor_on_units() {
    // As the search leaves it, and after some iterations
    let contacts = |grid: &Grid, problem: Problem, parameters: Parameters| {
        let mut job = Optimization::on_grid(grid, problem, parameters, None).unwrap();
        while job.state().contact.is_empty() {
            step(&mut job, 4).unwrap();
        }
        assert_eq!(job.state().iterations, 0);
        let found = job.state().contact.clone();
        until(&mut job, 4).unwrap();
        (found, job.state().contact.clone())
    };
    let expected = contacts(&GRID, tilting(&GRID, 1.0), EVEN);
    for force in [1e-6, 1e3] {
        assert_eq!(contacts(&GRID, tilting(&GRID, force), EVEN), expected);
    }
    // The same block in m instead of mm; the force per volume does not matter.
    let small = Grid {
        size: GRID.size.map(|h| 1e-3 * h),
        ..GRID
    };
    let mut problem = tilting(&small, 1.0);
    problem.material.young *= 1e6;
    let parameters = Parameters {
        filter_radius: 1e-3 * EVEN.filter_radius,
        ..EVEN
    };
    assert_eq!(contacts(&small, problem, parameters), expected);
}

#[test]
fn threads_change_nothing() {
    let states = [1, 4].map(|threads| {
        let mut job = Optimization::on_grid(&GRID, tilting(&GRID, 1.0), EVEN, None).unwrap();
        while job.state().iterations < 6 {
            step(&mut job, threads).unwrap();
        }
        (job.state().clone(), job.last())
    });
    assert_eq!(states[0], states[1]);
}

/// Nothing but its weight presses the finished part on one of the plates.
#[test]
fn a_finished_part_lies_where_its_weight_pulls_it() {
    for (weight, expected) in [(-1.0, (PIECES, 0)), (1.0, (0, PIECES))] {
        let mut problem = block(&GRID, [0.0; 3], |_| false);
        problem.body_force = vec![[0.0, 0.0, weight]];
        let mut job = Optimization::on_grid(&GRID, problem, EVEN, None).unwrap();
        let (pool, cancel) = (NativePool::new(4).unwrap(), CancelWord::new());
        let (pool, cancel, id) = (&pool, &cancel, 1);
        job.place_density(&Context { pool, cancel, id }, vec![1.0; GRID.node_count()], 0.5)
            .unwrap();
        assert_eq!(holding(&job), expected);
    }
}

/// Where the contact changes with the design, a state without it has to find it first.
#[test]
fn a_run_goes_on_with_its_contact() {
    let grid = Grid {
        cells: [12, 4, 4],
        ..GRID
    };
    let after = |iterations| run(&grid, tilting(&grid, 1.0), EVEN, iterations);
    let whole = after(12);
    let first = after(5);
    let from: State = first.state().clone();
    assert_ne!(
        from.contact,
        after(1).state().contact,
        "the contact has to change on the way"
    );
    let mut rest = Optimization::on_grid(&grid, tilting(&grid, 1.0), EVEN, Some(from.clone())).unwrap();
    // Nothing is searched again.
    iterate(&mut rest, 7).unwrap();
    assert_eq!(
        (rest.state().iterations, &rest.state().contact),
        (12, &whole.state().contact)
    );
    let far = |a: &[f64], b: &[f64]| a.iter().zip(b).fold(0.0, |most: f64, (a, b)| most.max((a - b).abs()));
    assert!(far(&rest.state().design, &whole.state().design) < 1e-5);

    let mut stopped = first;
    until(&mut stopped, 12).unwrap();
    assert_eq!(stopped.state(), whole.state());

    let with_contact = |contact| State {
        contact,
        ..from.clone()
    };
    let mut without = Optimization::on_grid(&grid, tilting(&grid, 1.0), EVEN, Some(with_contact(vec![]))).unwrap();
    while without.state().contact.is_empty() {
        step(&mut without, 2).unwrap();
    }
    assert_eq!((without.state().iterations, &without.state().design), (5, &from.design));
    let found = without.state().contact.iter().zip(&from.contact);
    let other = found.filter(|(a, b)| a != b).count();
    assert!(16 * other <= from.contact.len(), "{other} of {}", from.contact.len());

    let unfit = with_contact(vec![true]);
    let refused = Optimization::on_grid(&grid, tilting(&grid, 1.0), EVEN, Some(unfit))
        .err()
        .unwrap();
    assert!(refused.to_string().contains("saved design"), "{refused}");
}

#[test]
fn the_best_design_is_kept_with_its_contact() {
    let grid = Grid {
        cells: [12, 4, 4],
        ..GRID
    };
    let limited = |most| Parameters {
        max_iterations: 44,
        volume_fraction: 1.0,
        max_displacement: Some(most),
        beta_interval: 3,
        beta_max: 32.0,
        ..EVEN
    };
    let thin = run(&grid, tilting(&grid, 1.0), limited(1e9), 1);
    let most = 0.002 * thin.last().unwrap().displacement.unwrap();
    let mut job = Optimization::on_grid(&grid, tilting(&grid, 1.0), limited(most), None).unwrap();
    job.keep_best(None).unwrap();
    let cx = Context {
        pool: &NativePool::new(4).unwrap(),
        cancel: &CancelWord::new(),
        id: 1,
    };
    // Once the last design is the best, whose iteration changed a contact for the next one, and once one before it
    for (most, best) in [(11, 11), (44, 42)] {
        until(&mut job, most).unwrap();
        assert_eq!(job.show_kept().is_some(), best != most);
        let kept = job.kept().unwrap().iteration;
        assert!(kept.number == best && job.contact(0) != job.state().contact);
        let level = 0.5 * job.physical().iter().fold(0.0, |most: f64, x| most.max(*x));
        let solid = job.solid(&cx, level, 0).unwrap().unwrap();
        let moved = solid.displacement.chunks(3).zip(&solid.density);
        let moved = moved.filter(|(_, density)| **density >= level);
        let moves = moved.map(|(u, _)| u.iter().map(|x| x * x).sum::<f64>().sqrt());
        let far = moves.fold(0.0, f64::max) / kept.displacement.unwrap();
        assert!((far - 1.0).abs() < 1e-5, "{far}");
    }
}

#[test]
fn a_part_that_nothing_holds_is_refused() {
    let refusal = |problem: Problem| {
        let mut job = Optimization::on_grid(&GRID, problem, EVEN, None).unwrap();
        until(&mut job, 1).unwrap_err().to_string()
    };
    let mut problem = block(&GRID, [0.0, 0.0, 1.0], |_| true);
    problem.contacts.retain(|c| c.push[2] < 0.0);
    let message = refusal(problem);
    assert!(message.contains("the forces pull it off them"), "{message}");
}
