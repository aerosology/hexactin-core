//! One design for several loads that do not act together: the weighted mean of their compliances becomes small, or the highest of them.

#[allow(dead_code)]
mod common;

use common::{MATERIAL, SOLID, index, unloaded};
use topo_core::discretization::{CellKind, Grid, Mesh, place};
use topo_core::job::{CancelWord, Context, Job, JobError, Status};
use topo_core::mesh::Folded;
use topo_core::opt::{Iteration, Optimization, State, Stress};
use topo_core::pool::NativePool;
use topo_core::problem::{Contact, FaceSpring, Parameters, Problem, Zone};
use topo_core::symmetry::{Image, Loads, Symmetry, Turn};

type Vec3 = [f64; 3];

const PARAMETERS: Parameters = Parameters {
    volume_fraction: 0.4,
    filter_radius: 1.5,
    move_limit: 0.1,
    beta_interval: 10,
    beta_max: 4.0,
    max_iterations: 25,
    ..SOLID
};
const DOWN: Vec3 = [0.0, -2.0, 0.0];
const ALONG: Vec3 = [3.0, 0.0, 0.0];
const ASIDE: Vec3 = [0.0, 0.0, 1.0];

fn with<T>(threads: usize, run: impl FnOnce(&Context<'_>) -> T) -> T {
    let (pool, cancel) = (NativePool::new(threads).unwrap(), CancelWord::new());
    run(&Context {
        pool: &pool,
        cancel: &cancel,
        id: 1,
    })
}

/// Held at x = 0, with these forces on the other end, each a load of its own.
fn beam(cells: [usize; 3], size: f64, forces: &[Vec3], weights: &[f64]) -> (Grid, Problem) {
    let grid = Grid {
        cells,
        size: [size; 3],
        origin: [0.0; 3],
    };
    let mut problem = unloaded(&grid);
    let count = cells.map(|n| n + 1);
    for node in (0..grid.node_count()).filter(|node| place(count, *node)[0] == 0) {
        problem.fixed[3 * node..][..3].fill(true);
    }
    let spread = |node: usize| {
        let at = place(count, node);
        let half = |d: usize| if at[d] == 0 || at[d] == cells[d] { 0.5 } else { 1.0 };
        let share = half(1) * half(2) / (cells[1] * cells[2]) as f64;
        if at[0] == cells[0] { share } else { 0.0 }
    };
    let on = |force: &Vec3| -> Vec<f64> {
        (0..grid.node_count())
            .flat_map(|n| force.map(|f| f * spread(n)))
            .collect()
    };
    problem.load = forces.iter().flat_map(on).collect();
    problem.weights = weights.to_vec();
    (grid, problem)
}

fn mesh_of(grid: &Grid) -> Mesh {
    let count = grid.cells.map(|n| n + 1);
    let mut mesh = Mesh::default();
    for node in 0..grid.node_count() {
        let at = place(count, node);
        mesh.points.push(std::array::from_fn(|d| at[d] as f64 * grid.size[d]));
    }
    for cell in 0..grid.cell_count() {
        let c = common::corners(grid, place(grid.cells, cell)).map(|node| node as u32);
        mesh.kinds.push(CellKind::Hexahedron);
        mesh.nodes.extend([c[0], c[1], c[3], c[2], c[4], c[5], c[7], c[6]]);
    }
    mesh
}

fn go(job: &mut Optimization, cx: &Context<'_>) -> Vec<Iteration> {
    let mut rows: Vec<Iteration> = vec![];
    loop {
        let status = job.step(cx).unwrap();
        rows.extend(job.last().filter(|i| rows.last().is_none_or(|r| r.number < i.number)));
        if status == Status::Done {
            return rows;
        }
    }
}

fn run(grid: &Grid, problem: Problem, parameters: Parameters, from: Option<State>) -> (Vec<Iteration>, State) {
    let mut job = Optimization::on_grid(grid, problem, parameters, from).unwrap();
    let rows = with(4, |cx| go(&mut job, cx));
    (rows, job.state().clone())
}

fn close(a: f64, b: f64, by: f64) {
    assert!((a - b).abs() <= by * b.abs(), "{a} {b}");
}

fn farthest(a: &[f64], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b).fold(0.0, |most, (a, b)| most.max((a - b).abs()))
}

/// At the least weighted mean every cell between empty and full gains the same for its volume, also with a weight of each load.
#[test]
fn the_run_ends_where_the_weighted_mean_is_least() {
    for body_force in [vec![], vec![[0.0, -0.05, 0.0], [0.1, 0.0, 0.0]]] {
        let (grid, mut problem) = beam([16, 8, 1], 1.0, &[DOWN, ALONG], &[1.0, 2.5]);
        problem.body_force = body_force;
        let parameters = Parameters {
            beta_max: 1.0,
            max_iterations: 600,
            tolerance: 1e-5,
            ..PARAMETERS
        };
        let (rows, state) = run(&grid, problem.clone(), parameters, None);
        let mut job = Optimization::on_grid(&grid, problem, parameters, None).unwrap();
        let found = with(4, |cx| {
            job.evaluate(cx, state.design.clone(), 1.0, Stress::Nothing).unwrap()
        });
        let mean = (found.compliances[0].0 + 2.5 * found.compliances[1].0) / 3.5;
        close(rows.last().unwrap().compliance, mean, 1e-4);
        let between = (0..state.design.len()).filter(|cell| (0.05..0.95).contains(&state.design[*cell]));
        let gain = |cell: usize| {
            let change = |load: usize| found.compliances[load].1[cell];
            (change(0) + 2.5 * change(1)) / found.volume_change[cell]
        };
        let gains: Vec<f64> = between.map(gain).collect();
        assert!(gains.len() > 20, "{}", gains.len());
        for gain in &gains {
            close(*gain, gains[0], 0.01);
        }
    }
}

/// There the loads that count are equally bad, and for some shares of them every cell between empty and full gains the same.
#[test]
fn the_run_ends_where_the_worst_is_least() {
    for body_force in [vec![], vec![[0.0, -0.05, 0.0]]] {
        let weights = [1.0, 2.5, 1.0];
        let little = ALONG.map(|f| 0.1 * f);
        let (grid, mut problem) = beam([16, 8, 1], 1.0, &[DOWN, ALONG.map(|f| 1.7 * f), little], &weights);
        problem.body_force = body_force;
        problem.worst = true;
        let parameters = Parameters {
            beta_max: 1.0,
            max_iterations: 600,
            tolerance: 1e-5,
            ..PARAMETERS
        };
        let (rows, state) = run(&grid, problem.clone(), parameters, None);
        let mut job = Optimization::on_grid(&grid, problem, parameters, None).unwrap();
        let found = with(4, |cx| {
            job.evaluate(cx, state.design.clone(), 1.0, Stress::Nothing).unwrap()
        });
        let counted = |load: usize| weights[load] * found.compliances[load].0;
        close(counted(1), counted(0), 1e-3);
        assert!(counted(2) < 0.5 * counted(0));
        // As both are equally bad, either may be the one that is shown.
        let shown = rows.last().unwrap().compliance;
        let is = |load: usize| (shown / found.compliances[load].0 - 1.0).abs() < 1e-3;
        assert!(is(0) || is(1), "{shown}");

        let between = (0..state.design.len()).filter(|cell| (0.05..0.95).contains(&state.design[*cell]));
        let gain = |cell: usize| {
            [0, 1].map(|load| weights[load] * found.compliances[load].1[cell] / found.volume_change[cell])
        };
        let gains: Vec<_> = between.map(gain).collect();
        assert!(gains.len() > 20, "{}", gains.len());
        // The share of the first load with which they vary least
        let mean = |of: &dyn Fn(&[f64; 2]) -> f64| gains.iter().map(of).sum::<f64>() / gains.len() as f64;
        let [first, second] = [0, 1].map(|load| mean(&|gain| gain[load]));
        let apart = |gain: &[f64; 2]| gain[0] - first - (gain[1] - second);
        let share = -mean(&|gain| (gain[1] - second) * apart(gain)) / mean(&|gain| apart(gain).powi(2));
        assert!(share > 0.1 && share < 0.9, "{share}");
        let both = |[a, b]: [f64; 2]| share * a + (1.0 - share) * b;
        for gain in &gains {
            close(both(*gain), both([first, second]), 0.03);
        }
    }
}

#[test]
fn loads_that_are_never_the_worst_do_not_count() {
    let of = |forces: &[Vec3], weights: &[f64], worst| {
        let (grid, mut problem) = beam([10, 4, 4], 1.0, forces, weights);
        problem.worst = worst;
        let parameters = Parameters {
            max_iterations: 60,
            ..PARAMETERS
        };
        let (rows, state) = run(&grid, problem, parameters, None);
        (rows.last().unwrap().compliance, state.design)
    };
    let one = of(&[DOWN], &[1.0], false);
    assert_eq!(of(&[DOWN], &[3.0], true), one);
    let twice = of(&[DOWN, DOWN], &[1.0, 1.0], true);
    // Here the optimality criteria swing around the best design, and the other update settles.
    assert!(twice.0 < one.0);
    let beside = of(&[DOWN, ASIDE, ALONG], &[1.0, 0.1, 0.01], true);
    close(beside.0, twice.0, 1e-4);
    assert!(farthest(&beside.1, &twice.1) < 1e-2);
    assert!(farthest(&of(&[DOWN, ASIDE], &[0.1, 1.0], true).1, &twice.1) > 0.1);
}

#[test]
fn equal_loads_are_one_and_only_the_ratio_of_the_weights_counts() {
    let of = |forces: &[Vec3], weights: &[f64]| {
        let (grid, problem) = beam([10, 4, 4], 1.0, forces, weights);
        let (rows, state) = run(&grid, problem, PARAMETERS, None);
        (rows.last().unwrap().compliance, state.design)
    };
    let one = of(&[DOWN], &[]);
    assert_eq!(one, of(&[DOWN], &[7.0]));
    let twice = of(&[DOWN, DOWN], &[1.0, 3.0]);
    close(twice.0, one.0, 1e-7);
    assert!(farthest(&twice.1, &one.1) < 1e-4);

    let both = of(&[DOWN, ASIDE], &[1.0, 3.0]);
    let scaled = of(&[DOWN, ASIDE], &[0.2, 0.6]);
    close(scaled.0, both.0, 1e-9);
    assert!(farthest(&scaled.1, &both.1) < 1e-6);
    assert!(farthest(&of(&[DOWN, ASIDE], &[3.0, 1.0]).1, &both.1) > 0.1);
}

/// Each load has a body force and contacts of its own; the first iteration belongs to the even design.
#[test]
fn the_mean_is_that_of_what_each_load_does() {
    let weights = [1.0, 2.0, 3.0];
    let (grid, mut problem) = beam([10, 4, 4], 1.0, &[DOWN, ALONG, ASIDE], &weights);
    problem.body_force = vec![[0.0, -0.02, 0.0], [0.0; 3], [0.01, 0.0, 0.03]];
    let spring = |cell| FaceSpring {
        cell,
        shape: [1.0 / 64.0; 36],
        stiffness: [0.0, 80.0, 0.0],
    };
    let below = (0..4).map(|k| index(grid.cells, [6, 0, k]));
    problem.contacts = below
        .map(|cell| Contact {
            spring: spring(cell),
            push: [0.0, -1.0, 0.0],
        })
        .collect();
    let (rows, state) = run(
        &grid,
        problem.clone(),
        Parameters {
            max_iterations: 1,
            ..PARAMETERS
        },
        None,
    );
    let mut job = Optimization::on_grid(&grid, problem, PARAMETERS, None).unwrap();
    let even = vec![0.4; grid.cell_count()];
    let found = with(2, |cx| job.evaluate(cx, even, 1.0, Stress::Nothing)).unwrap();
    let mean: f64 = found
        .compliances
        .iter()
        .zip(weights)
        .map(|((c, _), w)| w * c / 6.0)
        .sum();
    close(rows[0].compliance, mean, 1e-7);
    assert_eq!(state.contact.len(), 12);
    assert!(state.contact[..4] != state.contact[4..8] || state.contact[..4] != state.contact[8..]);
}

/// One of the forces is kept and the other reversed by each of the mirrorings.
#[test]
fn a_quarter_is_enough_where_each_load_is_kept_or_reversed() {
    let (grid, mean) = beam([12, 6, 6], 1.0, &[DOWN, ASIDE, ALONG], &[1.0, 2.0, 0.5]);
    for problem in [mean.clone(), Problem { worst: true, ..mean }] {
        same_on_a_quarter(&grid, &problem);
    }
}

fn same_on_a_quarter(grid: &Grid, problem: &Problem) {
    let whole = run(grid, problem.clone(), PARAMETERS, None).0;
    let turns = [1, 2].map(Turn::mirror);
    let reversed = [[false, true, false], [false, false, true], [false; 3]];
    let symmetry = Symmetry::new(&turns, [false, true, true]).with_reversed(reversed.to_vec());
    let quarter = Optimization::on_symmetric_grid(grid, None, problem.clone(), &symmetry, PARAMETERS, None).unwrap();

    let image = |turn: Turn, load: usize, axis: usize| Image {
        turn,
        loads: Some(if reversed[load][axis] {
            Loads::Reversed
        } else {
            Loads::Kept
        }),
    };
    let images: Vec<Vec<Image>> = (0..3)
        .map(|load| vec![image(turns[0], load, 1), image(turns[1], load, 2)])
        .collect();
    let mesh = mesh_of(grid);
    let folded = with(2, |cx| Folded::by_load(&mesh, &images, cx)).unwrap();
    let on_mesh = Optimization::on_folded_mesh(&mesh, &folded, problem.clone(), PARAMETERS, None).unwrap();
    for mut job in [quarter, on_mesh] {
        assert_eq!(4 * job.zones().len(), grid.cell_count());
        let share = with(4, |cx| go(&mut job, cx));
        assert_eq!(share.len(), whole.len());
        for (share, whole) in share.iter().zip(&whole) {
            close(share.compliance, whole.compliance, 1e-5);
            close(share.volume, whole.volume, 1e-5);
        }
    }
}

#[test]
fn a_design_for_the_worst_is_symmetric_whatever_the_loads_are() {
    let oblique = [[3.0, -2.0, 0.0], [3.0, 2.0, 1.0]];
    let (grid, mut problem) = beam([10, 4, 4], 1.0, &oblique, &[1.0, 1.1]);
    problem.worst = true;
    let symmetry = Symmetry::new(&[Turn::mirror(1)], [false; 3]);
    let mut job = Optimization::on_symmetric_grid(&grid, None, problem, &symmetry, PARAMETERS, None).unwrap();
    with(4, |cx| go(&mut job, cx));
    let design = &job.state().design;
    let at = |i, j, k| design[index(grid.cells, [i, j, k])];
    for i in 0..10 {
        for (j, k) in (0..2).flat_map(|j| (0..4).map(move |k| (j, k))) {
            assert_eq!(at(i, j, k), at(i, 3 - j, k));
        }
    }
}

#[test]
fn a_run_goes_on_as_if_it_had_not_stopped_and_threads_do_not_matter() {
    for (weight, worst) in [(0.0, false), (0.05, false), (0.0, true), (0.05, true)] {
        let setup = || {
            let (grid, mut problem) = beam([10, 4, 4], 1.0, &[DOWN, ASIDE], &[1.0, 2.0]);
            problem.worst = worst;
            if weight > 0.0 {
                problem.body_force = vec![[0.0, -weight, 0.0]];
            }
            (grid, problem)
        };
        let (grid, problem) = setup();
        let of = |threads| {
            let mut job = Optimization::on_grid(&grid, problem.clone(), PARAMETERS, None).unwrap();
            let rows = with(threads, |cx| go(&mut job, cx));
            (rows, job.state().clone())
        };
        let (rows, state) = of(4);
        assert_eq!((rows.clone(), state.clone()), of(1));

        let first = Parameters {
            max_iterations: 12,
            ..PARAMETERS
        };
        let (_, stopped) = run(&grid, problem.clone(), first, None);
        assert_eq!(stopped.iterations, 12);
        let (rest, end) = run(&grid, problem, PARAMETERS, Some(stopped));
        assert_eq!(rest.len(), 13);
        close(rest.last().unwrap().compliance, rows.last().unwrap().compliance, 1e-6);
        assert!(farthest(&end.design, &state.design) < 1e-3);
    }
}

#[test]
fn neither_units_nor_the_mesh_matter() {
    for worst in [false, true] {
        let of = |n, unit, force| heavy_beam(worst, n, unit, force);
        let one = of(1, 1.0, 1.0);
        for (unit, force) in [(1e-3, 1.0), (25.4, 4.448)] {
            let other = of(1, unit, force);
            close(other.0, one.0, 1e-6);
            assert!(farthest(&other.1, &one.1) < 1e-3);
        }
        let [fine, finer] = [2, 3].map(|n| of(n, 1.0, 1.0).0);
        close(fine, finer, 0.05);
    }
}

/// The compliance by the units, and the design
fn heavy_beam(worst: bool, n: usize, unit: f64, force: f64) -> (f64, Vec<f64>) {
    let scaled = |f: Vec3| f.map(|f| force * f);
    let (grid, mut problem) = beam(
        [10 * n, 4 * n, 4 * n],
        unit / n as f64,
        &[scaled(DOWN), scaled(ASIDE)],
        &[1.0, 2.0],
    );
    problem.body_force = vec![scaled([0.0, -0.01 / unit.powi(3), 0.0])];
    problem.material.young = MATERIAL.young * force / unit.powi(2);
    problem.zones[0] = Zone::Solid;
    problem.worst = worst;
    let parameters = Parameters {
        filter_radius: 1.5 * unit,
        ..PARAMETERS
    };
    let (rows, state) = run(&grid, problem, parameters, None);
    (rows.last().unwrap().compliance / (force * unit), state.design)
}

#[test]
fn only_the_ratio_of_the_weights_matters() {
    let of = |weights: [f64; 2]| {
        let (grid, problem) = beam([4, 2, 2], 1.0, &[DOWN, ASIDE], &weights);
        run(&grid, problem, PARAMETERS, None).1.design
    };
    // The sum of the larger ones is too large for a number.
    for factor in [f64::MIN_POSITIVE, 1.5 * 2f64.powi(1022)] {
        assert_eq!(of([factor, 2.0 * factor]), of([1.0, 2.0]));
    }
}

#[test]
fn what_does_not_fit_together_is_refused() {
    let refusal = |weights: &[f64], parameters: Parameters| {
        let (grid, problem) = beam([4, 2, 2], 1.0, &[DOWN, ASIDE], weights);
        let started = Optimization::on_grid(&grid, problem, parameters, None);
        let ended = started.and_then(|mut job| with(1, |cx| job.step(cx)));
        match ended {
            Err(JobError::BadInput(why)) => why,
            other => format!("{other:?}"),
        }
    };
    assert_eq!(refusal(&[1.0, 2.0], PARAMETERS), "Ok(Running)");
    assert!(refusal(&[], PARAMETERS).contains("needs a weight for each"));
    assert!(refusal(&[1.0], PARAMETERS).contains("1 weights for 2 loads"));
    for wrong in [0.0, -1.0, f64::NAN, f64::INFINITY] {
        assert!(refusal(&[1.0, wrong], PARAMETERS).contains("must be above 0"));
    }
    let limited = Parameters {
        volume_fraction: 1.0,
        max_displacement: Some(1.0),
        ..PARAMETERS
    };
    assert!(refusal(&[1.0, 2.0], limited).contains("one load only"));
    let (grid, problem) = beam([4, 2, 2], 1.0, &[DOWN], &[1.0]);
    let one = Optimization::on_grid(&grid, problem, limited, None).err().unwrap();
    assert!(one.to_string().contains("not for load cases"));
}
