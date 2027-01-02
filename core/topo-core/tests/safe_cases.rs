//! The part that is as light as possible while its stress stays below a limit under each of several loads that do not act together.

use topo_core::discretization::{CellKind, Grid, Mesh, number, place};
use topo_core::job::{CancelWord, Context, Job, Status};
use topo_core::opt::{Iteration, Optimization, State};
use topo_core::pool::NativePool;
use topo_core::problem::{Block, Condition, Material, Parameters, Problem, Zone};
use topo_core::symmetry::{Symmetry, Turn};

/// The full beam has about a third of it under each load.
const MOST: f64 = 10.0;
const PARAMETERS: Parameters = Parameters {
    volume_fraction: 1.0,
    penalty: 3.0,
    epsilon: 1e-6,
    filter_radius: 0.12,
    move_limit: 0.05,
    beta_interval: 20,
    beta_max: 32.0,
    max_iterations: 125,
    tolerance: 1e-9,
    max_compliance: None,
    max_displacement: None,
    max_stress: Some(MOST),
    least_frequency: None,
    conservatism: None,
    bending_modes: false,
    solver_tolerance: None,
};
/// So close to support and load the stress may be higher.
const REACH: f64 = 0.15;
const DOWN: [f64; 2] = [0.0, -1.0];
const ALONG: [f64; 2] = [5.0, 0.0];

fn with<T>(threads: usize, run: impl FnOnce(&Context<'_>) -> T) -> T {
    let (pool, cancel) = (NativePool::new(threads).unwrap(), CancelWord::new());
    run(&Context {
        pool: &pool,
        cancel: &cancel,
        id: 1,
    })
}

/// A plane cantilever of 3 by 1 `unit`, `n` cells high, with these tractions in the middle of its end, each a load of its own, by `force`.
fn beam(n: usize, [unit, force]: [f64; 2], loads: &[[f64; 2]]) -> (Grid, Problem) {
    let h = unit / n as f64;
    let grid = Grid {
        cells: [3 * n, n, 1],
        size: [h, h, unit],
        origin: [0.0; 3],
    };
    let block = |min: [f64; 3], max: [f64; 3]| {
        vec![Block {
            min: min.map(|x| x * unit),
            max: max.map(|x| x * unit),
        }]
    };
    let material = Material {
        young: 1000.0 * force,
        poisson: 0.3,
    };
    let under = |[x, y]: [f64; 2]| {
        let conditions = [
            Condition::Fixed {
                blocks: block([0.0; 3], [0.0, 1.0, 1.0]),
                components: [true; 3],
            },
            Condition::Fixed {
                blocks: block([0.0; 3], [3.0, 1.0, 1.0]),
                components: [false, false, true],
            },
            Condition::Load {
                blocks: block([3.0, 0.375, 0.0], [3.0, 0.625, 1.0]),
                traction: [x * force, y * force, 0.0],
            },
            Condition::Zone {
                blocks: block([2.875, 0.375, 0.0], [3.0, 0.625, 1.0]),
                zone: Zone::Solid,
            },
        ];
        grid.problem(material, &conditions).unwrap()
    };
    let mut problem = under(loads[0]);
    problem.load = loads.iter().flat_map(|load| under(*load).load).collect();
    problem.weights = vec![1.0; loads.len()];
    let spared = (0..grid.node_count()).map(|node| {
        let [i, j, _] = place(grid.cells.map(|c| c + 1), node);
        let [x, y] = [i, j].map(|i| i as f64 / n as f64);
        let from_load = (3.0 - x).hypot((0.375 - y).max(y - 0.625).max(0.0));
        x.min(from_load) < REACH
    });
    problem.spared = spared.collect();
    (grid, problem)
}

fn for_iterations(max_iterations: usize) -> Parameters {
    Parameters {
        max_iterations,
        ..PARAMETERS
    }
}

/// For comparisons: with many iterations even the rounding of the solver grows.
fn exactly(max_iterations: usize) -> Parameters {
    Parameters {
        solver_tolerance: Some(1e-10),
        ..for_iterations(max_iterations)
    }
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

/// Of the finished part where it counts, under each load by what is allowed
fn shares(job: &mut Optimization, spared: &[bool], cx: &Context<'_>) -> Vec<f64> {
    let loads = job.loads();
    let highest = |load| {
        let solid = job.solid(cx, 0.5, load).unwrap().unwrap();
        let nodes = solid.stress.iter().zip(&solid.density).zip(spared);
        let nodes = nodes.filter(|((_, density), spared)| **density >= 0.5 && !**spared);
        nodes.map(|((stress, _), _)| *stress).fold(0.0, f64::max) / MOST
    };
    (0..loads).map(highest).collect()
}

#[test]
fn the_part_is_light_and_safe_under_each_load() {
    with(4, |cx| {
        // What carries one load does not carry the other.
        for loads in [&[DOWN][..], &[DOWN, ALONG], &[ALONG, DOWN]] {
            let (grid, problem) = beam(24, [1.0; 2], loads);
            let spared = problem.spared.clone();
            let mut job = Optimization::on_grid(&grid, problem, PARAMETERS, None).unwrap();
            job.keep_best(None).unwrap();
            go(&mut job, cx);
            let best = job.show_kept().unwrap();
            let shares = shares(&mut job, &spared, cx);
            let highest = shares.iter().copied().fold(0.0, f64::max);
            assert!((best.stress.unwrap() / MOST / highest - 1.0).abs() < 1e-4);
            assert!((0.75..1.0001).contains(&highest), "{loads:?}: {shares:?}");
            assert!(best.volume < 0.35, "{loads:?}: {}", best.volume);
        }
    });
}

#[test]
fn one_load_case_is_none_and_weights_do_not_count() {
    with(2, |cx| {
        let run = |loads: &[[f64; 2]], weights: &[f64]| {
            let (grid, mut problem) = beam(12, [1.0; 2], loads);
            problem.weights = weights.to_vec();
            go(
                &mut Optimization::on_grid(&grid, problem, for_iterations(75), None).unwrap(),
                cx,
            )
        };
        assert_eq!(run(&[DOWN], &[3.0]), run(&[DOWN], &[]));
        assert_eq!(run(&[DOWN, ALONG], &[3.0, 0.1]), run(&[DOWN, ALONG], &[1.0, 1.0]));
    });
}

/// Before the design is made sharp, which leaves one of several parts that are about as good
#[test]
fn neither_units_nor_the_mesh_matter() {
    with(4, |cx| {
        let run = |n, unit: f64, force: f64| {
            let (grid, problem) = beam(n, [unit, force], &[DOWN, ALONG]);
            let parameters = Parameters {
                filter_radius: unit * PARAMETERS.filter_radius,
                max_stress: Some(force * MOST),
                ..exactly(50)
            };
            let mut job = Optimization::on_grid(&grid, problem, parameters, None).unwrap();
            let last = *go(&mut job, cx).last().unwrap();
            (last.volume, last.stress.unwrap() / force)
        };
        let [coarse, fine] = [16, 32].map(|n| run(n, 1.0, 1.0));
        for ((volume, stress), n, [unit, force], close) in [
            (coarse, 16, [1e-3, 1.0], 1e-5),
            (coarse, 16, [1e3, 1e4], 1e-5),
            (fine, 48, [1.0; 2], 0.01),
        ] {
            let (v, s) = run(n, unit, force);
            let far = (v / volume - 1.0).abs().max((s / stress - 1.0).abs());
            assert!(far < close, "{n} {unit} {force}: {v} {volume} {s} {stress}");
        }
    });
}

/// The plane reverses one load and keeps the other.
#[test]
fn a_half_agrees_with_the_whole_on_any_number_of_threads() {
    let (grid, problem) = beam(16, [1.0; 2], &[DOWN, ALONG]);
    let run = |halved, threads| {
        with(threads, |cx| {
            let symmetry = Symmetry::new(&[Turn::mirror(1)], [false, halved, false]);
            let symmetry = symmetry.with_reversed(vec![[false, halved, false], [false; 3]]);
            let job = Optimization::on_symmetric_grid(&grid, None, problem.clone(), &symmetry, exactly(70), None);
            go(&mut job.unwrap(), cx)
        })
    };
    let half = run(true, 1);
    assert_eq!(half, run(true, 3));
    let whole = run(false, 3);
    assert_eq!(half.len(), 70);
    for (a, b) in half.iter().zip(&whole) {
        let far = (a.stress.unwrap() / b.stress.unwrap() - 1.0).abs();
        assert!(far < 2e-3 && (a.volume - b.volume).abs() < 1e-4, "{a:?} {b:?}");
    }
}

#[test]
fn a_saved_run_goes_on_where_it_was() {
    with(2, |cx| {
        let (grid, problem) = beam(16, [1.0; 2], &[DOWN, ALONG]);
        let run = |from: Option<State>, most| {
            let mut job = Optimization::on_grid(&grid, problem.clone(), for_iterations(most), from).unwrap();
            go(&mut job, cx);
            job.state().clone()
        };
        let whole = run(None, 75);
        assert_eq!(whole.finished.len(), 2);
        // Between and at the iterations that look at the finished part
        for at in [5, 70, 71, 72] {
            let rest = run(Some(run(None, at)), 75);
            let pairs = rest.design.iter().zip(&whole.design);
            let pairs = pairs.chain(rest.finished.iter().zip(&whole.finished));
            let far = pairs.map(|(a, b)| (a - b).abs()).fold(0.0, f64::max);
            assert!(far < 1e-4, "from {at}: {far}");
        }
        let one = State {
            finished: vec![1.0],
            ..whole
        };
        assert!(Optimization::on_grid(&grid, problem.clone(), for_iterations(80), Some(one)).is_err());
    });
}

/// The same cells as a free mesh
#[test]
fn a_free_mesh_agrees_with_the_grid() {
    let (grid, problem) = beam(16, [1.0; 2], &[DOWN, ALONG]);
    let count = grid.cells.map(|c| c + 1);
    let point = |node| {
        let at = place(count, node);
        std::array::from_fn(|d| at[d] as f64 * grid.size[d])
    };
    let corners = |cell| {
        let [i, j, k] = place(grid.cells, cell);
        let base = [[0, 0], [1, 0], [1, 1], [0, 1]];
        [0, 1].map(|up| base.map(|[x, y]| number(count, [i + x, j + y, k + up]) as u32))
    };
    let mesh = Mesh {
        points: (0..grid.node_count()).map(point).collect(),
        kinds: vec![CellKind::Hexahedron; grid.cell_count()],
        nodes: (0..grid.cell_count()).flat_map(corners).flatten().collect(),
    };
    with(4, |cx| {
        let parameters = Parameters {
            beta_interval: 12,
            ..exactly(42)
        };
        let on_cubes = Optimization::on_grid(&grid, problem.clone(), parameters, None);
        let on_mesh = Optimization::on_mesh(&mesh, problem.clone(), parameters, None);
        let [on_cubes, on_mesh] = [on_cubes, on_mesh].map(|job| go(&mut job.unwrap(), cx));
        for (a, b) in on_cubes.iter().zip(&on_mesh) {
            let far = (a.stress.unwrap() / b.stress.unwrap() - 1.0).abs();
            assert!(far < 1e-6 && (a.volume - b.volume).abs() < 1e-6, "{a:?} {b:?}");
        }
    });
}

/// Under a weight the lighter part has less of it, in each case.
#[test]
fn the_weight_of_the_part_counts() {
    with(4, |cx| {
        let run = |weight: f64| {
            let (grid, mut problem) = beam(16, [1.0; 2], &[DOWN, ALONG]);
            problem.body_force = vec![[0.0, -weight, 0.0]; 2];
            let mut job = Optimization::on_grid(&grid, problem, for_iterations(60), None).unwrap();
            go(&mut job, cx).last().unwrap().volume
        };
        let [without, with] = [run(0.0), run(0.25)];
        assert!(with > 1.05 * without, "{without} {with}");
    });
}
