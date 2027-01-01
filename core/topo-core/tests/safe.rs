//! The part that is as light as possible while its stress stays below a limit.

use topo_core::discretization::{CellKind, Grid, Mesh, number, place};
use topo_core::job::{CancelWord, Context, Job, JobError, Status};
use topo_core::opt::{Iteration, Optimization, State};
use topo_core::pool::NativePool;
use topo_core::problem::{Block, Condition, Material, Parameters, Problem, Zone};
use topo_core::symmetry::{Symmetry, Turn};

const PARAMETERS: Parameters = Parameters {
    volume_fraction: 1.0,
    penalty: 3.0,
    epsilon: 1e-6,
    filter_radius: 0.12,
    move_limit: 0.02,
    beta_interval: 25,
    beta_max: 128.0,
    max_iterations: 200,
    tolerance: 1e-9,
    max_compliance: None,
    max_displacement: None,
    max_stress: Some(MOST),
    conservatism: None,
    bending_modes: false,
    solver_tolerance: None,
};

/// The full beam has about a third of it.
const MOST: f64 = 10.0;

/// So close to support and load the stress may be higher.
const REACH: f64 = 0.15;

fn with<T>(threads: usize, run: impl FnOnce(&Context<'_>) -> T) -> T {
    let (pool, cancel) = (NativePool::new(threads).unwrap(), CancelWord::new());
    run(&Context {
        pool: &pool,
        cancel: &cancel,
        id: 1,
    })
}

/// A plane cantilever of 3 by 1 `unit`, `n` cells high, with a load in the middle of its end, where some material stays.
fn beam(n: usize, unit: f64, force: f64) -> (Grid, Problem) {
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
            traction: [0.0, -force, 0.0],
        },
        Condition::Zone {
            blocks: block([2.875, 0.375, 0.0], [3.0, 0.625, 1.0]),
            zone: Zone::Solid,
        },
    ];
    let material = Material {
        young: 1000.0 * force,
        poisson: 0.3,
    };
    let mut problem = grid.problem(material, &conditions).unwrap();
    let spared = (0..grid.node_count()).map(|node| {
        let [i, j, _] = place(grid.cells.map(|c| c + 1), node);
        let [x, y] = [i, j].map(|i| i as f64 / n as f64);
        let from_load = (3.0 - x).hypot((0.375 - y).max(y - 0.625).max(0.0));
        x.min(from_load) < REACH
    });
    problem.spared = spared.collect();
    (grid, problem)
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

/// Of the finished part, where it counts
fn highest(job: &mut Optimization, spared: &[bool], cx: &Context<'_>) -> f64 {
    let solid = job.solid(cx, 0.5, 0).unwrap().unwrap();
    let nodes = solid.stress.iter().zip(&solid.density).zip(spared);
    let nodes = nodes.filter(|((_, density), spared)| **density >= 0.5 && !**spared);
    nodes.map(|((stress, _), _)| *stress).fold(0.0, f64::max)
}

/// With any unit, force and size of the cells. The stress still changes a little from one iteration to the next.
#[test]
fn the_stress_comes_close_to_its_limit() {
    let run = |n: usize, unit: f64, force: f64, max_iterations| {
        with(4, |cx| {
            let (grid, problem) = beam(n, unit, force);
            let spared = problem.spared.clone();
            let parameters = Parameters {
                filter_radius: unit * PARAMETERS.filter_radius,
                max_stress: Some(force * MOST),
                max_iterations,
                ..PARAMETERS
            };
            let mut job = Optimization::on_grid(&grid, problem, parameters, None).unwrap();
            let last = *go(&mut job, cx).last().unwrap();
            assert_eq!(last.displacement, None);
            if max_iterations == 200 {
                let stress = highest(&mut job, &spared, cx);
                assert!((last.stress.unwrap() / stress - 1.0).abs() < 1e-4);
            }
            (last.volume, last.stress.unwrap() / (force * MOST))
        })
    };
    for n in [16, 32] {
        let (volume, share) = run(n, 1.0, 1.0, 200);
        assert!((0.7..1.1).contains(&share) && volume < 0.42, "{n}: {share} {volume}");
    }
    // Before the design is made sharp, which leaves one of several parts that are about as good
    let (volume, share) = run(16, 1.0, 1.0, 60);
    for (n, unit, force, close) in [(16, 1e-3, 1.0, 1e-5), (16, 1e3, 1e4, 1e-5), (32, 1.0, 1.0, 0.03)] {
        let (v, s) = run(n, unit, force, 60);
        let far = (v / volume - 1.0).abs().max((s / share - 1.0).abs());
        assert!(far < close, "{n} {unit} {force}: {v} {volume} {s} {share}");
    }
}

#[test]
fn a_half_agrees_with_the_whole_on_any_number_of_threads() {
    let (grid, problem) = beam(16, 1.0, 1.0);
    let run = |halved, threads| {
        with(threads, |cx| {
            // The load is reversed across the plane.
            let symmetry = Symmetry::new(&[Turn::mirror(1)], [false, halved, false]);
            let symmetry = symmetry.with_reversed(vec![[false, halved, false]]);
            let parameters = Parameters {
                max_iterations: 50,
                ..PARAMETERS
            };
            let job = Optimization::on_symmetric_grid(&grid, None, problem.clone(), &symmetry, parameters, None);
            go(&mut job.unwrap(), cx)
        })
    };
    let half = run(true, 1);
    assert_eq!(half, run(true, 3));
    let whole = run(false, 3);
    assert_eq!(half.len(), 50);
    for (a, b) in half.iter().zip(&whole) {
        let far = (a.stress.unwrap() / b.stress.unwrap() - 1.0).abs();
        assert!(far < 2e-3 && (a.volume - b.volume).abs() < 1e-4, "{a:?} {b:?}");
    }
}

#[test]
fn a_saved_run_goes_on_where_it_was() {
    with(2, |cx| {
        let (grid, problem) = beam(16, 1.0, 1.0);
        let run = |from: Option<State>, most| {
            let parameters = Parameters {
                max_iterations: most,
                ..PARAMETERS
            };
            let mut job = Optimization::on_grid(&grid, problem.clone(), parameters, from).unwrap();
            go(&mut job, cx);
            job.state().clone()
        };
        let whole = run(None, 85);
        assert!(whole.finished != 1.0);
        for at in [5, 80] {
            let rest = run(Some(run(None, at)), 85);
            let far = rest.design.iter().zip(&whole.design).map(|(a, b)| (a - b).abs());
            let far = far.fold((rest.finished - whole.finished).abs(), f64::max);
            assert!(far < 1e-4, "from {at}: {far}");
        }
    });
}

/// The same cells as a free mesh
#[test]
fn a_free_mesh_keeps_the_limit() {
    let (grid, problem) = beam(16, 1.0, 1.0);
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
            max_iterations: 60,
            ..PARAMETERS
        };
        let spared = problem.spared.clone();
        let mut on_cubes = Optimization::on_grid(&grid, problem.clone(), parameters, None).unwrap();
        let mut on_mesh = Optimization::on_mesh(&mesh, problem.clone(), parameters, None).unwrap();
        for (a, b) in go(&mut on_cubes, cx).iter().zip(&go(&mut on_mesh, cx)) {
            let far = (a.stress.unwrap() / b.stress.unwrap() - 1.0).abs();
            assert!(far < 1e-3 && (a.volume - b.volume).abs() < 1e-3, "{a:?} {b:?}");
        }
        let mut job = Optimization::on_mesh(&mesh, problem, PARAMETERS, None).unwrap();
        let last = *go(&mut job, cx).last().unwrap();
        let share = highest(&mut job, &spared, cx) / MOST;
        assert!((0.7..1.1).contains(&share) && last.volume < 0.42, "{share} {last:?}");
    });
}

/// A weight as large as the load for the full beam. The lighter part has less of it.
#[test]
fn the_weight_of_the_part_counts() {
    with(4, |cx| {
        let run = |weight: f64| {
            let (grid, mut problem) = beam(16, 1.0, 1.0);
            let parameters = Parameters {
                max_iterations: 60,
                ..PARAMETERS
            };
            problem.body_force = vec![[0.0, -weight, 0.0]];
            let mut job = Optimization::on_grid(&grid, problem, parameters, None).unwrap();
            let last = *go(&mut job, cx).last().unwrap();
            (last.stress.unwrap() / MOST, last.volume)
        };
        let [without, with] = [run(0.0), run(0.25 / 3.0)];
        assert!(
            (0.7..1.1).contains(&with.0) && with.1 > 1.03 * without.1,
            "{without:?} {with:?}"
        );
    });
}

/// Of a part whose surface cuts the grid
#[test]
fn slivers_of_cells_and_what_lies_beside_the_part_do_not_count() {
    let (grid, problem) = beam(16, 1.0, 1.0);
    let row = |cell| place(grid.cells, cell)[1];
    let run = |topmost: f32, problem: &Problem| {
        let shares = |cell| [if row(cell) == 15 { topmost } else { 1.0 }; 8];
        let inside: Vec<[f32; 8]> = (0..grid.cell_count()).map(shares).collect();
        let parameters = Parameters {
            move_limit: 1e-4,
            beta_interval: 1,
            max_iterations: 3,
            ..PARAMETERS
        };
        Optimization::on_cut_grid(&grid, &inside, problem.clone(), parameters, None)
            .map(|mut job| with(2, |cx| go(&mut job, cx)[2].stress.unwrap()))
    };
    let without = run(0.0, &problem).unwrap();
    for sliver in [1e-3, 0.02] {
        let stress = run(sliver, &problem).unwrap();
        assert!((stress / without - 1.0).abs() < 0.03, "{sliver}: {stress} {without}");
    }
    let mut problem = problem;
    for (node, spared) in problem.spared.iter_mut().enumerate() {
        *spared = place(grid.cells.map(|c| c + 1), node)[1] < 16;
    }
    let refused = run(0.0, &problem).unwrap_err().to_string();
    assert!(refused.contains("no place is left"), "{refused}");
}

#[test]
fn what_cannot_be_is_refused() {
    let refusal = |change: &dyn Fn(&mut Problem, &mut Parameters)| {
        let (grid, mut problem) = beam(8, 1.0, 1.0);
        let mut parameters = PARAMETERS;
        change(&mut problem, &mut parameters);
        let step = |mut job: Optimization| with(2, |cx| job.step(cx));
        let refused: Result<_, JobError> = Optimization::on_grid(&grid, problem, parameters, None).and_then(step);
        refused.err().map_or(String::new(), |e| e.to_string())
    };
    let says = |text: &str, words: &str| assert!(text.contains(words), "{text}");
    assert_eq!(refusal(&|_, _| ()), "");
    // Even the full part has more: it stays full.
    assert_eq!(refusal(&|_, parameters| parameters.max_stress = Some(1e-3)), "");
    says(
        &refusal(&|_, parameters| parameters.max_stress = Some(0.0)),
        "limit of the stress",
    );
    says(
        &refusal(&|_, parameters| parameters.max_displacement = Some(1.0)),
        "not both",
    );
    says(
        &refusal(&|_, parameters| parameters.volume_fraction = 0.5),
        "has to be 1",
    );
    says(&refusal(&|problem, _| problem.spared.fill(true)), "no place is left");
    says(&refusal(&|problem, _| problem.spared.truncate(3)), "spared nodes");
    let mechanism = |problem: &mut Problem, parameters: &mut Parameters| {
        problem.output = problem.load.clone();
        parameters.max_compliance = Some(1.0);
    };
    says(&refusal(&mechanism), "a mechanism has to move");
}
