//! A body force: what a part does under its own weight, and designs that carry themselves.

mod common;

use common::{MATERIAL, SOLID, index, iterate, unloaded};
use topo_core::discretization::{CellKind, Grid, Mesh};
use topo_core::job::{CancelWord, Context, Job};
use topo_core::opt::{Optimization, Solid, State, Stress};
use topo_core::pool::NativePool;
use topo_core::problem::{Block, Condition, Parameters, Problem, Zone};

fn with<T>(threads: usize, run: impl FnOnce(&Context<'_>) -> T) -> T {
    let (pool, cancel) = (NativePool::new(threads).unwrap(), CancelWord::new());
    run(&Context {
        pool: &pool,
        cancel: &cancel,
        id: 1,
    })
}

/// Not at a density of ½, which the filter gives the nodes between solid and void cells up to rounding.
fn solid(job: &mut Optimization) -> Option<Solid> {
    with(4, |cx| job.solid(cx, 0.45, 0)).unwrap()
}

fn grid(cells: [usize; 3], size: [f64; 3]) -> Grid {
    Grid {
        cells,
        size,
        origin: [0.0; 3],
    }
}

/// The cells of the grid as a free mesh
fn mesh(grid: &Grid) -> Mesh {
    let count = grid.cells.map(|n| n + 1);
    let [nx, ny, _] = grid.cells;
    let mut mesh = Mesh::default();
    for node in 0..grid.node_count() {
        let at = [node % count[0], node / count[0] % count[1], node / count[0] / count[1]];
        mesh.points.push(std::array::from_fn(|d| at[d] as f64 * grid.size[d]));
    }
    for cell in 0..grid.cell_count() {
        let corners = common::corners(grid, [cell % nx, cell / nx % ny, cell / nx / ny]);
        mesh.kinds.push(CellKind::Hexahedron);
        mesh.nodes.extend([0, 1, 3, 2, 4, 5, 7, 6].map(|c| corners[c] as u32));
    }
    mesh
}

/// Hangs from its upper end with this weight per volume; it stretches along z only.
fn column(grid: &Grid, weight: f64) -> Problem {
    let mut problem = unloaded(grid);
    problem.material.poisson = 0.0;
    problem.body_force = vec![[0.0, 0.0, -weight]];
    let below = problem.fixed.len() - 3 * (grid.cells[0] + 1) * (grid.cells[1] + 1);
    problem.fixed[below..].fill(true);
    problem
}

fn close(found: f64, expected: f64, tolerance: f64) {
    assert!((found / expected - 1.0).abs() < tolerance, "{found} {expected}");
}

/// Its lower end moves by γ L² / 2E, its compliance is γ² L³ A / 3E, and the stress γ (L - z).
#[test]
fn a_hanging_column_stretches_as_in_the_book() {
    for (n, unit) in [(8, 1.0), (16, 1.0), (16, 1e-3), (16, 1e3)] {
        let grid = grid([2, 2, n], [0.5 * unit, 0.5 * unit, 8.0 * unit / n as f64]);
        let (weight, length) = (0.3 / unit, 8.0 * unit);
        // A quarter of a layer of cells is cut off on one side, and nearly all of one on the other.
        let cut: Vec<[f32; 8]> = (0..grid.cell_count())
            .map(|cell| std::array::from_fn(|q| [[0.01, 0.02], [1.0, 0.5]][cell % 2][q % 2]))
            .collect();
        let area = [1.0, 1.0, 0.3825].map(|share| share * unit * unit);
        let parameters = Parameters {
            filter_radius: 0.6 * unit,
            ..SOLID
        };
        let jobs = [
            Optimization::on_grid(&grid, column(&grid, weight), parameters, None),
            Optimization::on_mesh(&mesh(&grid), column(&grid, weight), parameters, None),
            Optimization::on_cut_grid(&grid, &cut, column(&grid, weight), parameters, None),
        ];
        for (job, area) in jobs.into_iter().zip(area) {
            let mut job = job.unwrap();
            let moved = weight * length * length / (2.0 * MATERIAL.young);
            let found = with(4, |cx| {
                job.evaluate(cx, vec![1.0; grid.cell_count()], 1.0, Stress::Nothing)
            })
            .unwrap();
            let compliance = weight * weight * length.powi(3) * area / (3.0 * MATERIAL.young);
            close(found.compliances[0].0, compliance, 0.6 / (n * n) as f64);
            let solid = solid(&mut job).unwrap();
            close(solid.displacement[2], -moved, 1e-5);
            let middle = 9 * (n / 2) + 4;
            close(solid.stress[middle], weight * length / 2.0, 1e-5);
        }
    }
}

/// The lowest piece is held sideways at best, so it must not pull on the part or make it a part that carries nothing.
#[test]
fn a_loose_piece_of_a_finished_part_weighs_nothing() {
    let grid = grid([2, 2, 16], [0.5; 3]);
    let design: Vec<f64> = (0..64).map(|cell| f64::from(!(12..32).contains(&cell))).collect();
    let parameters = Parameters {
        filter_radius: 0.01,
        epsilon: 1e-3,
        ..SOLID
    };
    for sideways in [false, true] {
        let problem = || {
            let mut problem = column(&grid, 0.3);
            problem.fixed[..27].iter_mut().step_by(3).for_each(|x| *x = sideways);
            problem
        };
        let mut on_grid = Optimization::on_grid(&grid, problem(), parameters, None).unwrap();
        let mut on_mesh = Optimization::on_mesh(&mesh(&grid), problem(), parameters, None).unwrap();
        let mut ends = vec![];
        for job in [&mut on_grid, &mut on_mesh] {
            with(4, |cx| job.evaluate(cx, design.clone(), 64.0, Stress::Nothing)).unwrap();
            let displacement = solid(job).unwrap().displacement;
            // About where the density is ½, at the lower end of the part
            ends.push(displacement[3 * 9 * 8 + 2]);
            close(ends[0], -0.3 * 16.0 / 200.0, 0.1);
        }
        close(ends[1], ends[0], 1e-6);

        let density: Vec<f64> = (0..153).map(|node| f64::from(!(27..72).contains(&node))).collect();
        let volumes = with(4, |cx| on_grid.place_density(cx, density, 0.5)).unwrap();
        let load = on_grid.load(0).unwrap().unwrap().into_owned();
        let weight = -load.iter().skip(2).step_by(3).sum::<f64>();
        close(weight, 0.3 * volumes.of_nodes.iter().sum::<f64>(), 1e-12);
        close(weight, 0.3 * 4.0, 0.1);
        assert!(load[..3 * 63].iter().all(|f| *f == 0.0));
        let moved = with(4, |cx| on_grid.displace(cx, 0, &load, false)).unwrap().unwrap();
        close(moved[3 * 9 * 8 + 2], ends[0], 0.1);
    }
}

/// Such a piece can be left of a result that is meshed anew, all of it solid.
#[test]
fn a_loose_body_of_a_mesh_weighs_nothing() {
    let grid = grid([2, 2, 4], [0.5; 3]);
    let compliance = |with_loose: bool| {
        let (mut mesh, mut problem) = (mesh(&grid), column(&grid, 0.3));
        if with_loose {
            let count = mesh.points.len();
            mesh.points.extend_from_within(..);
            mesh.points[count..].iter_mut().for_each(|p| p[0] += 3.0);
            mesh.kinds.extend_from_within(..);
            let nodes: Vec<u32> = mesh.nodes.iter().map(|node| node + count as u32).collect();
            mesh.nodes.extend(nodes);
            problem.zones.extend_from_within(..);
            problem.load.resize(6 * count, 0.0);
            problem.fixed.resize(6 * count, false);
        }
        let cells = mesh.kinds.len();
        let mut job = Optimization::on_mesh(&mesh, problem, SOLID, None).unwrap();
        with(4, |cx| job.evaluate(cx, vec![1.0; cells], 1.0, Stress::Nothing))
            .unwrap()
            .compliances[0]
            .0
    };
    close(compliance(true), compliance(false), 1e-6);
}

/// A deck held at both ends that stays solid, in a wide plate, with `n` cells along half a unit.
fn bridge(n: usize, unit: f64, force: f64) -> (Grid, Problem, Parameters) {
    let grid = grid([12 * n, 6 * n, 1], [0.5 * unit / n as f64, 0.5 * unit / n as f64, unit]);
    let block = |min: [f64; 3], max: [f64; 3]| {
        let scale = |p: [f64; 3]| p.map(|x| x * unit);
        vec![Block {
            min: scale(min),
            max: scale(max),
        }]
    };
    let conditions = [
        Condition::Fixed {
            blocks: [
                block([0.0; 3], [0.0, 1.0, 1.0]),
                block([6.0, 0.0, 0.0], [6.0, 1.0, 1.0]),
            ]
            .concat(),
            components: [true, true, false],
        },
        Condition::Zone {
            blocks: block([0.0, 0.0, 0.0], [6.0, 0.5, 1.0]),
            zone: Zone::Solid,
        },
    ];
    let mut material = MATERIAL;
    material.young *= force / (unit * unit);
    let mut problem = grid.problem(material, &conditions).unwrap();
    problem.fixed.iter_mut().skip(2).step_by(3).for_each(|z| *z = true);
    problem.body_force = vec![[0.0, -0.4 * force / unit.powi(3), 0.0]];
    let parameters = Parameters {
        volume_fraction: 0.4,
        filter_radius: 0.15 * unit,
        beta_interval: 15,
        beta_max: 16.0,
        max_iterations: 80,
        move_limit: 0.1,
        ..SOLID
    };
    (grid, problem, parameters)
}

#[test]
fn a_bridge_that_carries_itself_beats_one_made_for_a_load() {
    let (grid, problem, parameters) = bridge(4, 1.0, 1.0);
    let start = |problem: &Problem| Optimization::on_grid(&grid, problem.clone(), parameters, None).unwrap();
    let mut job = start(&problem);
    let rows = iterate(&mut job, 80).unwrap();
    let last = rows[79];
    assert!(
        last.volume < 0.4 + 1e-3 && last.compliance < 0.5 * rows[0].compliance,
        "{last:?}"
    );
    // It settles.
    assert!((last.compliance / rows[74].compliance - 1.0).abs() < 0.02);

    let mut pushed = problem.clone();
    pushed.body_force = vec![[0.0; 3]];
    let top = |node: &usize| (node / 49).is_multiple_of(25);
    (0..grid.node_count())
        .filter(top)
        .for_each(|node| pushed.load[3 * node + 1] = -0.01);
    let mut other = start(&pushed);
    iterate(&mut other, 80).unwrap();
    let under_weight = |design: &[f64]| {
        let found = with(4, |cx| {
            start(&problem).evaluate(cx, design.to_vec(), 16.0, Stress::Nothing)
        })
        .unwrap();
        found.compliances[0].0
    };
    let [own, others] = [&job, &other].map(|job| under_weight(&job.state().design));
    assert!(own < 0.95 * others, "{own} {others}");
    assert!(solid(&mut job).is_some());
}

#[test]
fn units_threads_and_a_break_change_nothing() {
    let run = |unit: f64, force: f64, threads: usize, stop: usize| {
        let (grid, problem, mut parameters) = bridge(2, unit, force);
        parameters.max_iterations = 40;
        with(threads, |cx| {
            let mut job = Optimization::on_grid(&grid, problem.clone(), parameters, None).unwrap();
            for _ in 0..stop {
                job.step(cx).unwrap();
            }
            let state = job.state().clone();
            job = Optimization::on_grid(&grid, problem, parameters, Some(state)).unwrap();
            for _ in stop..40 {
                job.step(cx).unwrap();
            }
            (job.state().design.clone(), job.last().unwrap().compliance)
        })
    };
    let (design, compliance) = run(1.0, 1.0, 1, 0);
    assert_eq!((design.clone(), compliance), run(1.0, 1.0, 4, 0));
    for (unit, force, stop) in [(1e-3, 1.0, 0), (1.0, 1e6, 0), (1e3, 1e-4, 0), (1.0, 1.0, 21)] {
        let (other, by) = run(unit, force, 4, stop);
        let off = design
            .iter()
            .zip(&other)
            .fold(0.0, |m: f64, (a, b)| m.max((a - b).abs()));
        assert!(off < 1e-4, "{unit} {force} {stop}: {off}");
        close(by, compliance * force * unit, 1e-4);
    }
}

/// Versions before 1.7.0 saved no derivatives.
#[test]
fn a_run_goes_on_without_the_last_derivatives() {
    let (grid, problem, parameters) = bridge(2, 1.0, 1.0);
    let start = |from| Optimization::on_grid(&grid, problem.clone(), parameters, from);
    let mut job = start(None).unwrap();
    iterate(&mut job, 40).unwrap();
    let with_arrays = |count: usize| {
        let mut state = job.state().clone();
        state.asymptotes.truncate(count * state.design.len());
        state
    };
    let end = |from| iterate(&mut start(Some(from)).unwrap(), 40).unwrap()[39].compliance;
    close(end(with_arrays(4)), end(with_arrays(5)), 0.01);
    assert!(start(Some(with_arrays(3))).is_err());

    // Nor are they used when β increases, in iteration 15: before, it was another problem.
    for (iterations, same) in [(13, false), (14, true)] {
        let mut job = start(None).unwrap();
        iterate(&mut job, iterations).unwrap();
        let [without, with] = [4, 5].map(|count| {
            let mut state = job.state().clone();
            state.asymptotes.truncate(count * state.design.len());
            let mut job = start(Some(state)).unwrap();
            iterate(&mut job, 1).unwrap();
            job.state().design.clone()
        });
        assert_eq!(without == with, same, "{iterations}");
    }
}

/// A run with larger cubes first takes the derivatives along.
#[test]
fn the_last_derivatives_do_not_depend_on_the_mesh() {
    let [coarse, fine] = [2, 4].map(|n| {
        let (grid, problem, parameters) = bridge(n, 1.0, 1.0);
        let mut job = Optimization::on_grid(&grid, problem, parameters, None).unwrap();
        iterate(&mut job, 1).unwrap();
        let State { design, asymptotes, .. } = job.state();
        let last = &asymptotes[4 * design.len()..];
        last.iter().map(|x| x.abs()).sum::<f64>() / design.len() as f64
    });
    close(coarse, fine, 0.1);
}

#[test]
fn finer_cells_give_the_same_bridge() {
    let result = |n: usize| {
        let (grid, problem, parameters) = bridge(n, 1.0, 1.0);
        let mut job = Optimization::on_grid(&grid, problem, parameters, None).unwrap();
        iterate(&mut job, 80).unwrap()[79]
    };
    let [coarse, fine] = [4, 8].map(result);
    close(coarse.compliance, fine.compliance, 0.05);
    close(coarse.volume, fine.volume, 0.02);
}

#[test]
fn nothing_but_weight_is_refused_for_a_design_and_fine_for_an_analysis() {
    let grid = grid([2, 2, 4], [1.0; 3]);
    let start = |problem| Optimization::on_grid(&grid, problem, SOLID, None);
    let mut job = start(column(&grid, 0.3)).unwrap();
    let message = iterate(&mut job, 1).unwrap_err().to_string();
    assert!(message.contains("nothing to carry but its own weight"), "{message}");
    assert!(with(1, |cx| job.evaluate(cx, vec![1.0; 16], 1.0, Stress::Nothing)).is_ok());
    let mut problem = column(&grid, 0.3);
    problem.zones[index(grid.cells, [0, 0, 0])] = Zone::Solid;
    iterate(&mut start(problem).unwrap(), 1).unwrap();

    let refusal = |force: [f64; 3], fixed: [bool; 3]| {
        let mut problem = column(&grid, 0.0);
        problem.body_force = vec![force];
        for node in problem.fixed.as_chunks_mut::<3>().0 {
            (0..3).for_each(|c| node[c] |= fixed[c]);
        }
        start(problem).err().map_or(String::new(), |e| e.to_string())
    };
    assert!(refusal([0.0; 3], [false; 3]).contains("there is no load"));
    assert!(refusal([0.0, f64::NAN, 0.0], [false; 3]).contains("not a number"));
    assert!(refusal([0.0, 1.0, 0.0], [false, true, false]).contains("fixed places"));
    assert_eq!(refusal([0.0, 1.0, 0.0], [true, false, true]), "");
}
