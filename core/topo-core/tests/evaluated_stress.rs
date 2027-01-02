//! The stress of a design from outside, under one or several loads.

#[allow(dead_code)]
mod common;

use common::{MATERIAL, SOLID, unloaded};
use topo_core::discretization::{CellKind, Grid, Mesh, number, place};
use topo_core::job::{CancelWord, Context, Job};
use topo_core::mesh::Folded;
use topo_core::opt::{Evaluation, Optimization, Stress};
use topo_core::pool::NativePool;
use topo_core::problem::{Aim, Contact, FaceSpring, Parameters, Problem, Turning, Zone};
use topo_core::symmetry::{Image, Loads, Symmetry, Turn};

type Vec3 = [f64; 3];

const PARAMETERS: Parameters = Parameters {
    filter_radius: 1.2,
    ..SOLID
};
const DOWN: Vec3 = [0.0, 0.0, -2.0];
const ASIDE: Vec3 = [0.0, 1.0, 0.0];
const ALONG: Vec3 = [1.0, 0.0, 0.0];

fn with<T>(threads: usize, run: impl FnOnce(&Context<'_>) -> T) -> T {
    let (pool, cancel) = (NativePool::new(threads).unwrap(), CancelWord::new());
    run(&Context {
        pool: &pool,
        cancel: &cancel,
        id: 1,
    })
}

fn evaluate(job: &mut Optimization, design: &[f64], beta: f64, stress: Stress) -> Evaluation {
    with(4, |cx| job.evaluate(cx, design.to_vec(), beta, stress)).unwrap()
}

/// With the highest stress of the finished part under each load
fn finished(job: &mut Optimization, design: &[f64], beta: f64) -> (Evaluation, Vec<Option<f64>>) {
    let found = evaluate(job, design, beta, Stress::Mean);
    (found, with(4, |cx| job.finished_stress(cx)).unwrap())
}

fn close(a: f64, b: f64, by: f64) {
    assert!((a - b).abs() <= by * b.abs(), "{a} {b}");
}

/// Differs from cell to cell, between `least` and 1
fn uneven(cells: usize, least: f64) -> Vec<f64> {
    (0..cells)
        .map(|i| least + (1.0 - least) * (i * 7919 % 101) as f64 / 101.0)
        .collect()
}

fn grid(cells: [usize; 3], size: f64) -> Grid {
    Grid {
        cells,
        size: [size; 3],
        origin: [0.0; 3],
    }
}

/// Held at x = 0, with these forces on the other end, each a load of its own. The stress counts less closer than `near` to both ends.
fn beam(grid: &Grid, forces: &[Vec3], near: f64) -> Problem {
    let mut problem = unloaded(grid);
    let count = grid.cells.map(|n| n + 1);
    let along = |node: usize| place(count, node)[0];
    for node in (0..grid.node_count()).filter(|node| along(*node) == 0) {
        problem.fixed[3 * node..3 * node + 3].fill(true);
    }
    // The integral of the shape function of each node over the end, for a force of 1 on all of it
    let spread = |node: usize| {
        let at = place(count, node);
        let half = |d: usize| if at[d] == 0 || at[d] == grid.cells[d] { 0.5 } else { 1.0 };
        let share = half(1) * half(2) / (grid.cells[1] * grid.cells[2]) as f64;
        if at[0] == grid.cells[0] { share } else { 0.0 }
    };
    let on = |force: &Vec3| -> Vec<f64> {
        (0..grid.node_count())
            .flat_map(|n| force.map(|f| f * spread(n)))
            .collect()
    };
    problem.load = forces.iter().flat_map(on).collect();
    let length = grid.cells[0] as f64 * grid.size[0];
    let to_end = |node: usize| along(node) as f64 * grid.size[0];
    problem.spared = (0..grid.node_count())
        .map(|node| to_end(node).min(length - to_end(node)) < near)
        .collect();
    problem
}

fn start(grid: &Grid, problem: Problem, parameters: Parameters) -> Optimization {
    Optimization::on_grid(grid, problem, parameters, None).unwrap()
}

/// The derivative of each mean against differences, through filter and projection, zones left out
fn check_derivative(job: &mut Optimization, beta: f64, by: f64) {
    let cells = job.zones().len();
    let free: Vec<bool> = job.zones().iter().map(|zone| *zone == Zone::Free).collect();
    let design: Vec<f64> = uneven(cells, 0.3).iter().map(|x| 0.9 * x).collect();
    let direction: Vec<f64> = (0..cells)
        .map(|i| f64::from(free[i]) * (i * 31 % 17) as f64 / 17.0)
        .collect();
    // Each evaluation sets the contacts for the next: here they have to stay.
    (0..3).for_each(|_| drop(evaluate(job, &design, beta, Stress::Nothing)));
    let contacts = job.state().contact.clone();
    let at = evaluate(job, &design, beta, Stress::Mean);
    assert_eq!(at.stresses.len(), job.loads());
    let mut moved = |step: f64| {
        let there: Vec<f64> = design.iter().zip(&direction).map(|(x, d)| x + step * d).collect();
        evaluate(job, &there, beta, Stress::Mean).stresses
    };
    let (more, less) = (moved(5e-4), moved(-5e-4));
    assert_eq!(job.state().contact, contacts);
    for (n, (mean, change)) in at.stresses.iter().enumerate() {
        assert!(*mean > 0.0 && free.iter().zip(change).all(|(free, x)| *free || *x == 0.0));
        let slope: f64 = change.iter().zip(&direction).map(|(a, b)| a * b).sum();
        close(slope, (more[n].0 - less[n].0) / 1e-3, by);
    }
}

#[test]
fn the_derivative_holds_with_cut_cells_springs_zones_and_weight() {
    let grid = grid([8, 4, 3], 0.5);
    let mut problem = beam(&grid, &[DOWN, ASIDE], 0.7);
    problem.springs = problem.fixed.iter().map(|f| if *f { 7.0 } else { 0.0 }).collect();
    problem.fixed.fill(false);
    problem.body_force = vec![[0.1, -0.3, 0.2]];
    problem.zones[42..44].fill(Zone::Void);
    problem.zones[50..52].fill(Zone::Solid);
    // A quarter of some cells, and nothing of one, is missing.
    let mut inside = vec![[1.0f32; 8]; 96];
    inside[69] = [0.0; 8];
    for (cell, shares) in inside.iter_mut().enumerate().skip(33).step_by(7) {
        shares[cell % 8] = 0.0;
        shares[(cell + 3) % 8] = 0.6;
    }
    for penalty in [3.0, 2.5] {
        let parameters = Parameters {
            filter_radius: 0.5,
            penalty,
            ..SOLID
        };
        let mut job = Optimization::on_cut_grid(&grid, &inside, problem.clone(), parameters, None).unwrap();
        check_derivative(&mut job, 4.0, 2e-5);
    }
}

/// A square of one cell, along x and y, as the integrals of the products of its shape functions
fn pressed(cell: usize, up: bool, stiffness: Vec3) -> FaceSpring {
    let mut shape = [0.0; 36];
    let pairs = (0..8).flat_map(|a| (a..8).map(move |b| (a, b)));
    for (entry, (a, b)) in shape.iter_mut().zip(pairs) {
        let along = |bit: usize| if (a ^ b) & bit == 0 { 1.0 / 3.0 } else { 1.0 / 6.0 };
        let on = |c: usize| (c >> 2 == 1) == up;
        *entry = if on(a) && on(b) { along(1) * along(2) } else { 0.0 };
    }
    FaceSpring { cell, shape, stiffness }
}

const PLATE: [usize; 3] = [6, 4, 4];

/// A block between two plates that only touch it. Each force is a load of its own.
fn block(forces: &[Vec3]) -> Problem {
    const PIECES: usize = 24;
    let grid = grid(PLATE, 1.0);
    let mut problem = beam(&grid, forces, 1.5);
    problem.fixed.fill(false);
    let rigid = f64::INFINITY;
    problem.face_springs = (0..PIECES).map(|n| pressed(n, false, [rigid, rigid, 0.0])).collect();
    problem.contacts = (0..2 * PIECES)
        .map(|n| {
            let up = n >= PIECES;
            Contact {
                spring: pressed(n % PIECES + if up { 3 * PIECES } else { 0 }, up, [0.0, 0.0, rigid]),
                push: [0.0, 0.0, if up { 1.0 } else { -1.0 }],
            }
        })
        .collect();
    problem
}

#[test]
fn each_load_has_its_own_contacts() {
    let new = |forces: &[Vec3]| start(&grid(PLATE, 1.0), block(forces), PARAMETERS);
    let loads = [[0.0, 0.0, 1.0], [0.3, 0.0, -2.0]];
    let mut both = new(&loads);
    check_derivative(&mut both, 4.0, 2e-5);
    assert_ne!(both.contact(0), both.contact(1));
    let design = uneven(96, 0.4);
    // Once more, as each evaluation sets the contacts for the next.
    let settled = |job: &mut Optimization| {
        evaluate(job, &design, 4.0, Stress::Nothing);
        finished(job, &design, 4.0)
    };
    let (all, all_highest) = settled(&mut new(&loads));
    for (n, load) in loads.iter().enumerate() {
        let (alone, alone_highest) = settled(&mut new(&[*load]));
        close(all.stresses[n].0, alone.stresses[0].0, 1e-6);
        // The finished part is held by what is solid around any load, here the same nodes.
        close(all_highest[n].unwrap(), alone_highest[0].unwrap(), 1e-6);
    }
}

/// A block of skewed hexahedra, numbered as the grid
fn skewed(grid: &Grid) -> Mesh {
    let count = grid.cells.map(|n| n + 1);
    let point = |node| {
        let [x, y, z] = place(count, node).map(|i| i as f64 * grid.size[0]);
        [x + 0.2 * z, y + 0.05 * x, z]
    };
    let corners = |cell| {
        let [i, j, k] = place(grid.cells, cell);
        let base = [[0, 0], [1, 0], [1, 1], [0, 1]];
        [0, 1].map(|up| base.map(|[x, y]| number(count, [i + x, j + y, k + up]) as u32))
    };
    Mesh {
        points: (0..grid.node_count()).map(point).collect(),
        kinds: vec![CellKind::Hexahedron; grid.cell_count()],
        nodes: (0..grid.cell_count()).flat_map(corners).flatten().collect(),
    }
}

#[test]
fn the_derivative_holds_on_a_free_mesh_and_in_a_single_layer() {
    let block = grid([8, 4, 3], 1.0);
    for bending_modes in [false, true] {
        let mut problem = beam(&block, &[DOWN, ASIDE], 1.5);
        problem.body_force = vec![[0.0, -0.05, 0.02]];
        problem.zones[40..44].fill(Zone::Void);
        let parameters = Parameters {
            bending_modes,
            ..PARAMETERS
        };
        let mut job = Optimization::on_mesh(&skewed(&block), problem, parameters, None).unwrap();
        check_derivative(&mut job, 4.0, 2e-5);
    }
    let layer = grid([16, 8, 1], 1.0);
    let mut problem = beam(&layer, &[ASIDE, ALONG], 1.5);
    problem
        .fixed
        .iter_mut()
        .skip(2)
        .step_by(3)
        .for_each(|held| *held = true);
    let on_mesh = Optimization::on_mesh(&skewed(&layer), problem.clone(), PARAMETERS, None).unwrap();
    for mut job in [start(&layer, problem, PARAMETERS), on_mesh] {
        check_derivative(&mut job, 4.0, 2e-5);
    }
}

#[test]
fn threads_do_not_matter_and_the_stress_changes_nothing_else() {
    let grid = grid([10, 4, 4], 1.0);
    let problem = beam(&grid, &[DOWN, ASIDE], 1.5);
    let designs: Vec<Vec<f64>> = [0.5, 0.52, 0.54].map(|least| uneven(160, least)).to_vec();
    // The stress, and that of the finished part
    let series = |threads: usize, on_mesh: bool, wanted: [(Stress, bool); 3]| {
        let mut job = if on_mesh {
            Optimization::on_mesh(&skewed(&grid), problem.clone(), PARAMETERS, None).unwrap()
        } else {
            start(&grid, problem.clone(), PARAMETERS)
        };
        with(threads, |cx| {
            let found = designs.iter().zip(wanted).map(|(x, (stress, finished))| {
                let found = job.evaluate(cx, x.clone(), 4.0, stress).unwrap();
                (found, finished.then(|| job.finished_stress(cx).unwrap()))
            });
            found.collect::<Vec<_>>()
        })
    };
    let (nothing, mean, all) = ((Stress::Nothing, false), (Stress::Mean, false), (Stress::Mean, true));
    for on_mesh in [false, true] {
        let one = series(1, on_mesh, [all; 3]);
        for ((one, highest), (four, same)) in one.iter().zip(&series(4, on_mesh, [all; 3])) {
            assert_eq!((&one.stresses, highest), (&four.stresses, same));
        }
        for wanted in [[nothing; 3], [mean, all, nothing]] {
            for ((with, _), (without, _)) in one.iter().zip(series(3, on_mesh, wanted)) {
                assert_eq!(with.compliances, without.compliances);
                assert_eq!(
                    (with.volume, &with.volume_change),
                    (without.volume, &without.volume_change)
                );
            }
        }
    }
}

#[test]
fn half_of_a_part_has_the_stress_of_the_whole() {
    let grid = grid([10, 4, 6], 1.0);
    let mirror = Turn::mirror(1);
    let values = uneven(120, 0.3);
    let on = |[i, j, k]: [usize; 3]| i + 10 * (j.min(3 - j) + 2 * k);
    let all: Vec<f64> = (0..240).map(|cell| values[on(place(grid.cells, cell))]).collect();
    for (forces, loads) in [(vec![DOWN, ALONG], Loads::Kept), (vec![ASIDE], Loads::Reversed)] {
        let problem = beam(&grid, &forces, 1.5);
        assert_eq!(mirror.loads(&grid, &problem), Some(loads));
        let reversed = [false, loads == Loads::Reversed, false];
        let symmetry = Symmetry::new(&[mirror], [false, true, false]).with_reversed(vec![reversed]);
        let half = Optimization::on_symmetric_grid(&grid, None, problem.clone(), &symmetry, PARAMETERS, None);
        let of = |job: &mut Optimization, design: &[f64]| finished(job, design, 4.0);
        let whole = of(&mut start(&grid, problem, PARAMETERS), &all);
        let half = of(&mut half.unwrap(), &values);
        compare(&whole, &half, 120, |cell| on(place(grid.cells, cell)));
    }
}

/// `own` names the computed cell for each cell of the whole.
fn compare(
    (whole, highest): &(Evaluation, Vec<Option<f64>>),
    (part, part_highest): &(Evaluation, Vec<Option<f64>>),
    computed: usize,
    own: impl Fn(usize) -> usize,
) {
    assert_eq!(whole.stresses.len(), part.stresses.len());
    for ((a, whole), (b, part)) in whole.stresses.iter().zip(&part.stresses) {
        close(*b, *a, 1e-6);
        // A cell of the part stands for all of its images.
        let mut sums = vec![0.0; computed];
        whole.iter().enumerate().for_each(|(cell, x)| sums[own(cell)] += x);
        let largest = sums.iter().fold(0.0, |most: f64, x| most.max(x.abs()));
        assert!(sums.iter().zip(part).all(|(a, b)| (a - b).abs() < 1e-5 * largest));
    }
    for (a, b) in highest.iter().zip(part_highest) {
        close(b.unwrap(), a.unwrap(), 1e-6);
    }
}

#[test]
fn half_of_a_mesh_has_the_stress_of_the_whole() {
    let grid = grid([10, 4, 4], 1.0);
    let count = [11, 5, 5];
    let mut mesh = skewed(&grid);
    for (node, point) in mesh.points.iter_mut().enumerate() {
        let [x, y, z] = place(count, node).map(|i| i as f64);
        // Wider in the middle
        *point = [x, (y - 2.0) * (1.0 + 0.03 * x * (10.0 - x) / 10.0), z + 0.02 * x];
    }
    let problem = beam(&grid, &[DOWN, ALONG], 1.5);
    let mirror = Image {
        turn: Turn::mirror(1),
        loads: Some(Loads::Kept),
    };
    let folded = with(1, |cx| Folded::new(&mesh, &[mirror], cx)).unwrap();
    assert_eq!(folded.copies(), 2);
    let values = uneven(80, 0.3);
    let all: Vec<f64> = (0..160).map(|cell| values[folded.computed_cell(cell).0]).collect();
    let whole = Optimization::on_mesh(&mesh, problem.clone(), PARAMETERS, None);
    let whole = finished(&mut whole.unwrap(), &all, 4.0);
    let half = Optimization::on_folded_mesh(&mesh, &folded, problem, PARAMETERS, None);
    let half = finished(&mut half.unwrap(), &values, 4.0);
    compare(&whole, &half, 80, |cell| folded.computed_cell(cell).0);
}

#[test]
fn units_only_scale_the_stress() {
    let of = |unit: f64, force: f64, young: f64| {
        let grid = grid([10, 4, 4], unit);
        let forces = [DOWN, ASIDE].map(|f| f.map(|f| force * f));
        let mut problem = beam(&grid, &forces, 1.5 * unit);
        problem.material.young = young * MATERIAL.young;
        let parameters = Parameters {
            filter_radius: 1.2 * unit,
            ..SOLID
        };
        let mut job = start(&grid, problem, parameters);
        finished(&mut job, &uneven(160, 0.5), 4.0)
    };
    let (one, one_highest) = of(1.0, 1.0, 1.0);
    for (unit, force, young) in [
        (1e-3, 1.0, 1.0),
        (1.0, 1e-6, 1.0),
        (1.0, 1e6, 1.0),
        (1.0, 1.0, 1e-6),
        (1e3, 1e6, 1e6),
    ] {
        let (scaled, highest) = of(unit, force, young);
        let stress = force / (unit * unit);
        for n in 0..2 {
            let ((a, one_change), (b, change)) = (&one.stresses[n], &scaled.stresses[n]);
            close(*b, stress * a, 1e-7);
            let largest = one_change.iter().fold(0.0, |most: f64, x| most.max(x.abs()));
            let off = |(x, y): (&f64, &f64)| (x - y / stress).abs();
            assert!(one_change.iter().zip(change).map(off).all(|off| off < 1e-5 * largest));
            close(highest[n].unwrap(), stress * one_highest[n].unwrap(), 1e-7);
        }
    }
}

/// A full beam, which bends: the exact stress at the nodes in between falls by z, so mean and highest have a limit.
#[test]
fn smaller_cells_change_little() {
    let of = |n: usize| {
        let grid = grid([12 * n, 4 * n, 4 * n], 1.0 / n as f64);
        let mut job = start(&grid, beam(&grid, &[DOWN], 2.1), PARAMETERS);
        let (found, highest) = finished(&mut job, &vec![1.0; 192 * n * n * n], 1.0);
        [found.stresses[0].0, highest[0].unwrap()]
    };
    let [coarse, fine, finest] = [1, 2, 4].map(of);
    for i in 0..2 {
        close(fine[i], finest[i], [0.06, 0.08][i]);
        assert!((fine[i] - finest[i]).abs() < 0.6 * (coarse[i] - finest[i]).abs());
    }
    // Bending moment 2 · 10 at the first place that counts, over a section modulus of 4³ / 6
    close(finest[1], 2.0 * (12.0 - 2.1) / (64.0 / 6.0), 0.08);
}

/// A run with a limit of the stress measures it by the same code, on its own way through `step`.
#[test]
fn the_finished_stress_is_that_of_a_run_with_a_limit() {
    let (bar, plate) = (grid([12, 4, 4], 1.0), grid(PLATE, 1.0));
    let full = |grid: &Grid| vec![[1.0f32; 8]; grid.cell_count()];
    // Of the upper layer only a sliver lies in the part: the stress at its upper nodes does not count either.
    let mut slivers = full(&bar);
    slivers[144..].fill([0.2, 0.2, 0.2, 0.2, 0.0, 0.0, 0.0, 0.0]);
    for (grid, inside, problem, most) in [
        (bar, full(&bar), beam(&bar, &[DOWN], 1.5), 4.0),
        (bar, slivers, beam(&bar, &[DOWN], 1.5), 4.0),
        (plate, full(&plate), block(&[[0.3, 0.0, -2.0]]), 0.5),
    ] {
        let limited = Parameters {
            max_stress: Some(most),
            move_limit: 0.1,
            beta_max: 16.0,
            max_iterations: 30,
            ..PARAMETERS
        };
        let cut = |problem, parameters| Optimization::on_cut_grid(&grid, &inside, problem, parameters, None).unwrap();
        let mut run = cut(problem.clone(), limited);
        let mut outside = cut(problem, PARAMETERS);
        // It starts from the full part.
        evaluate(&mut outside, &vec![1.0; grid.cell_count()], 1.0, Stress::Nothing);
        let mut compared = 0;
        while compared < 5 {
            let design = run.state().design.clone();
            let before = run.state().iterations;
            with(4, |cx| run.step(cx)).unwrap();
            let Some(iteration) = run.last().filter(|i| i.number > before) else {
                continue;
            };
            let (found, highest) = finished(&mut outside, &design, iteration.beta);
            assert_eq!(found.compliances[0].0, iteration.compliance);
            assert_eq!(outside.state().contact, run.state().contact);
            // The others only estimate it.
            if iteration.beta >= 8.0 && iteration.number.is_multiple_of(3) {
                assert_eq!(highest[0], iteration.stress);
                compared += 1;
            }
        }
    }
}

#[test]
fn a_part_that_falls_apart_has_no_highest_stress() {
    let grid = grid([12, 4, 4], 1.0);
    let mut job = start(&grid, beam(&grid, &[DOWN], 1.5), PARAMETERS);
    let gap: Vec<f64> = (0..192)
        .map(|cell| if (4..8).contains(&(cell % 12)) { 0.0 } else { 1.0 })
        .collect();
    let (apart, highest) = finished(&mut job, &gap, 16.0);
    assert!(highest[0].is_none() && apart.stresses[0].0 > 0.0);
    assert!(finished(&mut job, &[1.0; 192], 16.0).1[0].unwrap() > 0.0);
}

/// Solid is then only what every load has to act on.
#[test]
fn a_part_that_is_not_there_has_no_highest_stress() {
    let grid = grid([12, 4, 4], 1.0);
    let heavy = Problem {
        body_force: vec![[0.0, 0.0, -1.0]],
        ..beam(&grid, &[[0.0; 3]], 1.5)
    };
    for problem in [beam(&grid, &[DOWN, ALONG], 1.5), heavy] {
        for on_mesh in [false, true] {
            let mut job = if on_mesh {
                Optimization::on_mesh(&skewed(&grid), problem.clone(), PARAMETERS, None).unwrap()
            } else {
                start(&grid, problem.clone(), PARAMETERS)
            };
            for beta in [1.0, 64.0] {
                let highest = finished(&mut job, &[0.0; 192], beta).1;
                assert!(highest.iter().all(Option::is_none), "{on_mesh} {beta} {highest:?}");
                let highest = finished(&mut job, &[1.0; 192], beta).1;
                assert!(highest.iter().all(|stress| stress.unwrap() > 0.0));
            }
        }
    }
}

/// Springs hold both ends. At x = 0 a solid zone stands beside them, at the other end nothing. A third load on the whole upper side makes
/// that solid, which joins the two.
#[test]
fn a_load_that_springs_alone_hold_is_not_carried_by_the_part() {
    for (unit, n, joined) in [
        (1.0, 1, false),
        (1e-3, 1, false),
        (1.0, 2, false),
        (1.0, 1, true),
        (1.0, 2, true),
    ] {
        let grid = grid([12 * n, 4 * n, 4 * n], unit / n as f64);
        let loads = if joined { 3 } else { 2 };
        let mut problem = beam(&grid, &vec![DOWN; loads], 2.1 * unit);
        problem.fixed.fill(false);
        let count = grid.cells.map(|n| n + 1);
        let size = 3 * grid.node_count();
        problem.springs = vec![0.0; size];
        problem.load[size..].fill(0.0);
        for node in 0..grid.node_count() {
            let [x, _, z] = place(count, node);
            if x == 0 || x == grid.cells[0] {
                problem.springs[3 * node..][..3].fill(10.0 * unit / (n * n) as f64);
            }
            if x == 0 {
                problem.load[size + 3 * node + 2] = -1.0;
            }
            if joined && z == grid.cells[2] {
                problem.load[2 * size + 3 * node + 2] = -1.0;
            }
        }
        for (cell, zone) in problem.zones.iter_mut().enumerate() {
            *zone = if place(grid.cells, cell)[0] < 2 * n {
                Zone::Solid
            } else {
                Zone::Free
            };
        }
        let parameters = Parameters {
            filter_radius: 0.3 * unit,
            ..SOLID
        };
        let mut job = start(&grid, problem, parameters);
        let highest = finished(&mut job, &vec![0.0; grid.cell_count()], 64.0).1;
        // The zone carries its load, with its own stress where it does not count.
        assert!(
            highest[0].is_none() && highest[1].is_some(),
            "{unit} {n} {joined} {highest:?}"
        );
        if !joined {
            assert_eq!(highest[1], Some(0.0));
        }
    }
}

#[test]
fn what_has_no_stress_to_evaluate_is_refused() {
    let grid = grid([6, 2, 2], 1.0);
    let refusal = |problem: Problem, parameters: Parameters, stress: Stress| {
        let mut job = start(&grid, problem, parameters);
        with(1, |cx| job.evaluate(cx, vec![1.0; 24], 1.0, stress))
            .err()
            .map_or(String::new(), |e| e.to_string())
    };
    let mut turning = beam(&grid, &[DOWN], 1.5);
    turning.turning = vec![Turning {
        spread: (0..grid.node_count()).map(|n| f64::from(n % 7 == 6)).collect(),
        force: DOWN,
        aim: Aim::Any,
    }];
    let uncertain = Parameters {
        conservatism: Some(0.0),
        ..PARAMETERS
    };
    assert_eq!(refusal(turning.clone(), uncertain, Stress::Nothing), "");
    assert!(refusal(turning, uncertain, Stress::Mean).contains("uncertain direction"));
    let all_near = beam(&grid, &[DOWN], 4.0);
    assert_eq!(refusal(all_near.clone(), PARAMETERS, Stress::Nothing), "");
    assert!(refusal(all_near, PARAMETERS, Stress::Mean).contains("no place is left"));
    let mut job = start(&grid, beam(&grid, &[DOWN], 1.5), PARAMETERS);
    evaluate(&mut job, &[1.0; 24], 1.0, Stress::Nothing);
    let refused = with(1, |cx| job.finished_stress(cx)).unwrap_err().to_string();
    assert!(refused.contains("no design was evaluated"));
}

/// All of them on the same design: each load is solved with its own weight, as if it were alone.
#[test]
fn each_load_has_a_body_force_of_its_own() {
    let forces = [DOWN, ASIDE, [0.0; 3]];
    let weights = [[0.0, 0.0, -0.03], [0.0; 3], [0.1, 0.02, 0.0]];
    let grid = grid([10, 4, 4], 1.0);
    let mesh = skewed(&grid);
    let on_grid = |problem| start(&grid, problem, PARAMETERS);
    let on_mesh = |problem| Optimization::on_mesh(&mesh, problem, PARAMETERS, None).unwrap();
    for new in [&on_grid as &dyn Fn(Problem) -> Optimization, &on_mesh] {
        let job = |forces: &[Vec3], weights: &[Vec3]| {
            let mut problem = beam(&grid, forces, 1.5);
            problem.body_force = weights.to_vec();
            new(problem)
        };
        let design = uneven(160, 0.3);
        let mut all = job(&forces, &weights);
        let (found, highest) = finished(&mut all, &design, 2.0);
        let solid = |job: &mut Optimization, load| with(4, |cx| job.solid(cx, 0.2, load)).unwrap().unwrap();
        for n in 0..3 {
            let mut alone = job(&forces[n..=n], &weights[n..=n]);
            let (own, own_highest) = finished(&mut alone, &design, 2.0);
            assert_eq!(found.compliances[n], own.compliances[0]);
            assert_eq!(found.stresses[n], own.stresses[0]);
            close(highest[n].unwrap(), own_highest[0].unwrap(), 1e-6);
            let (one, other) = (solid(&mut all, n), solid(&mut alone, 0));
            for (one, other) in [(one.displacement, other.displacement), (one.answer, other.answer)] {
                assert_eq!(one.len(), other.len());
                let largest = other.iter().fold(0.0, |most: f64, x| most.max(x.abs()));
                assert!(one.iter().zip(&other).all(|(a, b)| (a - b).abs() <= 1e-5 * largest));
            }
        }
    }
}

#[test]
fn a_finished_part_has_the_body_force_of_each_load() {
    let forces = [DOWN, ASIDE, [0.0; 3]];
    let weights = [[0.0, 0.0, -0.03], [0.0; 3], [0.1, 0.02, 0.0]];
    let grid = grid([10, 4, 4], 1.0);
    let mut problem = beam(&grid, &forces, 1.5);
    let bare = problem.load.clone();
    problem.body_force = weights.to_vec();
    let mut job = start(&grid, problem, PARAMETERS);
    let size = 3 * grid.node_count();
    with(4, |cx| job.place_density(cx, vec![1.0; grid.node_count()], 0.5)).unwrap();
    for (n, weight) in weights.iter().enumerate() {
        let load = job.load(n).unwrap().unwrap();
        for c in 0..3 {
            let more = |i: usize| load[i] - bare[size * n + i];
            let more: f64 = (c..size).step_by(3).map(more).sum();
            assert!((more - 160.0 * weight[c]).abs() < 1e-9, "{more} {weight:?}");
        }
    }
}

/// Which contacts hold depends on the weight that acts with each load.
#[test]
fn each_load_finds_its_contacts_with_its_own_body_force() {
    let new = |forces: &[Vec3], weights: &[Vec3]| {
        let mut problem = block(forces);
        problem.body_force = weights.to_vec();
        start(&grid(PLATE, 1.0), problem, PARAMETERS)
    };
    let side = [0.3, 0.0, 0.0];
    let weights = [[0.0, 0.0, 0.1], [0.0, 0.0, -0.1]];
    let design = uneven(96, 0.4);
    let mut both = new(&[side; 2], &weights);
    let found = evaluate(&mut both, &design, 4.0, Stress::Nothing);
    assert_ne!(both.contact(0), both.contact(1));
    for (n, weight) in weights.iter().enumerate() {
        let mut alone = new(&[side], &[*weight]);
        let own = evaluate(&mut alone, &design, 4.0, Stress::Nothing);
        assert_eq!(both.contact(n), alone.contact(0));
        close(found.compliances[n].0, own.compliances[0].0, 1e-9);
    }
}

#[test]
fn body_forces_that_cannot_be_meant_are_refused() {
    let grid = grid([10, 4, 4], 1.0);
    let refusal = |weights: &[Vec3]| {
        let mut problem = beam(&grid, &[DOWN, ASIDE, [0.0; 3]], 1.5);
        problem.body_force = weights.to_vec();
        let started = Optimization::on_grid(&grid, problem, PARAMETERS, None);
        started.err().map_or(String::new(), |e| e.to_string())
    };
    let none = [0.0; 3];
    assert_eq!(refusal(&[DOWN]), "");
    assert_eq!(refusal(&[none, none, DOWN]), "");
    assert!(refusal(&[DOWN, none, none]).contains("load 3: there is no load"));
    assert!(refusal(&[DOWN, DOWN]).contains("one for each load"));
}

/// An even design below the density from which a solid one counts as there: the loaded nodes, which are always solid, must not hide the rest.
#[test]
fn a_thin_even_design_has_stress() {
    let grid = grid([8, 4, 3], 0.5);
    let mut job = start(&grid, beam(&grid, &[DOWN, ASIDE], 0.7), PARAMETERS);
    let full = finished(&mut job, &[1.0; 96], 1.0).1;
    let even = finished(&mut job, &[0.3; 96], 1.0).1;
    for (full, even) in full.iter().zip(&even) {
        close(even.unwrap(), full.unwrap(), 1e-6);
    }
}
