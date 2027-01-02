//! Densities of an optimizer outside, under one or several loads.

mod common;

use common::{SOLID, corners, iterate, points, unloaded};
use topo_core::discretization::{Grid, Volumes};
use topo_core::job::{CancelWord, Context, Job};
use topo_core::opt::{Evaluation, Iteration, Optimization, Stress};
use topo_core::pool::NativePool;
use topo_core::problem::{Aim, Contact, FaceSpring, Parameters, Problem, Turning, Zone};
use topo_core::symmetry::{Loads, Symmetry, Turn};

type Vec3 = [f64; 3];

const PARAMETERS: Parameters = Parameters {
    volume_fraction: 0.4,
    filter_radius: 1.2,
    move_limit: 0.05,
    beta_max: 8.0,
    max_iterations: 18,
    ..SOLID
};

fn grid(cells: [usize; 3], size: f64) -> Grid {
    Grid {
        cells,
        size: [size; 3],
        origin: [0.0; 3],
    }
}

fn with<T>(threads: usize, run: impl FnOnce(&Context<'_>) -> T) -> T {
    let (pool, cancel) = (NativePool::new(threads).unwrap(), CancelWord::new());
    run(&Context {
        pool: &pool,
        cancel: &cancel,
        id: 1,
    })
}

/// The densities and β that an optimization had in each iteration, with the compliances it reached
fn run(job: &mut Optimization, iterations: usize) -> Vec<(Vec<f64>, Iteration)> {
    let mut rows = vec![];
    while rows.len() < iterations {
        let design = job.state().design.clone();
        // With contacts the first steps have no iteration.
        while job.state().iterations == rows.len() {
            with(4, |cx| job.step(cx)).unwrap();
        }
        rows.push((design, job.last().unwrap()));
    }
    rows
}

fn evaluate(job: &mut Optimization, design: &[f64], beta: f64) -> Evaluation {
    with(4, |cx| job.evaluate(cx, design.to_vec(), beta, Stress::Nothing)).unwrap()
}

/// Differs from cell to cell, between `least` and 1
fn uneven(cells: usize, least: f64) -> Vec<f64> {
    (0..cells)
        .map(|i| least + (1.0 - least) * (i * 7919 % 101) as f64 / 101.0)
        .collect()
}

/// What a force of 1 puts on each node of the end with the largest x, above `from` along z.
fn end(grid: &Grid, from: f64) -> Vec<f64> {
    let mut spread = vec![0.0; grid.node_count()];
    let [nx, _, nz] = grid.cells;
    let layers = (0..nz).filter(|k| *k as f64 >= from * nz as f64).count();
    points(grid, [1, 2, 2], |at, _, _, weights| {
        if at[0] == nx - 1 && at[2] >= nz - layers {
            let mut on_end = weights;
            (0..8).for_each(|c| on_end[c] = if c & 1 == 1 { 2.0 * weights[c] } else { 0.0 });
            for (node, weight) in corners(grid, at).into_iter().zip(on_end) {
                spread[node] += weight / (4 * layers * grid.cells[1]) as f64;
            }
        }
    });
    let all: f64 = spread.iter().sum();
    assert!((all - 1.0).abs() < 1e-12);
    spread
}

fn loads(spread: &[f64], force: Vec3) -> Vec<f64> {
    spread.iter().flat_map(|s| force.map(|f| f * s)).collect()
}

/// Held at x = 0, with these forces on the other end, each a load of its own
fn beam(grid: &Grid, forces: &[Vec3]) -> Problem {
    let mut problem = unloaded(grid);
    for node in (0..grid.node_count()).step_by(grid.cells[0] + 1) {
        problem.fixed[3 * node..3 * node + 3].fill(true);
    }
    let spread = end(grid, 0.0);
    problem.load = forces.iter().flat_map(|force| loads(&spread, *force)).collect();
    problem
}

fn start(grid: &Grid, problem: Problem, parameters: Parameters) -> Optimization {
    Optimization::on_grid(grid, problem, parameters, None).unwrap()
}

fn close(a: f64, b: f64, by: f64) {
    assert!((a - b).abs() <= by * b.abs(), "{a} {b}");
}

fn farthest(a: &[f64], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b).fold(0.0, |most: f64, (a, b)| most.max((a - b).abs()))
}

const DOWN: Vec3 = [0.0, 0.0, -2.0];
const ASIDE: Vec3 = [0.0, 1.0, 0.0];

/// An optimization goes through the same analysis, so each of its iterations can be repeated from outside.
#[test]
fn the_iterations_of_an_optimization_are_found_again() {
    let grid = grid([10, 4, 4], 1.0);
    let new = || start(&grid, beam(&grid, &[DOWN]), PARAMETERS);
    let (mut job, mut outside) = (new(), new());
    for (design, iteration) in run(&mut job, 18) {
        let found = evaluate(&mut outside, &design, iteration.beta);
        assert_eq!(found.compliances[0].0, iteration.compliance);
        assert_eq!(found.volume, iteration.volume);
    }
    assert_eq!(outside.physical(), job.physical());
}

#[test]
fn each_load_is_solved_as_if_it_were_alone_and_threads_do_not_matter() {
    let grid = grid([10, 4, 4], 1.0);
    let design = uneven(160, 0.1);
    let of = |forces: &[Vec3]| evaluate(&mut start(&grid, beam(&grid, forces), PARAMETERS), &design, 2.0);
    let both = of(&[DOWN, ASIDE]);
    for ((compliance, change), force) in both.compliances.iter().zip([DOWN, ASIDE]) {
        let alone = of(&[force]);
        close(*compliance, alone.compliances[0].0, 1e-9);
        let largest = change.iter().fold(0.0, |most: f64, x| most.max(x.abs()));
        assert!(largest > 0.0 && farthest(change, &alone.compliances[0].1) < 1e-6 * largest);
        assert_eq!((both.volume, &both.volume_change), (alone.volume, &alone.volume_change));
    }
    let mut job = start(&grid, beam(&grid, &[DOWN, ASIDE]), PARAMETERS);
    let single = with(1, |cx| job.evaluate(cx, design.clone(), 2.0, Stress::Nothing)).unwrap();
    assert_eq!(single.compliances, both.compliances);
    assert_eq!(single.volume_change, both.volume_change);
}

/// The mean compliance over all directions of a force is that over the three axes. The first comes from
/// `opt/directions.rs`, which agrees with the Python version.
#[test]
fn three_axes_are_the_mean_of_all_directions() {
    let grid = grid([12, 6, 6], 1.0);
    let axes = [[3.0, 0.0, 0.0], [0.0, 3.0, 0.0], [0.0, 0.0, 3.0]];
    let mut turning = beam(&grid, &[[0.0; 3]]);
    turning.turning = vec![Turning {
        spread: end(&grid, 0.0),
        force: axes[2],
        aim: Aim::Any,
    }];
    let parameters = Parameters {
        conservatism: Some(0.0),
        ..PARAMETERS
    };
    let design = uneven(432, 0.1);
    let any = evaluate(&mut start(&grid, turning, parameters), &design, 2.0);
    let axes = evaluate(&mut start(&grid, beam(&grid, &axes), PARAMETERS), &design, 2.0).compliances;
    let (compliance, change) = &any.compliances[0];
    close(*compliance, axes.iter().map(|(c, _)| c / 3.0).sum(), 1e-7);
    let mean = |cell: usize| axes.iter().map(|(_, change)| change[cell] / 3.0).sum();
    let changes: Vec<f64> = (0..432).map(mean).collect();
    assert!(farthest(change, &changes) < 1e-5 * compliance);
}

#[test]
fn derivatives_are_differences_also_on_half_of_the_grid() {
    let grid = grid([8, 4, 6], 1.0);
    let mut problem = beam(&grid, &[DOWN, [1.0, 0.0, 0.0]]);
    problem.zones[..16].fill(Zone::Solid);
    problem.zones[150..154].fill(Zone::Void);
    problem.zones[158..162].fill(Zone::Void);
    let mirror = Turn::mirror(1);
    assert_eq!(mirror.loads(&grid, &problem), Some(Loads::Kept));
    let symmetry = Symmetry::new(&[mirror], [false, true, false]);
    let half = Optimization::on_symmetric_grid(&grid, None, problem.clone(), &symmetry, PARAMETERS, None).unwrap();
    for mut job in [start(&grid, problem, PARAMETERS), half] {
        let cells = job.zones().len();
        let design: Vec<f64> = uneven(cells, 0.2).iter().map(|x| 0.9 * x).collect();
        let at = evaluate(&mut job, &design, 2.0);
        // Densities under a zone do not count.
        let free = |cell: usize| job.zones()[cell] == Zone::Free;
        let direction: Vec<f64> = (0..cells)
            .map(|i| f64::from(free(i)) * (i * 31 % 17) as f64 / 17.0)
            .collect();
        let slope = |change: &[f64]| change.iter().zip(&direction).map(|(a, b)| a * b).sum::<f64>();
        assert!((0..cells).all(|i| free(i) || at.compliances[0].1[i] == 0.0 && at.volume_change[i] == 0.0));
        let mut moved = |step: f64| {
            let there: Vec<f64> = design.iter().zip(&direction).map(|(x, d)| x + step * d).collect();
            evaluate(&mut job, &there, 2.0)
        };
        let (more, less) = (moved(1e-4), moved(-1e-4));
        for (n, (_, change)) in at.compliances.iter().enumerate() {
            let difference = more.compliances[n].0 - less.compliances[n].0;
            close(slope(change), difference / 2e-4, 1e-5);
        }
        close(slope(&at.volume_change), (more.volume - less.volume) / 2e-4, 1e-5);
    }
}

#[test]
fn half_of_the_grid_gives_the_same_where_every_load_allows_it() {
    let grid = grid([10, 4, 6], 1.0);
    let mirror = Turn::mirror(1);
    let problem = beam(&grid, &[DOWN, [1.0, 0.0, 0.0]]);
    let symmetry = Symmetry::new(&[mirror], [false, true, false]);
    let mut whole = start(&grid, problem.clone(), PARAMETERS);
    let mut half = Optimization::on_symmetric_grid(&grid, None, problem, &symmetry, PARAMETERS, None).unwrap();
    let of_cell = |cell: usize| [cell % 10, cell / 10 % 4, cell / 40];
    let values = uneven(120, 0.1);
    let on = |[i, j, k]: [usize; 3]| values[i + 10 * (j.min(3 - j) + 2 * k)];
    let all: Vec<f64> = (0..240).map(|cell| on(of_cell(cell))).collect();
    let kept: Vec<f64> = (0..half.zones().len())
        .map(|cell| on([cell % 10, cell / 10 % 2, cell / 20]))
        .collect();
    let (one, other) = (evaluate(&mut whole, &all, 2.0), evaluate(&mut half, &kept, 2.0));
    close(one.volume, other.volume, 1e-12);
    for ((a, _), (b, _)) in one.compliances.iter().zip(&other.compliances) {
        close(*a, *b, 1e-6);
    }
    // One is kept and one reversed: what the plane holds would differ.
    assert_eq!(mirror.loads(&grid, &beam(&grid, &[DOWN, ASIDE])), None);
    assert_eq!(
        mirror.loads(&grid, &beam(&grid, &[ASIDE, ASIDE])),
        Some(Loads::Reversed)
    );
}

#[test]
fn units_only_scale_the_compliance() {
    let of = |unit: f64, force: f64| {
        let grid = grid([10, 4, 4], unit);
        let parameters = Parameters {
            filter_radius: 1.2 * unit,
            ..PARAMETERS
        };
        let forces = [DOWN, ASIDE].map(|f| f.map(|f| force * f));
        evaluate(
            &mut start(&grid, beam(&grid, &forces), parameters),
            &uneven(160, 0.1),
            2.0,
        )
    };
    let (one, scaled) = (of(1.0, 1.0), of(1e-3, 1e3));
    close(one.volume, scaled.volume, 1e-12);
    for ((a, one), (b, scaled)) in one.compliances.iter().zip(&scaled.compliances) {
        // Force² / (stiffness · length)
        close(*b, 1e9 * a, 1e-8);
        let largest = one.iter().fold(0.0, |most: f64, x| most.max(x.abs()));
        let back: Vec<f64> = scaled.iter().map(|x| 1e-9 * x).collect();
        assert!(farthest(one, &back) < 1e-6 * largest);
    }
}

/// The same thing on cells half and a third as large
#[test]
fn smaller_cells_change_little() {
    let of = |n: usize| {
        let grid = grid([8 * n, 4 * n, 4 * n], 1.0 / n as f64);
        let mut job = start(&grid, beam(&grid, &[DOWN, ASIDE]), PARAMETERS);
        let all = evaluate(&mut job, &vec![1.0; 128 * n * n * n], 1.0);
        [0, 1].map(|load| all.compliances[load].0)
    };
    let [coarse, fine, finest] = [1, 2, 3].map(of);
    for load in 0..2 {
        close(fine[load], finest[load], 0.03);
        assert!((coarse[load] - finest[load]).abs() > (fine[load] - finest[load]).abs());
    }
}

#[test]
fn the_solid_part_moves_with_each_load() {
    let grid = grid([10, 4, 4], 1.0);
    let mut job = start(&grid, beam(&grid, &[DOWN, ASIDE]), PARAMETERS);
    evaluate(&mut job, &uneven(160, 0.6), 1.0);
    let spread = end(&grid, 0.0);
    let mut moved = |load: usize| -> Vec3 {
        let solid = with(4, |cx| job.solid(cx, 0.3, load)).unwrap().unwrap();
        let u = solid.displacement.as_chunks::<3>().0;
        std::array::from_fn(|c| spread.iter().zip(u).map(|(s, u)| s * u[c]).sum())
    };
    let (down, aside) = (moved(0), moved(1));
    assert!(down[2] < 0.0 && down[1].abs() < 0.1 * down[2].abs());
    assert!(aside[1] > 0.0 && aside[2].abs() < 0.1 * aside[1]);
}

const PIECES: usize = 24;

/// A block between two plates that only touch it: pushed up it leaves the lower one, pushed down the upper one.
fn between_plates(forces: &[f64]) -> Optimization {
    let grid = grid([6, 4, 4], 1.0);
    let side = |cell: usize, up: bool, stiffness: Vec3| {
        let mut shape = [0.0; 36];
        let pairs = (0..8).flat_map(|a| (a..8).map(move |b| (a, b)));
        for (entry, (a, b)) in shape.iter_mut().zip(pairs) {
            let along = |bit: usize| if (a ^ b) & bit == 0 { 1.0 / 3.0 } else { 1.0 / 6.0 };
            let on = |c: usize| (c >> 2 == 1) == up;
            *entry = if on(a) && on(b) { along(1) * along(2) } else { 0.0 };
        }
        let cell = if up { cell + 3 * PIECES } else { cell };
        FaceSpring { cell, shape, stiffness }
    };
    let rigid = f64::INFINITY;
    let block = |forces: &[f64]| {
        let mut problem = unloaded(&grid);
        problem.face_springs = (0..PIECES).map(|n| side(n, false, [rigid, rigid, 0.0])).collect();
        problem.contacts = (0..2 * PIECES)
            .map(|n| Contact {
                spring: side(n % PIECES, n >= PIECES, [0.0, 0.0, rigid]),
                push: [0.0, 0.0, if n >= PIECES { 1.0 } else { -1.0 }],
            })
            .collect();
        let spread = end(&grid, 0.0);
        problem.load = forces
            .iter()
            .flat_map(|force| {
                // All through the block, with a little more at one end
                let all = loads(&spread, [0.0, 0.0, 0.2 * force]);
                all.into_iter().zip(0..).map(move |(f, i)| {
                    let even = 1.0 / 175.0;
                    if i % 3 == 2 { f + force * even } else { f }
                })
            })
            .collect();
        problem
    };
    let parameters = Parameters {
        volume_fraction: 0.5,
        filter_radius: 1.5,
        ..SOLID
    };
    start(&grid, block(forces), parameters)
}

#[test]
fn a_contact_holds_against_the_load_that_pushes_on_it() {
    let new = between_plates;
    let (mut up, mut down, mut both) = (new(&[1.0]), new(&[-2.0]), new(&[1.0, -2.0]));
    let mut optimized = new(&[-2.0]);
    for (design, iteration) in run(&mut optimized, 6) {
        let [one, other, all] = [&mut up, &mut down, &mut both].map(|job| evaluate(job, &design, iteration.beta));
        assert_eq!(other.compliances[0].0, iteration.compliance);
        for (load, (alone, job)) in [(one, &up), (other, &down)].into_iter().enumerate() {
            close(all.compliances[load].0, alone.compliances[0].0, 1e-6);
            assert_eq!(both.contact(load), job.contact(0));
            let held = both.contact(load).iter().take(PIECES).filter(|h| **h).count();
            assert_eq!(held > 0, load == 1);
        }
    }
    let mut movement = |load: usize| {
        let solid = with(4, |cx| both.solid(cx, 0.1, load)).unwrap().unwrap();
        solid.displacement.iter().skip(2).step_by(3).sum::<f64>()
    };
    assert!(movement(1) < 0.0 && movement(0) > 0.0);

    // The full block, placed as a finished one: each load has contacts of its own, whatever force acts then.
    with(4, |cx| both.place_density(cx, vec![1.0; 175], 0.5)).unwrap();
    let pull = between_plates(&[1.0]).load(0).unwrap().unwrap().into_owned();
    let mut moved = |load: usize, by: f64| {
        let force: Vec<f64> = pull.iter().map(|f| by * f).collect();
        let u = with(4, |cx| both.displace(cx, load, &force, false)).unwrap().unwrap();
        u.iter().skip(2).step_by(3).sum::<f64>()
    };
    let (up, down) = (moved(0, 1.0), moved(1, 1.0));
    assert!((up - down).abs() > 1e-3 * up);
    close(moved(0, -5.0), -5.0 * up, 1e-6);
}

#[test]
fn what_cannot_be_evaluated_is_refused() {
    let grid = grid([4, 2, 2], 1.0);
    let refusal = |job: &mut Optimization, design: Vec<f64>, beta: f64| {
        with(1, |cx| job.evaluate(cx, design, beta, Stress::Nothing))
            .err()
            .map_or(String::new(), |e| e.to_string())
    };
    let mut job = start(&grid, beam(&grid, &[DOWN, ASIDE]), PARAMETERS);
    assert_eq!(refusal(&mut job, vec![0.5; 16], 1.0), "");
    for design in [vec![0.5; 15], vec![1.5; 16], vec![f64::NAN; 16]] {
        assert!(refusal(&mut job, design, 1.0).contains("density from 0 to 1"));
    }
    for beta in [0.5, f64::NAN, f64::INFINITY] {
        assert!(refusal(&mut job, vec![0.5; 16], beta).contains("β must be"));
    }
    assert!(
        iterate(&mut job, 1)
            .err()
            .unwrap()
            .to_string()
            .contains("needs a weight for each")
    );
    let mut mechanism = beam(&grid, &[DOWN]);
    mechanism.output = loads(&end(&grid, 0.0), ASIDE);
    mechanism.springs = vec![1.0; 135];
    let parameters = Parameters {
        max_compliance: Some(100.0),
        ..PARAMETERS
    };
    assert!(refusal(&mut start(&grid, mechanism, parameters), vec![0.5; 16], 1.0).contains("mechanism"));
}

fn placed(job: &mut Optimization, density: &[f64], level: f64) -> Volumes {
    with(4, |cx| job.place_density(cx, density.to_vec(), level)).unwrap()
}

/// A density per node that depends on its place
fn nodal(grid: &Grid, of: impl Fn(Vec3) -> f64) -> Vec<f64> {
    let [nx, ny, _] = grid.cells.map(|n| n + 1);
    let at = |node: usize| [node % nx, node / nx % ny, node / nx / ny];
    (0..grid.node_count())
        .map(|node| of(std::array::from_fn(|d| at(node)[d] as f64 * grid.size[d])))
        .collect()
}

#[test]
fn a_finished_part_moves_under_any_force_as_under_its_load() {
    let grid = grid([10, 4, 4], 1.0);
    let mut job = start(&grid, beam(&grid, &[DOWN, ASIDE]), PARAMETERS);
    evaluate(&mut job, &uneven(160, 0.6), 1.0);
    let density = job.physical().to_vec();
    let solid = with(4, |cx| job.solid(cx, 0.3, 1)).unwrap().unwrap().displacement;
    placed(&mut job, &density, 0.3);
    let force = beam(&grid, &[ASIDE]).load;
    assert_eq!(job.load(1).unwrap().as_deref(), Some(&force[..]));
    assert!(job.load(2).unwrap().is_none());
    let moved = with(4, |cx| job.displace(cx, 0, &force, false)).unwrap().unwrap();
    let largest = solid.iter().fold(0.0, |most: f64, u| most.max(u.abs()));
    assert!(farthest(&moved, &solid) < 1e-6 * largest);
    assert_eq!(
        with(1, |cx| job.displace(cx, 0, &force, false)).unwrap().unwrap(),
        moved
    );
}

#[test]
fn the_volume_of_a_finished_part_ends_where_its_density_does() {
    // Solid below a slope through the cells, whatever their size and the unit
    for (n, unit) in [(1, 1.0), (2, 1.0), (4, 1.0), (2, 1e-3)] {
        let grid = grid([10 * n, 4 * n, 4 * n], unit / n as f64);
        let mut job = start(&grid, beam(&grid, &[DOWN]), PARAMETERS);
        let slope = |[x, _, z]: Vec3| (0.5 + (2.3 + 0.1 * x / unit - z / unit) / 4.0).clamp(0.0, 1.0);
        let density = nodal(&grid, slope);
        let Volumes {
            of_nodes: volumes,
            in_cells,
            ..
        } = placed(&mut job, &density, 0.5);
        close(volumes.iter().sum(), 4.0 * 10.0 * 2.8 * unit.powi(3), 2e-3 / n as f64);
        assert!(density.iter().zip(&volumes).all(|(rho, v)| (*rho > 0.5) == (*v > 0.0)));
        // Its middle along z tells whether each node has its own share: ∫ 4 (2.3 + 0.1 x)² / 2 dx
        let height = nodal(&grid, |[_, _, z]| z);
        let moment: f64 = volumes.iter().zip(&height).map(|(v, z)| v * z).sum();
        close(moment, 158.4667 * unit.powi(4), 5e-2 / (n * n) as f64);
        // The same from the cells, and full ones below the slope
        close(
            in_cells.as_flattened().iter().sum::<f64>() * (unit / n as f64).powi(3) / 8.0,
            volumes.iter().sum(),
            1e-12,
        );
        assert!(
            in_cells
                .as_flattened()
                .iter()
                .all(|share| (0.0..1.0 + 1e-12).contains(share))
        );
        in_cells[..40 * n * n]
            .as_flattened()
            .iter()
            .for_each(|share| close(*share, 1.0, 1e-12));
    }
}

#[test]
fn bodies_that_join_no_load_with_a_support_are_left_out() {
    let grid = grid([12, 4, 6], 1.0);
    let mut job = start(&grid, beam(&grid, &[DOWN]), PARAMETERS);
    let bodies = |more: f64| {
        nodal(&grid, move |[x, y, z]| match z {
            _ if z < 2.5 => 1.0,
            // On the support, and in the middle of nothing, with a single void node below
            _ if z > 3.5 && (x < 2.5 || (4.5..6.5).contains(&x) && y > 1.5) => more,
            _ => 0.0,
        })
    };
    let (alone, with_others) = (placed(&mut job, &bodies(0.0), 0.5), placed(&mut job, &bodies(1.0), 0.5));
    assert_eq!(alone.of_nodes, with_others.of_nodes);
    assert_eq!(alone.in_cells, with_others.in_cells);
    close(alone.of_nodes.iter().sum(), 12.0 * 4.0 * 2.5, 1e-12);
    // Nor do they stiffen it.
    let mut force = beam(&grid, &[DOWN]).load;
    let at_part = 3 * 13 * 5 * 3;
    force[at_part..].fill(0.0);
    let mut moved = |more| {
        placed(&mut job, &bodies(more), 0.5);
        with(4, |cx| job.displace(cx, 0, &force, false)).unwrap().unwrap()
    };
    let (alone, with_others) = (moved(0.0), moved(1.0));
    let off = alone[..at_part].iter().zip(&with_others).map(|(a, b)| (a - b).abs());
    assert!(off.fold(0.0, f64::max) < 1e-6 * alone[at_part - 1].abs());

    let refused = |job: &mut Optimization, density: Vec<f64>| {
        with(4, |cx| job.place_density(cx, density, 0.5))
            .err()
            .unwrap()
            .to_string()
    };
    let apart = nodal(&grid, |[x, ..]| f64::from((x - 6.0).abs() > 1.5));
    assert!(refused(&mut job, apart).contains("join a load with a support"));
    assert!(refused(&mut job, vec![1.0; 3]).contains("for each node"));
}

#[test]
fn a_force_that_the_supports_do_not_hold_moves_nothing() {
    let grid = grid([6, 4, 4], 1.0);
    let mut problem = beam(&grid, &[[1.0, 0.0, 0.0]]);
    // Free to turn around a corner of the held side
    for (node, fixed) in problem.fixed.as_chunks_mut::<3>().0.iter_mut().enumerate() {
        (fixed[1], fixed[2]) = (node == 0, node == 0);
    }
    let mut job = start(&grid, problem, PARAMETERS);
    let along = |force: Vec3| beam(&grid, &[force]).load;
    let before = with(4, |cx| job.displace(cx, 0, &along(DOWN), false)).err().unwrap();
    assert!(before.to_string().contains("no finished part"));
    let part = nodal(&grid, |[_, y, _]| f64::from(y < 2.5));
    placed(&mut job, &part, 0.5);
    let mut held = |force: Vec3| {
        with(4, |cx| job.displace(cx, 0, &along(force), false))
            .unwrap()
            .is_some()
    };
    assert!(!held(DOWN));
    assert!(held([0.0; 3]));

    // Two forces against each other, in the void beside the part
    let pair = nodal(&grid, |at| match at {
        [3.0, 4.0, 2.0] => 1.0,
        [5.0, 4.0, 2.0] => -1.0,
        _ => 0.0,
    });
    let pair: Vec<f64> = pair.iter().flat_map(|f| [*f, 0.0, 0.0]).collect();
    assert!(with(4, |cx| job.displace(cx, 0, &pair, false)).unwrap().is_none());
    let moved = with(4, |cx| job.displace(cx, 0, &pair, true)).unwrap().unwrap();
    assert!(moved.iter().zip(&pair).map(|(u, f)| u * f).sum::<f64>() > 0.0);
}

/// The share of the movement that is missing, by energy
fn check_rough(job: &mut Optimization, force: &[f64], tolerance: f64) -> f64 {
    let rough = |threads| with(threads, |cx| job.displace_roughly(cx, 0, force, tolerance));
    let [one, four] = [1, 4].map(rough).map(|found| found.unwrap().unwrap());
    assert_eq!((&one.displacement, &one.left), (&four.displacement, &four.left));
    let without: Vec<f64> = force.iter().zip(&one.left).map(|(f, left)| f - left).collect();
    let mut exact = |force: &[f64]| with(4, |cx| job.displace(cx, 0, force, true)).unwrap().unwrap();
    let largest = one.displacement.iter().fold(0.0, |most: f64, u| most.max(u.abs()));
    assert!(largest > 0.0 && farthest(&exact(&without), &one.displacement) < 1e-6 * largest);
    let work = |force: &[f64], u: &[f64]| force.iter().zip(u).map(|(f, u)| f * u).sum::<f64>();
    (work(&one.left, &exact(&one.left)) / work(force, &exact(force))).sqrt()
}

#[test]
fn a_rough_displacement_is_the_exact_one_under_the_force_without_what_is_left() {
    // Solid below a slope, on two meshes and in two units
    let missing = |n: usize, unit: f64, by: f64, tolerance: f64| {
        let grid = grid([10 * n, 4 * n, 4 * n], unit / n as f64);
        let mut problem = beam(&grid, &[DOWN.map(|f| by * f)]);
        // Held elastically at the loaded end
        let elastic = 1e-2 * unit / (n * n) as f64;
        problem.springs = (0..3 * grid.node_count())
            .map(|i| {
                if i % 3 == 1 && i / 3 % (10 * n + 1) == 10 * n {
                    elastic
                } else {
                    0.0
                }
            })
            .collect();
        let mut job = start(&grid, problem, PARAMETERS);
        let slope = |[x, _, z]: Vec3| (0.5 + (2.3 + 0.1 * x / unit - z / unit) / 4.0).clamp(0.0, 1.0);
        placed(&mut job, &nodal(&grid, slope), 0.5);
        check_rough(&mut job, &beam(&grid, &[ASIDE.map(|f| by * f)]).load, tolerance)
    };
    for (n, tolerance) in [(1, 0.1), (2, 0.1), (3, 0.1), (2, 0.5), (2, 1e-4)] {
        let share = missing(n, 1.0, 1.0, tolerance);
        assert!(
            share > 1e-3 * tolerance && share < 2.0 * tolerance,
            "{n} {tolerance} {share}"
        );
    }
    close(missing(2, 1e-3, 1e3, 0.1), missing(2, 1.0, 1.0, 0.1), 1e-6);
    // In a single step
    for n in [1, 2, 3] {
        let share = missing(n, 1.0, 1.0, 1.0);
        assert!(share > 0.01 && share < 0.7, "{n} {share}");
        close(missing(n, 1e-3, 1e3, 1.0), share, 1e-6);
    }
}

#[test]
fn a_single_layer_moves_roughly_as_well() {
    let grid = grid([24, 8, 1], 1.0);
    let mut problem = beam(&grid, &[ASIDE]);
    problem
        .fixed
        .iter_mut()
        .skip(2)
        .step_by(3)
        .for_each(|fixed| *fixed = true);
    let mut job = start(&grid, problem, PARAMETERS);
    placed(&mut job, &nodal(&grid, |[_, y, _]| f64::from(y < 5.5)), 0.5);
    for tolerance in [0.1, 1.0] {
        assert!(check_rough(&mut job, &beam(&grid, &[ASIDE]).load, tolerance) < 0.2);
    }
}

#[test]
fn a_rough_displacement_needs_a_part_and_a_tolerance() {
    let grid = grid([6, 4, 4], 1.0);
    let mut job = start(&grid, beam(&grid, &[DOWN]), PARAMETERS);
    let force = beam(&grid, &[DOWN]).load;
    let refusal = |job: &mut Optimization, tolerance: f64| {
        with(1, |cx| job.displace_roughly(cx, 0, &force, tolerance))
            .err()
            .unwrap()
            .to_string()
    };
    assert!(refusal(&mut job, 0.1).contains("no finished part"));
    placed(&mut job, &[1.0; 175], 0.5);
    for tolerance in [0.0, 1.1, -0.1, f64::NAN] {
        assert!(refusal(&mut job, tolerance).contains("tolerance"));
    }
}

/// f·u under a force that is no load of the problem, and Σ gₙ ρₙ, of a design
fn outside(job: &mut Optimization, design: &[f64], beta: f64, force: &[f64], factors: &[f64]) -> (f64, Vec<f64>, f64) {
    evaluate(job, design, beta);
    let u = with(4, |cx| job.displace(cx, 0, force, false)).unwrap().unwrap();
    let sum = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(a, b)| a * b).sum::<f64>();
    (sum(force, &u), u, sum(factors, job.physical()))
}

#[test]
fn a_design_moves_under_any_force_and_says_how_that_changes() {
    // In two units: lengths and forces
    for (unit, by) in [(1.0, 1.0), (1e-3, 1e3)] {
        let grid = grid([8, 4, 4], unit);
        let mut problem = beam(&grid, &[DOWN.map(|f| by * f)]);
        problem.zones[3] = Zone::Solid;
        let parameters = Parameters {
            filter_radius: 1.2 * unit,
            ..PARAMETERS
        };
        let mut job = start(&grid, problem, parameters);
        let force = beam(&grid, &[ASIDE.map(|f| by * f)]).load;
        let factors = nodal(&grid, |[x, y, _]| (0.3 * x - y) / unit);
        let (mut design, beta) = (uneven(128, 0.3), 2.0);
        let (_, u, _) = outside(&mut job, &design, beta, &force, &factors);
        let change = |job: &mut Optimization, threads, displacements: &[(f64, Vec<f64>)], factors: &[f64]| {
            with(threads, |cx| job.differentiate(cx, 0, displacements, factors)).unwrap()
        };
        let moved = change(&mut job, 4, &[(-1.0, u.clone())], &vec![0.0; factors.len()]);
        let dense = change(&mut job, 4, &[], &factors);
        // Together, in two halves, and after the finished part was looked at
        with(4, |cx| job.solid(cx, 0.3, 0)).unwrap();
        let both = change(&mut job, 1, &[(-0.25, u.clone()), (-0.75, u.clone())], &factors);
        let largest = both.iter().fold(0.0, |most: f64, x| most.max(x.abs()));
        for ((both, moved), dense) in both.iter().zip(&moved).zip(&dense) {
            assert!((both - moved - dense).abs() < 1e-9 * largest);
        }
        assert_eq!((moved[3], dense[3]), (0.0, 0.0));
        for cell in [0, 41, 127] {
            let step = 1e-4;
            let mut at = |x: f64| {
                let before = std::mem::replace(&mut design[cell], x);
                let found = outside(&mut job, &design, beta, &force, &factors);
                design[cell] = before;
                (found.0, found.2)
            };
            let x = uneven(128, 0.3)[cell];
            let (less, more) = (at(x - step), at(x + step));
            close(moved[cell], (more.0 - less.0) / (2.0 * step), 1e-4);
            close(dense[cell], (more.1 - less.1) / (2.0 * step), 1e-4);
        }
    }
}

#[test]
fn a_design_moves_roughly_as_well() {
    let grid = grid([12, 4, 4], 1.0);
    let mut job = start(&grid, beam(&grid, &[DOWN]), PARAMETERS);
    evaluate(&mut job, &uneven(192, 0.2), 4.0);
    for tolerance in [0.1, 1.0] {
        assert!(check_rough(&mut job, &beam(&grid, &[ASIDE]).load, tolerance) < 0.2);
    }
}

#[test]
fn a_design_moves_the_same_after_its_stress_was_asked_for() {
    let grid = grid([12, 4, 4], 1.0);
    let force = beam(&grid, &[ASIDE]).load;
    let moved = [(Stress::Nothing, false), (Stress::Mean, false), (Stress::Mean, true)].map(|(stress, finished)| {
        let mut job = start(&grid, beam(&grid, &[DOWN]), PARAMETERS);
        let found = with(4, |cx| job.evaluate(cx, uneven(192, 0.3), 2.0, stress)).unwrap();
        assert_eq!(found.compliances.len(), 1);
        if finished {
            with(4, |cx| job.finished_stress(cx)).unwrap();
        }
        let u = with(4, |cx| job.displace(cx, 0, &force, false)).unwrap().unwrap();
        force.iter().zip(&u).map(|(f, u)| f * u).sum::<f64>()
    });
    close(moved[1], moved[0], 1e-6);
    close(moved[2], moved[0], 1e-6);
}

#[test]
fn a_design_under_each_load_has_the_contacts_of_that_load() {
    let mut job = between_plates(&[1.0, -2.0]);
    let design = uneven(96, 0.5);
    for _ in 0..3 {
        evaluate(&mut job, &design, 1.0);
    }
    let compliances = evaluate(&mut job, &design, 1.0).compliances;
    assert!(job.contact(0) != job.contact(1));
    for n in [1, 0, 0, 1] {
        let force = job.load(n).unwrap().unwrap().into_owned();
        let u = with(4, |cx| job.displace(cx, n, &force, false)).unwrap().unwrap();
        close(force.iter().zip(&u).map(|(f, u)| f * u).sum(), compliances[n].0, 1e-6);
        let nothing = vec![0.0; 175];
        let change = with(4, |cx| job.differentiate(cx, n, &[(-1.0, u)], &nothing)).unwrap();
        let largest = compliances[n].1.iter().fold(0.0, |most: f64, x| most.max(x.abs()));
        assert!(farthest(&change, &compliances[n].1) < 1e-5 * largest);
    }
}

#[test]
fn a_design_is_moved_only_after_it_was_evaluated_and_without_symmetry() {
    let grid = grid([6, 4, 4], 1.0);
    let mut job = start(&grid, beam(&grid, &[DOWN]), PARAMETERS);
    let u = beam(&grid, &[DOWN]).load;
    let refusal = |job: &mut Optimization, number, u: &[f64], factors: usize| {
        with(1, |cx| {
            job.differentiate(cx, number, &[(1.0, u.to_vec())], &vec![0.0; factors])
        })
        .err()
        .unwrap()
        .to_string()
    };
    assert!(refusal(&mut job, 0, &u, 175).contains("no design evaluated"));
    evaluate(&mut job, &[0.5; 96], 1.0);
    assert!(refusal(&mut job, 1, &u, 175).contains("one of the loads"));
    assert!(refusal(&mut job, 0, &u[1..], 175).contains("three values"));
    assert!(refusal(&mut job, 0, &u, 174).contains("one for each density"));
    placed(&mut job, &[1.0; 175], 0.5);
    assert!(refusal(&mut job, 0, &u, 175).contains("no design evaluated"));

    let mirror = Turn::mirror(1);
    let symmetry = Symmetry::new(&[mirror], [false, true, false]);
    let problem = beam(&grid, &[DOWN]);
    let mut half = Optimization::on_symmetric_grid(&grid, None, problem, &symmetry, PARAMETERS, None).unwrap();
    evaluate(&mut half, &[0.5; 48], 1.0);
    assert!(refusal(&mut half, 0, &u, 175).contains("without symmetry"));
}
