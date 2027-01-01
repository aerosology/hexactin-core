//! A share computed under each load as its image goes on under that load agrees with the whole.

#[allow(dead_code)]
mod common;

use common::{SOLID, corners, unloaded};
use topo_core::discretization::{CellKind, Grid, Mesh, number, place};
use topo_core::job::{CancelWord, Context, JobError};
use topo_core::mesh::Folded;
use topo_core::opt::{Evaluation, Optimization, Stress};
use topo_core::pool::NativePool;
use topo_core::problem::{FaceSpring, Parameters, Problem};
use topo_core::symmetry::{Image, Loads, Symmetry, Turn};

type Vec3 = [f64; 3];

const PARAMETERS: Parameters = Parameters {
    filter_radius: 1.2,
    ..SOLID
};
/// The mirroring along z reverses the first one, that along y the second one.
const FORCES: [Vec3; 3] = [[0.0, 0.0, -2.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0]];

fn with<T>(threads: usize, run: impl FnOnce(&Context<'_>) -> T) -> T {
    let (pool, cancel) = (NativePool::new(threads).unwrap(), CancelWord::new());
    run(&Context {
        pool: &pool,
        cancel: &cancel,
        id: 1,
    })
}

#[derive(Clone)]
struct Part {
    grid: Grid,
    inside: Option<Vec<[f32; 8]>>,
    problem: Problem,
}

/// Held at x = 0, with these forces on the other end, each a load of its own. The stress counts less near both ends.
fn beam(cells: [usize; 3], size: f64, forces: &[Vec3]) -> Part {
    let grid = Grid {
        cells,
        size: [size; 3],
        origin: [0.0; 3],
    };
    let mut problem = unloaded(&grid);
    let count = cells.map(|n| n + 1);
    let along = |node: usize| place(count, node)[0];
    for node in (0..grid.node_count()).filter(|node| along(*node) == 0) {
        problem.fixed[3 * node..][..3].fill(true);
    }
    // The integral of the shape function of each node over the end, for a force of 1 on all of it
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
    problem.spared = (0..grid.node_count())
        .map(|node| along(node) < 2 || along(node) > cells[0] - 2)
        .collect();
    Part {
        grid,
        inside: None,
        problem,
    }
}

/// Gives each load a body force along its own force, in a unit of length this much smaller.
fn weigh(part: &mut Part, forces: &[Vec3], unit: f64) {
    part.problem.body_force = forces.iter().map(|f| f.map(|f| 0.005 * f / unit.powi(3))).collect();
}

fn mesh_of(grid: &Grid) -> Mesh {
    let count = grid.cells.map(|n| n + 1);
    let mut mesh = Mesh::default();
    for node in 0..grid.node_count() {
        let at = place(count, node);
        mesh.points
            .push(std::array::from_fn(|d| grid.origin[d] + at[d] as f64 * grid.size[d]));
    }
    for cell in 0..grid.cell_count() {
        let c = corners(grid, place(grid.cells, cell)).map(|node| node as u32);
        mesh.kinds.push(CellKind::Hexahedron);
        mesh.nodes.extend([c[0], c[1], c[3], c[2], c[4], c[5], c[7], c[6]]);
    }
    mesh
}

/// Symmetric across the middle of y and z
fn uneven(grid: &Grid) -> Vec<f64> {
    (0..grid.cell_count())
        .map(|cell| {
            let [i, j, k] = place(grid.cells, cell);
            let [j, k] = [j.min(grid.cells[1] - 1 - j), k.min(grid.cells[2] - 1 - k)];
            0.3 + 0.7 * ((i + 31 * j + 47 * k) * 7919 % 101) as f64 / 101.0
        })
        .collect()
}

#[derive(Clone, Copy, PartialEq, Debug)]
enum On {
    Cubes,
    Mesh,
}

/// What values at the computed nodes are at all nodes under a load
type Unfold = Box<dyn Fn(&[f64], usize) -> Vec<f64>>;

/// A job for the share that the mirrorings along `axes` leave, and how to get from it to the whole and back.
struct Share {
    job: Optimization,
    /// For each cell of the whole part
    cells: Vec<usize>,
    unfold: Unfold,
}

/// What the mirroring along an axis makes of each load
fn kinds(part: &Part, axis: usize) -> Vec<Loads> {
    let size = 3 * part.grid.node_count();
    let of = |(n, load): (usize, &[f64])| {
        let mut alone = unloaded(&part.grid);
        alone.load = load.to_vec();
        alone.body_force = part.problem.body_force.get(n).copied().into_iter().collect();
        Turn::mirror(axis).loads(&part.grid, &alone).unwrap()
    };
    part.problem.load.chunks_exact(size).enumerate().map(of).collect()
}

fn share(part: &Part, on: On, axes: &[usize], parameters: Parameters) -> Share {
    let Part { grid, inside, problem } = part.clone();
    let loads = problem.load.len() / (3 * grid.node_count());
    let like: Vec<Vec<Loads>> = axes.iter().map(|axis| kinds(part, *axis)).collect();
    if on == On::Mesh {
        let images = |load: usize| {
            let image = |(axis, like): (&usize, &Vec<Loads>)| Image {
                turn: Turn::mirror(*axis),
                loads: Some(like[load]),
            };
            axes.iter().zip(&like).map(image).collect()
        };
        let all: Vec<Vec<Image>> = (0..loads).map(images).collect();
        let mesh = mesh_of(&grid);
        let folded = with(2, |cx| Folded::by_load(&mesh, &all, cx)).unwrap();
        assert_eq!(folded.copies(), 1 << axes.len());
        return Share {
            job: Optimization::on_folded_mesh(&mesh, &folded, problem, parameters, None).unwrap(),
            cells: (0..grid.cell_count())
                .map(|cell| folded.computed_cell(cell).0)
                .collect(),
            unfold: Box::new(move |values, load| {
                if values.len() == 3 * folded.mesh.points.len() {
                    let all = folded.unfold(values.as_chunks::<3>().0, load).unwrap();
                    return all.into_flattened();
                }
                let all = folded.unfold(values.as_chunks::<1>().0, load).unwrap();
                all.into_flattened()
            }),
        };
    }
    let halved = std::array::from_fn(|d| axes.contains(&d));
    let turns: Vec<Turn> = axes.iter().map(|axis| Turn::mirror(*axis)).collect();
    let reversed = |load: usize| {
        let mut reversed = [false; 3];
        for (axis, like) in axes.iter().zip(&like) {
            reversed[*axis] = like[load] == Loads::Reversed;
        }
        reversed
    };
    let symmetry = Symmetry::new(&turns, halved).with_reversed((0..loads).map(reversed).collect());
    let job = Optimization::on_symmetric_grid(&grid, inside, problem, &symmetry, parameters, None).unwrap();
    let half: [usize; 3] = std::array::from_fn(|d| grid.cells[d] >> usize::from(halved[d]));
    let cells = (0..grid.cell_count()).map(|cell| {
        let at = place(grid.cells, cell);
        number(
            half,
            std::array::from_fn(|d| at[d].min(if halved[d] { grid.cells[d] - 1 - at[d] } else { at[d] })),
        )
    });
    Share {
        job,
        cells: cells.collect(),
        unfold: Box::new(move |values, load| {
            if values.len() == 3 * half.iter().map(|n| n + 1).product::<usize>() {
                let mirrored = |u, axis| symmetry.displacement(u, axis, load);
                let all = symmetry.unfold(&grid, values.as_chunks::<3>().0, mirrored);
                return all.flatten().collect();
            }
            symmetry.unfold(&grid, values, |x, _| x).collect()
        }),
    }
}

/// For the whole part: the evaluation with derivatives by the cells that are computed, the highest stress of the finished part, its
/// displacement and its stress under each load.
struct Outcome {
    evaluation: Evaluation,
    highest: Vec<Option<f64>>,
    displacements: Vec<Vec<f64>>,
    stresses: Vec<Vec<f64>>,
}

fn outcome(part: &Part, on: On, axes: &[usize], threads: usize) -> (Outcome, Vec<usize>) {
    let Share { mut job, cells, unfold } = share(part, on, axes, PARAMETERS);
    let all = uneven(&part.grid);
    let mut design = vec![0.0; job.zones().len()];
    cells.iter().zip(&all).for_each(|(own, x)| design[*own] = *x);
    let found = with(threads, |cx| -> Result<Outcome, JobError> {
        // Once more, for what is left from the last load when the first one comes again
        job.evaluate(cx, design.clone(), 2.0, Stress::Nothing)?;
        let evaluation = job.evaluate(cx, design, 2.0, Stress::Mean)?;
        let highest = job.finished_stress(cx)?;
        let (mut displacements, mut stresses) = (vec![], vec![]);
        for load in 0..evaluation.compliances.len() {
            let solid = job.solid(cx, 0.2, load)?.unwrap();
            displacements.push(unfold(&solid.displacement, load));
            stresses.push(unfold(&solid.stress, load));
        }
        Ok(Outcome {
            evaluation,
            highest,
            displacements,
            stresses,
        })
    });
    (found.unwrap(), cells)
}

fn close(a: f64, b: f64, by: f64) {
    assert!((a - b).abs() <= by * b.abs(), "{a} {b}");
}

fn all_close(a: &[f64], b: &[f64], by: f64, what: &str) {
    assert_eq!(a.len(), b.len());
    let largest = b.iter().fold(0.0, |most: f64, b| most.max(b.abs()));
    let farthest = a.iter().zip(b).fold(0.0, |most: f64, (a, b)| most.max((a - b).abs()));
    assert!(
        largest > 0.0 && farthest <= by * largest,
        "{what}: {farthest} of {largest}"
    );
}

fn compare(part: &Part, on: On, axes: &[usize]) {
    let (whole, _) = outcome(part, on, &[], 3);
    let (own, cells) = outcome(part, on, axes, 3);
    close(own.evaluation.volume, whole.evaluation.volume, 1e-9);
    let gathered = |change: &[f64]| {
        let mut sums = vec![0.0; change.len() >> axes.len()];
        cells.iter().zip(change).for_each(|(own, x)| sums[*own] += x);
        sums
    };
    let pairs = [
        (&own.evaluation.compliances, &whole.evaluation.compliances, 1e-6),
        (&own.evaluation.stresses, &whole.evaluation.stresses, 1e-5),
    ];
    for (own, whole, by) in pairs {
        assert_eq!(own.len(), whole.len());
        for ((value, change), (expected, all)) in own.iter().zip(whole) {
            close(*value, *expected, by);
            all_close(change, &gathered(all), 10.0 * by, "derivative");
        }
    }
    for load in 0..whole.displacements.len() {
        close(own.highest[load].unwrap(), whole.highest[load].unwrap(), 1e-5);
        all_close(
            &own.displacements[load],
            &whole.displacements[load],
            1e-5,
            "displacement",
        );
        all_close(&own.stresses[load], &whole.stresses[load], 1e-5, "stress");
    }
}

#[test]
fn a_half_and_a_quarter_agree_with_the_whole_under_each_load() {
    let part = beam([10, 4, 6], 1.0, &FORCES);
    let differ = |axis: usize| kinds(&part, axis).iter().any(|like| *like != kinds(&part, axis)[0]);
    assert!(differ(1) && differ(2));
    for on in [On::Cubes, On::Mesh] {
        for axes in [&[1][..], &[2], &[1, 2]] {
            compare(&part, on, axes);
        }
    }
}

/// Springs on the planes count half there, whatever the planes hold.
#[test]
fn springs_and_a_cut_part_agree_as_well() {
    let mut part = beam([10, 4, 6], 1.0, &FORCES);
    let count = part.grid.cells.map(|n| n + 1);
    part.problem.fixed.fill(false);
    part.problem.springs = (0..part.grid.node_count())
        .flat_map(|node| {
            if place(count, node)[0] == 5 {
                [0.5, 1.0, 2.0]
            } else {
                [0.0; 3]
            }
        })
        .collect();
    for cell in (0..part.grid.cell_count()).step_by(10) {
        part.problem.face_springs.push(FaceSpring {
            cell,
            shape: [1.0 / 64.0; 36],
            stiffness: [500.0, 40.0, 60.0],
        });
    }
    for on in [On::Cubes, On::Mesh] {
        compare(&part, on, &[1, 2]);
    }
    let mut inside = vec![[1.0; 8]; part.grid.cell_count()];
    for (cell, shares) in inside.iter_mut().enumerate() {
        let [_, j, _] = place(part.grid.cells, cell);
        for (eighth, share) in shares.iter_mut().enumerate() {
            let out = (j as f64 + if eighth >> 1 & 1 == 1 { 0.75 } else { 0.25 } - 2.0).abs();
            *share = if out > 1.5 { 0.6 } else { 1.0 };
        }
    }
    part.inside = Some(inside);
    compare(&part, On::Cubes, &[1, 2]);
}

#[test]
fn a_body_force_of_each_load_agrees_as_well() {
    let mut part = beam([10, 4, 6], 1.0, &FORCES);
    weigh(&mut part, &FORCES, 1.0);
    // The last one is nothing but a body force.
    let nodes = part.grid.node_count();
    part.problem.load[6 * nodes..].fill(0.0);
    for on in [On::Cubes, On::Mesh] {
        for axes in [&[1][..], &[2], &[1, 2]] {
            compare(&part, on, axes);
        }
    }
    let mut layer = beam([14, 6, 1], 1.0, &FORCES);
    weigh(&mut layer, &FORCES, 1.0);
    compare(&layer, On::Cubes, &[1]);
}

/// A single layer has a direct solver of its own.
#[test]
fn a_single_layer_agrees_as_well() {
    let part = beam([14, 6, 1], 1.0, &FORCES);
    for on in [On::Cubes, On::Mesh] {
        compare(&part, on, &[1]);
    }
    // The solution does not show a solver that still has the supports of another load, but it takes longer.
    let part = beam([14, 6, 1], 1.0, &FORCES[1..]);
    assert!(outcome(&part, On::Cubes, &[1], 2).0.evaluation.solver_iterations <= 3);
}

/// Wherever it ends, also between two loads that the planes hold otherwise
#[test]
fn a_cancel_leaves_nothing_behind() {
    let part = beam([10, 4, 6], 1.0, &FORCES);
    for on in [On::Cubes, On::Mesh] {
        let mut job = share(&part, on, &[1, 2], PARAMETERS).job;
        let design = vec![0.6; job.zones().len()];
        let (pool, cancel) = (NativePool::new(2).unwrap(), CancelWord::new());
        let cx = Context {
            pool: &pool,
            cancel: &cancel,
            id: 1,
        };
        let expected = job.evaluate(&cx, design.clone(), 2.0, Stress::Mean).unwrap();
        let mut cancelled = 0;
        for round in 0..20 {
            cancel.request(0);
            let ended = std::thread::scope(|scope| {
                scope.spawn(|| {
                    std::thread::sleep(std::time::Duration::from_micros(150 * round));
                    cancel.request(1);
                });
                job.evaluate(&cx, design.clone(), 2.0, Stress::Mean)
                    .and_then(|_| job.finished_stress(&cx))
            });
            cancelled += usize::from(matches!(ended, Err(JobError::Cancelled)));
            cancel.request(0);
            let again = job.evaluate(&cx, design.clone(), 2.0, Stress::Mean).unwrap();
            for load in 0..3 {
                close(again.compliances[load].0, expected.compliances[load].0, 1e-6);
                close(again.stresses[load].0, expected.stresses[load].0, 1e-5);
            }
        }
        assert!(cancelled > 0);
    }
}

#[test]
fn threads_and_the_order_of_the_loads_do_not_matter() {
    let [down, aside, along] = FORCES;
    let of = |on: On, forces: &[Vec3], threads: usize| outcome(&beam([10, 4, 6], 1.0, forces), on, &[1, 2], threads).0;
    for on in [On::Cubes, On::Mesh] {
        let one = of(on, &[down, aside, along], 1);
        let more = of(on, &[down, aside, along], 4);
        assert_eq!(one.evaluation.compliances, more.evaluation.compliances);
        assert_eq!(one.evaluation.stresses, more.evaluation.stresses);
        assert!(one.displacements == more.displacements && one.highest == more.highest);
        let turned = of(on, &[aside, along, down, aside], 2);
        for (load, other) in [(0, 2), (1, 0), (2, 1), (1, 3)] {
            close(
                one.evaluation.compliances[load].0,
                turned.evaluation.compliances[other].0,
                1e-8,
            );
            all_close(
                &one.displacements[load],
                &turned.displacements[other],
                1e-6,
                "displacement",
            );
        }
    }
}

#[test]
fn units_only_scale_the_result() {
    for on in [On::Cubes, On::Mesh] {
        let of = |unit: f64, force: f64| {
            let forces: Vec<Vec3> = FORCES.iter().map(|f| f.map(|f| force * f)).collect();
            let mut part = beam([10, 4, 6], unit, &forces);
            weigh(&mut part, &forces, unit);
            let parameters = Parameters {
                filter_radius: 1.2 * unit,
                ..PARAMETERS
            };
            let Share { mut job, cells, .. } = share(&part, on, &[1, 2], parameters);
            let mut design = vec![0.0; job.zones().len()];
            let all = uneven(&part.grid);
            cells.iter().zip(&all).for_each(|(own, x)| design[*own] = *x);
            with(2, |cx| job.evaluate(cx, design, 2.0, Stress::Mean)).unwrap()
        };
        let (one, scaled) = (of(1.0, 1.0), of(1e-3, 1e3));
        for load in 0..3 {
            // Force² / (stiffness · length), and force / length²
            close(scaled.compliances[load].0, 1e9 * one.compliances[load].0, 1e-7);
            close(scaled.stresses[load].0, 1e9 * one.stresses[load].0, 1e-6);
        }
    }
}

/// The same part on cells half and a third as large
#[test]
fn smaller_cells_change_little() {
    for on in [On::Cubes, On::Mesh] {
        let of = |n: usize| {
            let mut part = beam([8 * n, 4 * n, 4 * n], 1.0 / n as f64, &FORCES);
            weigh(&mut part, &FORCES, 1.0);
            let mut job = share(&part, on, &[1, 2], PARAMETERS).job;
            let design = vec![1.0; job.zones().len()];
            let all = with(4, |cx| job.evaluate(cx, design, 1.0, Stress::Nothing)).unwrap();
            [0, 1, 2].map(|load| all.compliances[load].0)
        };
        let [coarse, fine, finest] = [1, 2, 3].map(of);
        for load in 0..3 {
            close(fine[load], finest[load], 0.03);
            assert!((coarse[load] - finest[load]).abs() > (fine[load] - finest[load]).abs());
        }
    }
}
