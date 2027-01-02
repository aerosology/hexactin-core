//! What is computed by half agrees with the whole, and a design is symmetric where the loads are not.

use topo_core::discretization::{Grid, number, place};
use topo_core::job::{CancelWord, Context, Job, JobError, Status};
use topo_core::opt::Optimization;
use topo_core::pool::NativePool;
use topo_core::problem::{Aim, Block, Condition, Contact, FaceSpring, Material, Parameters, Problem, Turning, Zone};
use topo_core::symmetry::{Loads, Symmetry, Turn};

const PARAMETERS: Parameters = Parameters {
    volume_fraction: 0.4,
    penalty: 3.0,
    epsilon: 1e-6,
    filter_radius: 1.2,
    move_limit: 0.05,
    beta_interval: 5,
    beta_max: 8.0,
    max_iterations: 18,
    tolerance: 1e-9,
    max_compliance: None,
    max_displacement: None,
    max_stress: None,
    least_frequency: None,
    conservatism: None,
    bending_modes: false,
    solver_tolerance: None,
};

fn block(min: [f64; 3], max: [f64; 3]) -> Vec<Block> {
    vec![Block { min, max }]
}

fn problem(grid: &Grid, conditions: &[Condition]) -> Problem {
    let material = Material {
        young: 100.0,
        poisson: 0.3,
    };
    grid.problem(material, conditions).unwrap()
}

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

/// After each iteration, then the physical densities, displacement and stress on the whole grid.
struct Outcome {
    rows: Vec<[f64; 4]>,
    fields: [Vec<f64>; 3],
}

fn outcome(mut job: Optimization, grid: &Grid, symmetry: &Symmetry, threads: usize) -> Outcome {
    with(threads, |cx| {
        let mut rows = vec![];
        loop {
            let status = job.step(cx).unwrap();
            rows.extend(
                job.last()
                    .map(|i| [i.compliance, i.volume, i.change, i.output.unwrap_or(1.0)]),
            );
            if status == Status::Done {
                break;
            }
        }
        let solid = job.solid(cx, 0.5, 0).unwrap().unwrap();
        rows.push([solid.output.unwrap_or(1.0); 4]);
        let mirrored = |u, axis| symmetry.displacement(u, axis, 0);
        let displacement = symmetry.unfold(grid, solid.displacement.as_chunks::<3>().0, mirrored);
        Outcome {
            rows,
            fields: [
                symmetry.unfold(grid, job.physical(), |x, _| x).collect(),
                displacement.flatten().collect(),
                symmetry.unfold(grid, &solid.stress, |x, _| x).collect(),
            ],
        }
    })
}

fn difference(a: &[f64], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len());
    let largest = |values: &mut dyn Iterator<Item = f64>| values.fold(0.0, |a: f64, b| a.max(b.abs()));
    largest(&mut a.iter().zip(b).map(|(a, b)| a - b)) / largest(&mut a.iter().copied())
}

/// By half along the `axes`, across which the loads are the same or [`reversed`](Symmetry::with_reversed)
fn compare(
    grid: &Grid,
    inside: Option<&Vec<[f32; 8]>>,
    problem: &Problem,
    parameters: Parameters,
    axes: &[usize],
    reversed: [bool; 3],
) {
    let chosen: Vec<Turn> = axes.iter().map(|axis| Turn::mirror(*axis)).collect();
    let run = |halved: [bool; 3], chosen: &[Turn], threads| {
        let symmetry = Symmetry::new(chosen, halved).with_reversed(vec![reversed]);
        let (inside, problem) = (inside.cloned(), problem.clone());
        let job = Optimization::on_symmetric_grid(grid, inside, problem, &symmetry, parameters, None).unwrap();
        outcome(job, grid, &symmetry, threads)
    };
    let half = run([0, 1, 2].map(|d| axes.contains(&d)), &chosen, 1);
    let threads = run([0, 1, 2].map(|d| axes.contains(&d)), &chosen, 3);
    assert!(half.rows == threads.rows && half.fields == threads.fields);
    let whole = run([false; 3], &[], 3);
    assert!(half.rows.len() > 5 && half.rows.len() == whole.rows.len());
    for (half, whole) in half.rows.iter().zip(&whole.rows) {
        assert!((half[0] / whole[0] - 1.0).abs() < 1e-6, "{half:?} {whole:?}");
        assert!((half[3] / whole[3] - 1.0).abs() < 1e-5, "{half:?} {whole:?}");
        assert!(
            (half[1] - whole[1]).abs() < 1e-6 && (half[2] - whole[2]).abs() < 1e-5,
            "{half:?} {whole:?}"
        );
    }
    for (name, (half, whole)) in ["density", "displacement", "stress"]
        .iter()
        .zip(half.fields.iter().zip(&whole.fields))
    {
        let difference = difference(whole, half);
        assert!(difference < 1e-5, "{name}: {difference}");
    }
}

/// A cantilever with a sloping top on both sides of y = 4, on supports over a face, with contacts below its free end.
#[test]
fn half_of_a_cut_part_agrees_with_the_whole() {
    let grid = grid([16, 8, 6], 1.0);
    let mut inside = vec![[1.0; 8]; grid.cell_count()];
    for (cell, shares) in inside.iter_mut().enumerate() {
        let [_, j, k] = place(grid.cells, cell);
        for (eighth, share) in shares.iter_mut().enumerate() {
            let y = j as f64 + if eighth >> 1 & 1 == 1 { 0.75 } else { 0.25 };
            let z = k as f64 + if eighth >> 2 == 1 { 0.75 } else { 0.25 };
            *share = (7.3 - (y - 4.0).abs() - z).clamp(0.0, 1.0) as f32;
        }
    }
    let mut problem = problem(
        &grid,
        &[
            Condition::Load {
                blocks: block([16.0, 1.0, 0.0], [16.0, 7.0, 3.0]),
                traction: [0.2, 0.0, -0.4],
            },
            Condition::Zone {
                blocks: block([14.0, 0.0, 0.0], [16.0, 8.0, 3.0]),
                zone: Zone::Solid,
            },
        ],
    );
    let spring = |cell, stiffness| FaceSpring {
        cell,
        shape: [1.0 / 64.0; 36],
        stiffness,
    };
    for (cell, _) in inside.iter().enumerate().filter(|(_, s)| s.iter().any(|s| *s > 0.0)) {
        let [i, j, k] = place(grid.cells, cell);
        if i == 0 {
            problem.face_springs.push(spring(cell, [f64::INFINITY, 40.0, 60.0]));
        }
        if (9..13).contains(&i) && !(2..=5).contains(&j) && k == 0 {
            problem.contacts.push(Contact {
                spring: spring(cell, [0.0, 0.0, 30.0]),
                push: [0.0, 0.0, if i < 11 { -1.0 } else { 1.0 }],
            });
        }
    }
    for penalty in [3.0, 2.5] {
        let parameters = Parameters { penalty, ..PARAMETERS };
        compare(&grid, Some(&inside), &problem, parameters, &[1], [false; 3]);
    }
}

/// A mirroring keeps a weight along its plane, and with the loads reversed one across it.
#[test]
fn half_of_a_part_with_weight_agrees_with_the_whole() {
    let grid = grid([12, 8, 6], 1.0);
    let mut inside = vec![[1.0; 8]; grid.cell_count()];
    for (cell, shares) in inside.iter_mut().enumerate() {
        let [i, _, k] = place(grid.cells, cell);
        *shares = if k == 5 && i > 4 { [0.3; 8] } else { *shares };
    }
    for (force, reversed) in [([0.01, 0.0, -0.04], false), ([0.0, 0.04, 0.0], true)] {
        let mut problem = problem(
            &grid,
            &[
                Condition::Fixed {
                    blocks: block([0.0; 3], [0.0, 8.0, 6.0]),
                    components: [true; 3],
                },
                Condition::Zone {
                    blocks: block([10.0, 0.0, 0.0], [12.0, 8.0, 3.0]),
                    zone: Zone::Solid,
                },
            ],
        );
        problem.body_force = vec![force];
        problem.weightless = vec![2, 86];
        let turned = Turn::mirror(1).loads(&grid, &problem);
        assert_eq!(turned, Some(if reversed { Loads::Reversed } else { Loads::Kept }));
        assert_eq!(Turn::mirror(2).loads(&grid, &problem).is_some(), reversed);
        compare(
            &grid,
            Some(&inside),
            &problem,
            PARAMETERS,
            &[1],
            [false, reversed, false],
        );
    }
}

/// Along the axes each of the forces is kept or reversed by another plane, beside a fixed load and a weight, in any unit.
#[test]
fn a_share_with_uncertain_directions_agrees_with_the_whole() {
    for (size, cut) in [(1.0, false), (1e-3, true)] {
        let grid = grid([12, 8, 6], size);
        let mut inside = vec![[1.0; 8]; grid.cell_count()];
        for (cell, shares) in inside.iter_mut().enumerate().filter(|_| cut) {
            let [i, _, k] = place(grid.cells, cell);
            *shares = if i > 4 && (k == 0 || k == 5) { [0.3; 8] } else { *shares };
        }
        let end = |x: [f64; 2]| block([x[0], 0.0, 0.0].map(|x| x * size), [x[1], 8.0, 6.0].map(|x| x * size));
        let on_end = |traction: [f64; 3]| {
            let load = Condition::Load {
                blocks: end([12.0, 12.0]),
                traction: traction.map(|t| t / (size * size)),
            };
            problem(&grid, &[load]).load
        };
        let spread = |x: usize| -> Vec<f64> {
            let all = on_end([1.0 / 48.0, 0.0, 0.0]);
            let of = |node| all[3 * (node + 12 - x)];
            let nodes = (0..grid.node_count()).map(|node| if node % 13 == x { of(node) } else { 0.0 });
            nodes.collect()
        };
        let mut problem = problem(
            &grid,
            &[
                Condition::Fixed {
                    blocks: end([0.0, 0.0]),
                    components: [true; 3],
                },
                Condition::Zone {
                    blocks: end([10.0, 12.0]),
                    zone: Zone::Solid,
                },
            ],
        );
        let turning = |x, force, aim| Turning {
            spread: spread(x),
            force,
            aim,
        };
        problem.turning = vec![
            turning(12, [0.0, 0.0, -2.0], Aim::Any),
            turning(11, [0.0, 0.0, 1.0], Aim::Around { normal: 0, angle: 30.0 }),
        ];
        let parameters = Parameters {
            conservatism: Some(0.7),
            filter_radius: 1.2 * size,
            ..PARAMETERS
        };
        let inside = cut.then_some(&inside);
        let reversed = [false, false, true];
        // First without any fixed force
        for axes in [&[2][..], &[1, 2]] {
            compare(&grid, inside, &problem, parameters, axes, reversed);
        }
        problem.load = on_end([0.0, 0.0, -0.02]);
        problem.body_force = vec![[0.0, 0.0, -0.01 / size.powi(3)]];
        // Its update takes longer until the finished part carries the load.
        let longer = Parameters {
            max_iterations: 24,
            ..parameters
        };
        for axes in [&[1][..], &[2, 1]] {
            compare(&grid, inside, &problem, longer, axes, reversed);
        }
        problem.load = on_end([0.03, 0.0, 0.0]);
        problem.body_force = vec![];
        problem.turning[1].force = [1.0, 0.0, 0.0];
        problem.turning[1].aim = Aim::Around { normal: 2, angle: 50.0 };
        problem.turning[0].force = [3.0, 0.0, 0.0];
        compare(&grid, inside, &problem, parameters, &[1, 2], [false; 3]);
    }
}

/// It has a direct solver of its own.
#[test]
fn a_single_layer_with_uncertain_directions_agrees_as_well() {
    let grid = grid([16, 8, 1], 1.0);
    let held = Condition::Fixed {
        blocks: block([0.0; 3], [0.0, 8.0, 1.0]),
        components: [true; 3],
    };
    for force in [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]] {
        let mut problem = problem(&grid, std::slice::from_ref(&held));
        let spread = (0..grid.node_count()).map(|node| {
            let [i, j, _] = place([17, 9, 2], node);
            if i == 16 && (2..=6).contains(&j) { 0.1 } else { 0.0 }
        });
        problem.turning = vec![Turning {
            spread: spread.collect(),
            force,
            aim: Aim::Around { normal: 2, angle: 40.0 },
        }];
        let parameters = Parameters {
            conservatism: Some(0.5),
            ..PARAMETERS
        };
        compare(&grid, None, &problem, parameters, &[1], [false, force[1] != 0.0, false]);
    }
}

#[test]
fn an_eighth_of_a_box_agrees_with_the_whole() {
    let grid = grid([12, 8, 8], 0.5);
    let ends = |x: f64| block([x, 0.0, 0.0], [x, 4.0, 4.0]);
    let middle = |x: f64| block([x, 1.0, 1.0], [x, 3.0, 3.0]);
    let mut problem = problem(
        &grid,
        &[
            Condition::Load {
                blocks: middle(0.0),
                traction: [-1.0, 0.0, 0.0],
            },
            Condition::Load {
                blocks: middle(6.0),
                traction: [1.0, 0.0, 0.0],
            },
        ],
    );
    // Springs all around, also on the planes
    problem.springs = vec![0.0; problem.load.len()];
    for end in [0.0, 6.0] {
        let held = Condition::Fixed {
            blocks: ends(end),
            components: [true; 3],
        };
        let held = grid.problem(problem.material, &[held]).unwrap().fixed;
        for (spring, held) in problem.springs.iter_mut().zip(held) {
            *spring += if held { 3.0 } else { 0.0 };
        }
    }
    compare(&grid, None, &problem, PARAMETERS, &[0, 1, 2], [false; 3]);
    compare(&grid, None, &problem, PARAMETERS, &[2, 0], [false; 3]);
}

/// A mechanism whose actuator and effector lie on both planes, with the limit of the whole.
#[test]
fn a_quarter_of_a_mechanism_agrees_with_the_whole() {
    let grid = grid([16, 8, 8], 1.0);
    let held = [[0.0, 0.0, 0.0], [0.0, 7.0, 0.0]].map(|min| Block {
        min,
        max: [0.0, min[1] + 1.0, 8.0],
    });
    let middle = |x: f64| block([x, 3.0, 3.0], [x, 5.0, 5.0]);
    let problem = problem(
        &grid,
        &[
            Condition::Fixed {
                blocks: held.to_vec(),
                components: [true; 3],
            },
            Condition::Load {
                blocks: middle(0.0),
                traction: [0.4, 0.0, 0.0],
            },
            Condition::Spring {
                blocks: middle(0.0),
                stiffness: [5.0, 0.0, 0.0],
            },
            Condition::Spring {
                blocks: middle(16.0),
                stiffness: [1.0, 0.0, 0.0],
            },
            Condition::Output {
                blocks: middle(16.0),
                direction: [-1.0, 0.0, 0.0],
            },
        ],
    );
    let parameters = Parameters {
        max_compliance: Some(0.3 * 1.6 * 1.6 / 5.0),
        ..PARAMETERS
    };
    compare(&grid, None, &problem, parameters, &[1, 2], [false; 3]);

    // Averaged over the images where it is not halved
    let chosen = [Turn::mirror(1), Turn::diagonal([1, 2], false)];
    let symmetry = Symmetry::new(&chosen, [false; 3]);
    let mut job = Optimization::on_symmetric_grid(&grid, None, problem, &symmetry, parameters, None).unwrap();
    with(2, |cx| while job.step(cx).unwrap() == Status::Running {});
    let design = &job.state().design;
    for (cell, x) in design.iter().enumerate() {
        let [i, j, k] = place(grid.cells, cell);
        assert_eq!(*x, design[number(grid.cells, [i, 7 - j, k])]);
        assert_eq!(*x, design[number(grid.cells, [i, k, j])]);
    }
}

/// The part of the first test with a load across it, and a mechanism whose actuator and effector move across a plane.
#[test]
fn a_half_agrees_with_the_whole_where_the_loads_are_reversed() {
    let grid = grid([16, 8, 6], 1.0);
    let mut inside = vec![[1.0; 8]; grid.cell_count()];
    for (cell, shares) in inside.iter_mut().enumerate() {
        let [_, j, k] = place(grid.cells, cell);
        *shares = [(7.3 - (j as f32 + 0.5 - 4.0).abs() - k as f32).clamp(0.0, 1.0); 8];
    }
    let base = |conditions: &[Condition]| {
        let mut problem = problem(&grid, conditions);
        for (cell, _) in inside.iter().enumerate().filter(|(_, s)| s[0] > 0.0) {
            if place(grid.cells, cell)[0] == 0 {
                problem.face_springs.push(FaceSpring {
                    cell,
                    shape: [1.0 / 64.0; 36],
                    stiffness: [f64::INFINITY, 40.0, 60.0],
                });
            }
        }
        problem
    };
    let across = Condition::Load {
        blocks: block([16.0, 1.0, 0.0], [16.0, 7.0, 3.0]),
        traction: [0.0, 0.4, 0.0],
    };
    let part = base(std::slice::from_ref(&across));
    compare(&grid, Some(&inside), &part, PARAMETERS, &[1], [false, true, false]);

    let middle = || block([6.0, 3.0, 0.0], [10.0, 5.0, 0.0]);
    let end = || block([16.0, 3.0, 0.0], [16.0, 5.0, 2.0]);
    let spring = |blocks| Condition::Spring {
        blocks,
        stiffness: [0.0, 1.0, 0.0],
    };
    let output = Condition::Output {
        blocks: end(),
        direction: [0.0, -1.0, 0.0],
    };
    let input = Condition::Load {
        blocks: middle(),
        traction: [0.0, 0.4, 0.0],
    };
    let mechanism = base(&[input, output, spring(middle()), spring(end())]);
    let parameters = Parameters {
        max_compliance: Some(0.5),
        ..PARAMETERS
    };
    compare(&grid, Some(&inside), &mechanism, parameters, &[1], [false, true, false]);
}

/// One axis with the same loads on both sides and one with reversed ones, whatever the unit and the mesh
#[test]
fn a_quarter_agrees_with_the_whole_where_the_loads_are_reversed_across_one_plane() {
    for (n, size) in [(1, 1.0), (1, 1e-3), (2, 0.5)] {
        let grid = grid([8 * n, 4 * n, 4 * n], size);
        let at = |p: [f64; 3]| p.map(|x| x * n as f64 * size);
        let load = Condition::Load {
            blocks: block(at([8.0, 1.0, 0.0]), at([8.0, 3.0, 4.0])),
            traction: [0.0, 0.0, -1.0],
        };
        let held = Condition::Fixed {
            blocks: block([0.0; 3], at([0.0, 4.0, 4.0])),
            components: [true; 3],
        };
        let parameters = Parameters {
            filter_radius: 1.2 * n as f64 * size,
            volume_fraction: 0.6,
            ..PARAMETERS
        };
        let problem = problem(&grid, &[load, held]);
        compare(&grid, None, &problem, parameters, &[1, 2], [false, false, true]);
    }
}

/// The load pulls to one side and a zone lies on one side only; still all densities fall onto each other.
#[test]
fn a_design_is_symmetric_whatever_the_loads_are() {
    let design = |size: f64, halved: bool, chosen: &[Turn]| {
        let grid = grid([8, 8, 6], size);
        let load = Condition::Load {
            blocks: block(
                [2.0 * size, 2.0 * size, 6.0 * size],
                [6.0 * size, 6.0 * size, 6.0 * size],
            ),
            traction: [0.7, 0.0, 0.3],
        };
        let base = Condition::Fixed {
            blocks: block([0.0; 3], [8.0 * size, 8.0 * size, 0.0]),
            components: [true; 3],
        };
        let zone = Condition::Zone {
            blocks: block([0.0, 6.0 * size, 2.0 * size], [2.0 * size, 7.0 * size, 3.0 * size]),
            zone: Zone::Solid,
        };
        let problem = problem(&grid, &[load, base, zone]);
        let symmetry = Symmetry::new(chosen, [false, halved, false]);
        let parameters = Parameters {
            filter_radius: 1.2 * size,
            ..PARAMETERS
        };
        let mut job = Optimization::on_symmetric_grid(&grid, None, problem, &symmetry, parameters, None).unwrap();
        with(2, |cx| while job.step(cx).unwrap() == Status::Running {});
        assert!((job.last().unwrap().volume - 0.4).abs() < 0.02);
        (job.state().design.clone(), job.last().unwrap().compliance)
    };
    let all = |chosen: &[Turn], image: fn([usize; 3]) -> [usize; 3]| {
        let (design, _) = design(1.0, false, chosen);
        let at = |cell| design[number([8, 8, 6], cell)];
        for (cell, x) in design.iter().enumerate() {
            assert_eq!(*x, at(image(place([8, 8, 6], cell))));
        }
        // The solid zone is on every side.
        assert!(at(image([1, 6, 2])) >= 0.99);
        design
    };
    all(&[Turn::mirror(0)], |[i, j, k]| [7 - i, j, k]);
    all(&[Turn::diagonal([0, 1], false)], |[i, j, k]| [j, i, k]);
    all(&[Turn::diagonal([0, 1], true)], |[i, j, k]| [7 - j, 7 - i, k]);
    let turned = all(&[Turn::quarter(2)], |[i, j, k]| [7 - j, i, k]);
    let whole = |cell| turned[number([8, 8, 6], cell)];
    // A quarter turn alone does not mirror.
    assert!((0..turned.len()).any(|c| {
        let [i, j, k] = place([8, 8, 6], c);
        whole([i, j, k]) != whole([7 - i, j, k])
    }));

    // The load is symmetric about y alone: half of the grid gives the same design with all eight images.
    let chosen = [Turn::quarter(2), Turn::mirror(1)];
    let ((whole, a), (half, b), (large, c)) = (
        design(1.0, false, &chosen),
        design(1.0, true, &chosen),
        design(8.0, true, &chosen),
    );
    assert!((a / b - 1.0).abs() < 1e-6);
    let at = |i, j, k| number([8, 4, 6], [i, j, k]);
    for (cell, x) in half.iter().enumerate() {
        let [i, j, k] = place([8, 4, 6], cell);
        assert!((x - whole[number([8, 8, 6], [i, j, k])]).abs() < 1e-5);
        assert!((x - large[cell]).abs() < 1e-5);
        assert_eq!(*x, half[at(7 - i, j, k)]);
        assert!(i > 3 || *x == half[at(j, i, k)]);
    }
    // The load grows with the area of its side, the stiffness with the length.
    assert!((c / b / 8f64.powi(3) - 1.0).abs() < 1e-6);
}

#[test]
fn a_grid_without_a_plane_in_the_middle_is_not_halved() {
    let grid = grid([4, 3, 2], 1.0);
    let problem = problem(
        &grid,
        &[
            Condition::Fixed {
                blocks: block([0.0; 3], [0.0, 3.0, 2.0]),
                components: [true; 3],
            },
            Condition::Load {
                blocks: block([4.0, 0.0, 0.0], [4.0, 3.0, 2.0]),
                traction: [1.0, 0.0, 0.0],
            },
        ],
    );
    let start = |symmetry| Optimization::on_symmetric_grid(&grid, None, problem.clone(), &symmetry, PARAMETERS, None);
    let refused = |symmetry| matches!(start(symmetry), Err(JobError::BadInput(_)));
    assert!(refused(Symmetry::new(&[Turn::mirror(1)], [false, true, false])));
    assert!(!refused(Symmetry::new(&[Turn::mirror(1)], [false; 3])));
    assert!(refused(Symmetry::new(&[Turn::diagonal([0, 1], false)], [false; 3])));
}
