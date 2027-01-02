//! The part that is as light as possible while it moves no farther than allowed.

use std::f64::consts::PI;
use topo_core::discretization::{CellKind, Grid, Mesh};
use topo_core::job::{CancelWord, Context, Job, JobError, Status};
use topo_core::opt::{Iteration, Kept, Optimization, State};
use topo_core::pool::NativePool;
use topo_core::problem::{Aim, Block, Condition, Material, Parameters, Problem, Turning};
use topo_core::symmetry::{Symmetry, Turn};

const PARAMETERS: Parameters = Parameters {
    volume_fraction: 1.0,
    penalty: 3.0,
    epsilon: 1e-6,
    filter_radius: 0.1,
    move_limit: 0.04,
    beta_interval: 25,
    beta_max: 128.0,
    max_iterations: 200,
    tolerance: 1e-9,
    max_compliance: None,
    max_displacement: Some(MOST),
    max_stress: None,
    least_frequency: None,
    conservatism: None,
    bending_modes: false,
    solver_tolerance: None,
};

/// The full beam moves about half as far.
const MOST: f64 = 0.018;

fn with<T>(threads: usize, run: impl FnOnce(&Context<'_>) -> T) -> T {
    let (pool, cancel) = (NativePool::new(threads).unwrap(), CancelWord::new());
    run(&Context {
        pool: &pool,
        cancel: &cancel,
        id: 1,
    })
}

/// A plane cantilever of 2 by 1 `unit`, `n` cells high, with a load in the middle of its end.
fn beam(n: usize, unit: f64, force: f64) -> (Grid, Problem) {
    beam_of(n, 1, unit, force)
}

/// The same with so many `layers` of cells
fn beam_of(n: usize, layers: usize, unit: f64, force: f64) -> (Grid, Problem) {
    let h = unit / n as f64;
    let grid = Grid {
        cells: [2 * n, n, layers],
        size: [h, h, unit / layers as f64],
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
            blocks: block([0.0; 3], [2.0, 1.0, 1.0]),
            components: [false, false, true],
        },
        Condition::Load {
            blocks: block([2.0, 0.375, 0.0], [2.0, 0.625, 1.0]),
            traction: [0.0, -force, 0.0],
        },
    ];
    let material = Material {
        young: 1000.0 * force,
        poisson: 0.3,
    };
    (grid, grid.problem(material, &conditions).unwrap())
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

/// In the finished part
fn farthest(job: &mut Optimization, cx: &Context<'_>) -> f64 {
    let solid = job.solid(cx, 0.5, 0).unwrap().unwrap();
    let moved = solid.displacement.chunks(3).zip(&solid.density);
    let moved = moved.filter(|(_, density)| **density >= 0.5);
    moved
        .map(|(u, _)| u.iter().map(|x| x * x).sum::<f64>().sqrt())
        .fold(0.0, f64::max)
}

/// As light as the stiffest part that moves as far, with any unit, force and size of the cells.
#[test]
fn the_limit_is_met_with_no_more_material_than_the_stiffest_part_needs() {
    let run = |n: usize, unit: f64, force: f64| {
        with(4, |cx| {
            let (grid, problem) = beam(n, unit, force);
            let parameters = Parameters {
                filter_radius: unit * PARAMETERS.filter_radius,
                max_displacement: Some(unit * MOST),
                ..PARAMETERS
            };
            let mut job = Optimization::on_grid(&grid, problem, parameters, None).unwrap();
            let rows = go(&mut job, cx);
            let last = rows[rows.len() - 1];
            let moves = farthest(&mut job, cx) / unit;
            assert!((last.displacement.unwrap() / unit / moves - 1.0).abs() < 1e-4);
            ([rows[29].volume, last.volume], moves / MOST)
        })
    };
    let ([early, volume], share) = run(16, 1.0, 1.0);
    assert!((0.97..1.03).contains(&share), "{share}");
    for (other, unit, force, near) in [(16, 1e-3, 1.0, 1e-6), (16, 1e3, 1e4, 1e-6), (32, 1.0, 1.0, 0.03)] {
        let ([e, v], s) = run(other, unit, force);
        assert!((e / early - 1.0).abs() < near, "{other} {unit} {force}: {e} {early}");
        // Rounding decides about single struts later on.
        assert!((v / volume - 1.0).abs() < 0.05, "{other} {unit} {force}: {v} {volume}");
        assert!((0.97..1.03).contains(&s), "{other} {unit} {force}: {s}");
    }
    with(4, |cx| {
        let (grid, problem) = beam(16, 1.0, 1.0);
        let parameters = Parameters {
            volume_fraction: volume,
            max_displacement: None,
            ..PARAMETERS
        };
        let mut stiffest = Optimization::on_grid(&grid, problem, parameters, None).unwrap();
        go(&mut stiffest, cx);
        let least = farthest(&mut stiffest, cx) / MOST;
        assert!(least > 0.95 * share, "{least} {share}");
    });
}

/// Whatever the tolerance: the finished part of a gray design says nothing.
#[test]
fn a_run_ends_with_a_part_that_was_looked_at() {
    with(4, |cx| {
        for (beta_max, sharp) in [(32.0, 8.0), (2.0, 2.0)] {
            let (grid, problem) = beam(16, 1.0, 1.0);
            let parameters = Parameters {
                beta_max,
                tolerance: 1.0,
                ..PARAMETERS
            };
            let mut job = Optimization::on_grid(&grid, problem, parameters, None).unwrap();
            let last = *go(&mut job, cx).last().unwrap();
            assert!(
                job.converged() && last.beta == sharp && last.displacement.is_some(),
                "{last:?}"
            );
        }
    });
}

/// The finished part is solid where the load acts, and there denser than all the rest.
#[test]
fn a_part_that_is_gray_everywhere_counts_as_a_whole() {
    let run = |to_the_middle: usize, parameters: Parameters| {
        with(4, |cx| {
            let (grid, mut problem) = beam(16, 1.0, 1.0);
            problem.load.rotate_left(3 * to_the_middle);
            let mut job = Optimization::on_grid(&grid, problem, parameters, None).unwrap();
            let last = *go(&mut job, cx).last().unwrap();
            let most = job.physical().iter().fold(0.0, |most: f64, x| most.max(*x));
            let solid = job.solid(cx, 0.5 * most, 0).unwrap().unwrap();
            assert!(most < 0.4 && solid.density.contains(&1.0), "{most}");
            let moved = solid.displacement.chunks(3);
            let moved = moved.map(|u| u.iter().map(|x| x * x).sum::<f64>().sqrt()).collect();
            let (has, found) = match last.stress {
                Some(has) => (has, solid.stress),
                None => (last.displacement.unwrap(), moved),
            };
            let there = found.iter().zip(&solid.density).filter(|(_, rho)| **rho >= 0.5 * most);
            let highest = there.fold(0.0, |highest: f64, (x, _)| highest.max(*x));
            assert!((has / highest - 1.0).abs() < 1e-5, "{has} {highest}");
        });
    };
    let parameters = Parameters {
        filter_radius: 0.3,
        beta_interval: 3,
        max_iterations: 12,
        max_displacement: None,
        max_stress: Some(45.0),
        ..PARAMETERS
    };
    run(16, parameters);
    // The end moves farther than the place of the load.
    let parameters = Parameters {
        filter_radius: 0.05,
        beta_interval: 1,
        max_iterations: 8,
        max_displacement: Some(0.5 * MOST),
        ..PARAMETERS
    };
    run(16, parameters);
}

/// A beam as in `beam`, with the limit and the radius in its units, which keeps its best design
fn keeping(
    [n, most]: [usize; 2],
    unit: f64,
    force: f64,
    from: Option<(State, Option<Kept>)>,
) -> Result<Optimization, JobError> {
    let (grid, problem) = beam(n, unit, force);
    let parameters = Parameters {
        filter_radius: unit * PARAMETERS.filter_radius,
        max_displacement: Some(unit * MOST),
        max_iterations: most,
        ..PARAMETERS
    };
    let (from, kept) = from.unzip();
    let mut job = Optimization::on_grid(&grid, problem, parameters, from)?;
    job.keep_best(kept.flatten())?;
    Ok(job)
}

/// The lightest with the largest β among those from β = 8 on whose finished part meets the limit
fn best(rows: &[Iteration], most: f64) -> Iteration {
    let meets = |row: &&Iteration| row.beta >= 8.0 && row.displacement.is_some_and(|moves| moves <= most);
    let order = |a: &&Iteration, b: &&Iteration| a.beta.total_cmp(&b.beta).then(b.volume.total_cmp(&a.volume));
    *rows.iter().filter(meets).max_by(order).unwrap()
}

#[test]
fn the_best_design_is_kept_and_the_run_stays_the_same() {
    let run = |n: usize, unit: f64, force: f64, threads: usize| {
        with(threads, |cx| {
            let mut job = keeping([n, 200], unit, force, None).unwrap();
            let rows = go(&mut job, cx);
            let physical = job.physical().to_vec();
            let found = job.show_kept().unwrap();
            assert_eq!(found, best(&rows, unit * MOST));
            assert!(physical != job.physical() && job.kept().unwrap().physical == job.physical());
            let moves = farthest(&mut job, cx);
            assert!(
                (moves / found.displacement.unwrap() - 1.0).abs() < 1e-6,
                "{moves} {found:?}"
            );
            (job, rows, found)
        })
    };
    let (mut job, rows, found) = run(16, 1.0, 1.0, 4);
    assert!(rows[199].displacement.unwrap() > MOST);
    for (n, unit, force, near) in [(16, 1e-3, 1.0, 1e-5), (16, 1e3, 1e4, 1e-5), (32, 1.0, 1.0, 0.03)] {
        let (_, _, other) = run(n, unit, force, 2);
        assert!(
            (other.volume / found.volume - 1.0).abs() < near,
            "{n} {unit} {force}: {other:?} {found:?}"
        );
        assert!(
            n != 16 || other.number == found.number,
            "{unit} {force}: {other:?} {found:?}"
        );
    }
    let (other, same, _) = run(16, 1.0, 1.0, 1);
    assert!(same == rows && other.kept() == job.kept());
    with(4, |cx| {
        // Having shown the best design changes nothing for the iterations after it.
        job.set_max_iterations(210);
        let on = go(&mut job, cx);
        let (grid, problem) = beam(16, 1.0, 1.0);
        let parameters = Parameters {
            max_iterations: 210,
            ..PARAMETERS
        };
        let mut plain = Optimization::on_grid(&grid, problem, parameters, None).unwrap();
        let all = go(&mut plain, cx);
        assert!(all[..200] == rows && all[200..] == on[on.len() - 10..]);
        assert!(plain.state() == job.state() && plain.kept().is_none() && plain.show_kept().is_none());
        assert_eq!(job.kept().unwrap().iteration, best(&all, MOST));
    });
}

#[test]
fn a_saved_run_goes_on_with_its_best_design() {
    with(4, |cx| {
        let run = |most, from| {
            let mut job = keeping([16, most], 1.0, 1.0, from).unwrap();
            go(&mut job, cx);
            (job.state().clone(), job.kept().cloned())
        };
        let (state, kept) = run(197, None);
        let kept = kept.unwrap();
        assert_eq!(kept.iteration.number, 195);
        // None of the three iterations left is better.
        assert_eq!(
            run(200, Some((state.clone(), Some(kept.clone())))).1,
            Some(kept.clone())
        );
        // Without an iteration the saved design, which is the next one, is not taken for the best.
        let (state_then, kept_then) = run(195, None);
        let mut ended = keeping([16, 195], 1.0, 1.0, Some((state_then, kept_then.clone()))).unwrap();
        assert!(go(&mut ended, cx).is_empty() && ended.physical() != kept.physical);
        assert!(ended.show_kept().is_none() && ended.physical() == kept.physical && kept_then.as_ref() == Some(&kept));
        let forgotten = run(200, Some((state.clone(), None))).1;
        assert!(forgotten.is_none(), "{:?}", forgotten.map(|k| k.iteration));
        // The one of a looser limit is none.
        let mut far = kept.clone();
        far.iteration.displacement = Some(1.001 * MOST);
        assert_eq!(run(200, Some((state.clone(), Some(far)))).1, None);
        let refused = |change: &dyn Fn(&mut Kept)| {
            let mut kept = kept.clone();
            change(&mut kept);
            keeping([16, 200], 1.0, 1.0, Some((state.clone(), Some(kept))))
                .err()
                .unwrap()
                .to_string()
        };
        let changes: [&dyn Fn(&mut Kept); 4] = [
            &|kept| kept.physical.truncate(9),
            &|kept| kept.physical[3] = f64::NAN,
            &|kept| kept.contact.push(true),
            &|kept| kept.iteration.number = 198,
        ];
        for change in changes {
            assert!(
                refused(change).contains("does not fit this problem"),
                "{}",
                refused(change)
            );
        }
    });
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
                max_iterations: 90,
                ..PARAMETERS
            };
            let job = Optimization::on_symmetric_grid(&grid, None, problem.clone(), &symmetry, parameters, None);
            go(&mut job.unwrap(), cx)
        })
    };
    let half = run(true, 1);
    assert_eq!(half, run(true, 3));
    let whole = run(false, 3);
    // Where both halves are computed, the derivatives are averaged.
    with(2, |cx| {
        let symmetry = Symmetry::new(&[Turn::mirror(1)], [false; 3]);
        let parameters = Parameters {
            max_iterations: 40,
            ..PARAMETERS
        };
        let job = Optimization::on_symmetric_grid(&grid, None, problem.clone(), &symmetry, parameters, None);
        let mut job = job.unwrap();
        go(&mut job, cx);
        let rows = job.state().design.chunks(32);
        assert!(rows.clone().zip(rows.rev()).all(|(a, b)| a == b));
    });
    assert_eq!(half.len(), 90);
    for (a, b) in half.iter().zip(&whole) {
        let far = (a.displacement.unwrap() / b.displacement.unwrap() - 1.0).abs();
        assert!(far < 1e-4 && (a.volume - b.volume).abs() < 1e-5, "{a:?} {b:?}");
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
        let whole = run(None, 90);
        // Without an iteration there is nothing to go on from.
        let unstarted = State {
            design: vec![0.5; whole.design.len()],
            iterations: 0,
            beta: 1.0,
            contact: vec![],
            asymptotes: vec![],
            finished: vec![],
        };
        assert_eq!(run(Some(unstarted), 90), whole);
        assert!(whole.finished[0] != 1.0, "{:?}", whole.finished);
        for at in [5, 85] {
            let rest = run(Some(run(None, at)), 90);
            let far = rest.design.iter().zip(&whole.design).map(|(a, b)| (a - b).abs());
            let far = far.fold((rest.finished[0] - whole.finished[0]).abs(), f64::max);
            assert!(far < 1e-4, "from {at}: {far}");
        }
    });
}

/// A ring held at its lowest side and pushed down at its top
#[test]
fn a_free_mesh_keeps_the_limit() {
    let (around, out) = (48, 6);
    let mut mesh = Mesh::default();
    let number = |i: usize, j: usize, k: usize| (i % around + around * (j + (out + 1) * k)) as u32;
    for n in 0..2 * around * (out + 1) {
        let [angle, j, k] = [n % around, n / around % (out + 1), n / around / (out + 1)];
        let (s, c) = (2.0 * PI * angle as f64 / around as f64).sin_cos();
        let r = 1.0 + j as f64 / out as f64;
        mesh.points.push([r * c, r * s, 0.2 * k as f64]);
    }
    for n in 0..around * out {
        let (i, j) = (n % around, n / around);
        mesh.kinds.push(CellKind::Hexahedron);
        for k in [0, 1] {
            mesh.nodes.extend([
                number(i, j, k),
                number(i, j + 1, k),
                number(i + 1, j + 1, k),
                number(i + 1, j, k),
            ]);
        }
    }
    let material = Material {
        young: 1000.0,
        poisson: 0.3,
    };
    let mut problem = Problem::new(material, mesh.kinds.len(), mesh.points.len()).unwrap();
    for (node, [_, y, _]) in mesh.points.iter().enumerate() {
        problem.fixed[3 * node + 2] = true;
        if *y < -1.8 {
            problem.fixed[3 * node..3 * node + 2].fill(true);
        }
        if *y > 1.9 {
            problem.load[3 * node + 1] = -0.1;
        }
    }
    with(4, |cx| {
        let full = Parameters {
            max_iterations: 1,
            max_displacement: None,
            ..PARAMETERS
        };
        let mut job = Optimization::on_mesh(&mesh, problem.clone(), full, None).unwrap();
        go(&mut job, cx);
        let most = 3.0 * farthest(&mut job, cx);
        let parameters = Parameters {
            filter_radius: 0.15,
            max_displacement: Some(most),
            ..PARAMETERS
        };
        let mut job = Optimization::on_mesh(&mesh, problem.clone(), parameters, None).unwrap();
        let last = *go(&mut job, cx).last().unwrap();
        let share = farthest(&mut job, cx) / most;
        assert!((0.9..1.03).contains(&share) && last.volume < 0.7, "{share} {last:?}");
        let parameters = Parameters {
            filter_radius: 0.05,
            max_iterations: 90,
            ..parameters
        };
        let mut job = Optimization::on_mesh(&mesh, problem.clone(), parameters, None).unwrap();
        job.keep_best(None).unwrap();
        go(&mut job, cx);
        let kept = job.kept().unwrap();
        // The filter of a mesh leaves this range, and the design goes on all the same.
        assert!(
            !kept.physical.iter().all(|x| (0.0..=1.0).contains(x)),
            "{:?}",
            kept.iteration
        );
        let from = Some(job.state().clone());
        let mut on = Optimization::on_mesh(&mesh, problem, parameters, from).unwrap();
        on.keep_best(Some(kept.clone())).unwrap();
        assert_eq!(on.kept(), job.kept());
    });
}

/// The solution for the derivative of the displacement as well: the iteration counts the one with the most steps.
#[test]
fn a_larger_tolerance_of_the_solver_saves_steps_and_hardly_changes_the_part() {
    with(4, |cx| {
        let run = |solver_tolerance| {
            let (grid, problem) = beam_of(16, 8, 1.0, 1.0);
            let parameters = Parameters {
                solver_tolerance,
                beta_interval: 10,
                max_iterations: 60,
                ..PARAMETERS
            };
            let mut job = Optimization::on_grid(&grid, problem, parameters, None).unwrap();
            let rows = go(&mut job, cx);
            let steps: usize = rows.iter().map(|row| row.solver_iterations).sum();
            (steps, rows[rows.len() - 1].volume, farthest(&mut job, cx))
        };
        let ((many, exact, far), (few, volume, moved)) = (run(None), run(Some(1e-6)));
        assert!(10 * few < 9 * many, "{few} {many}");
        assert!((volume / exact - 1.0).abs() < 1e-3, "{volume} {exact}");
        assert!((moved / far - 1.0).abs() < 1e-3, "{moved} {far}");
    });
}

#[test]
fn what_cannot_be_is_refused() {
    let refusal = |most: f64, change: &dyn Fn(&mut Problem, &mut Parameters)| {
        let (grid, mut problem) = beam(8, 1.0, 1.0);
        let mut parameters = Parameters {
            max_displacement: Some(most),
            ..PARAMETERS
        };
        change(&mut problem, &mut parameters);
        let step = |mut job: Optimization| with(2, |cx| job.step(cx));
        let refused: Result<_, JobError> = Optimization::on_grid(&grid, problem, parameters, None).and_then(step);
        refused.err().map_or(String::new(), |e| e.to_string())
    };
    let says = |text: &str, words: &str| assert!(text.contains(words), "{text}");
    assert_eq!(refusal(MOST, &|_, _| ()), "");
    says(&refusal(1e-4, &|_, _| ()), "times as far as allowed");
    says(&refusal(0.0, &|_, _| ()), "limit of the displacement");
    let mechanism = |problem: &mut Problem, parameters: &mut Parameters| {
        problem.output = problem.load.clone();
        parameters.max_compliance = Some(1.0);
    };
    says(&refusal(MOST, &mechanism), "a mechanism has to move");
    let turning = |problem: &mut Problem, parameters: &mut Parameters| {
        let spread = problem.load.chunks(3).map(|f| f[1].abs()).collect();
        problem.turning = vec![Turning {
            spread,
            force: [0.0, 1.0, 0.0],
            aim: Aim::Any,
        }];
        parameters.conservatism = Some(1.0);
    };
    says(&refusal(MOST, &turning), "uncertain direction");
    // Both limits together might leave no part at all.
    let half = |_: &mut Problem, parameters: &mut Parameters| parameters.volume_fraction = 0.5;
    says(&refusal(MOST, &half), "has to be 1");
}
