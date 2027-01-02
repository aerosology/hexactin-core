//! The whole optimization: independent of threads and units, resumable, cancellable. `topo-cli` compares it with the
//! Python version.

use std::time::{Duration, Instant};
use topo_core::discretization::Grid;
use topo_core::job::{CancelWord, Context, Job, JobError, Status};
use topo_core::opt::{Optimization, State};
use topo_core::pool::NativePool;
use topo_core::problem::{Aim, Block, Condition, FaceSpring, Material, Parameters, Turning, Zone};

/// A cantilever of 16 × 8 × 6 cells with a solid plate under the load and a hole, in any units.
#[derive(Clone)]
struct Case {
    part: Part,
    length: f64,
    young: f64,
    traction: f64,
    refine: usize,
    parameters: Parameters,
}

#[derive(Clone, Copy, PartialEq)]
enum Part {
    Box,
    /// The top is cut off along a slope, and springs on the nodes hold the part.
    Cut,
    /// The same part, held by springs over a face that crosses the cells.
    OnFace,
    /// The box is held at the corners of one end and pushed between them, and the middle of the other end is to come back.
    Mechanism,
    /// The box with its fixed load, a force of any direction on the side at the end and one on the top that turns.
    Turning,
}

fn across_x(area: f64) -> [f64; 36] {
    let along = |c: usize| if c & 1 == 1 { 0.3 } else { 0.7 };
    let pairs = (0..8).flat_map(|i| (i..8).map(move |j| (i, j)));
    let mut shape = [0.0; 36];
    for (entry, (i, j)) in shape.iter_mut().zip(pairs) {
        let across = |bit: usize| if i & bit == j & bit { 1.0 / 3.0 } else { 1.0 / 6.0 };
        *entry = area * along(i) * along(j) * across(2) * across(4);
    }
    shape
}

impl Case {
    fn new() -> Self {
        Self {
            part: Part::Box,
            length: 1.0,
            young: 100.0,
            traction: -0.4,
            refine: 1,
            parameters: Parameters {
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
            },
        }
    }

    fn all() -> [Self; 5] {
        [Part::Box, Part::Cut, Part::OnFace, Part::Mechanism, Part::Turning].map(|part| Self { part, ..Self::new() })
    }

    fn start(&self, from: Option<State>) -> Optimization {
        let scaled = |x: [f64; 3]| x.map(|x| x * self.length);
        let blocks = |min, max| {
            vec![Block {
                min: scaled(min),
                max: scaled(max),
            }]
        };
        let grid = Grid {
            cells: [16, 8, 6].map(|n| n * self.refine),
            size: [self.length / self.refine as f64; 3],
            origin: [0.0; 3],
        };
        let material = Material {
            young: self.young,
            poisson: 0.25,
        };
        let at_end = blocks([16.0, 3.0, 2.0], [16.0, 5.0, 4.0]);
        let mut parameters = self.parameters;
        parameters.filter_radius *= self.length;
        let mut conditions = if self.part == Part::Mechanism {
            let stiffness = 0.05 * self.young * self.length;
            let force = 4.0 * self.traction * self.length.powi(2);
            parameters.max_compliance = Some(0.3 * force * force / stiffness);
            let at_start = blocks([0.0, 3.0, 2.0], [0.0, 5.0, 4.0]);
            let mut held = blocks([0.0; 3], [0.0, 1.0, 6.0]);
            held.extend(blocks([0.0, 7.0, 0.0], [0.0, 8.0, 6.0]));
            vec![
                Condition::Fixed {
                    blocks: held,
                    components: [true; 3],
                },
                Condition::Load {
                    blocks: at_start.clone(),
                    traction: [-self.traction, 0.0, 0.0],
                },
                Condition::Spring {
                    blocks: at_start,
                    stiffness: [stiffness, 0.0, 0.0],
                },
                Condition::Spring {
                    blocks: at_end.clone(),
                    stiffness: [0.2 * stiffness, 0.0, 0.0],
                },
                Condition::Output {
                    blocks: at_end,
                    direction: [-1.0, 0.0, 0.0],
                },
            ]
        } else {
            vec![
                Condition::Fixed {
                    blocks: blocks([0.0; 3], [0.0, 8.0, 6.0]),
                    components: [true; 3],
                },
                Condition::Load {
                    blocks: at_end,
                    traction: [0.0, self.traction, 0.0],
                },
            ]
        };
        conditions.extend([
            Condition::Zone {
                blocks: blocks([14.0, 2.0, 1.0], [16.0, 6.0, 5.0]),
                zone: Zone::Solid,
            },
            Condition::Zone {
                blocks: blocks([6.0, 2.0, 0.0], [9.0, 5.0, 6.0]),
                zone: Zone::Void,
            },
        ]);
        let mut problem = grid.problem(material, &conditions).unwrap();
        if self.part == Part::Turning {
            parameters.conservatism = Some(0.7);
            let size = self.traction * self.length.powi(2);
            let on = |blocks, force, aim| {
                let push = Condition::Load {
                    blocks,
                    traction: [1.0, 0.0, 0.0],
                };
                let load = grid.problem(material, &[push]).unwrap().load;
                let area: f64 = load.iter().sum();
                Turning {
                    spread: load.iter().step_by(3).map(|x| x / area).collect(),
                    force,
                    aim,
                }
            };
            let [end, top] = [
                blocks([16.0, 0.0, 0.0], [16.0, 8.0, 3.0]),
                blocks([10.0, 8.0, 0.0], [13.0, 8.0, 6.0]),
            ];
            let around = Aim::Around { normal: 2, angle: 50.0 };
            problem.turning = vec![
                on(end, [0.0, 0.0, 2.0 * size], Aim::Any),
                on(top, [0.5 * size, 2.0 * size, 0.0], around),
            ];
        }
        if matches!(self.part, Part::Box | Part::Mechanism | Part::Turning) {
            return Optimization::on_grid(&grid, problem, parameters, from).unwrap();
        }
        let [nx, ny, _] = grid.cells;
        if self.part == Part::Cut {
            let stiffness = 0.3 * self.young * self.length / self.refine.pow(2) as f64;
            problem.springs = problem.fixed.iter().map(|f| if *f { stiffness } else { 0.0 }).collect();
        } else {
            let spring = |cell| FaceSpring {
                cell,
                shape: across_x(grid.size[1] * grid.size[2]),
                stiffness: [f64::INFINITY, 0.3 * self.young / self.length, f64::INFINITY],
            };
            problem.face_springs = (0..grid.cell_count()).step_by(nx).map(spring).collect();
        }
        problem.fixed.fill(false);
        let inside: Vec<[f32; 8]> = (0..grid.cell_count())
            .map(|cell| {
                std::array::from_fn(|q| {
                    // Middle of the eighth, in the lengths of the coarsest grid
                    let middle = |i: usize, bit: usize| (i as f64 + 0.25 + 0.5 * bit as f64) / self.refine as f64;
                    let (x, y) = (middle(cell % nx, q & 1), middle(cell / nx % ny, q >> 1 & 1));
                    let below = (7.7 - 0.15 * x - y) * 2.0 * self.refine as f64;
                    (0.5 + below).clamp(0.0, 1.0) as f32
                })
            })
            .collect();
        Optimization::on_cut_grid(&grid, &inside, problem, parameters, from).unwrap()
    }
}

fn finish(job: &mut Optimization, threads: usize) {
    let (pool, cancel) = (NativePool::new(threads).unwrap(), CancelWord::new());
    let cx = Context {
        pool: &pool,
        cancel: &cancel,
        id: 1,
    };
    while job.step(&cx).unwrap() == Status::Running {}
}

fn run(case: &Case, threads: usize) -> Optimization {
    let mut job = case.start(None);
    finish(&mut job, threads);
    job
}

fn largest_difference(a: &[f64], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len());
    assert!(a.iter().chain(b).all(|x| x.is_finite()));
    a.iter().zip(b).fold(0.0, |most, (a, b)| most.max((a - b).abs()))
}

#[test]
fn the_number_of_threads_changes_nothing() {
    for case in Case::all() {
        let one = run(&case, 1);
        for threads in [2, 8] {
            let other = run(&case, threads);
            assert_eq!(other.state(), one.state());
            assert_eq!(other.physical(), one.physical());
            assert_eq!(other.last(), one.last());
        }
    }
}

/// The Python version missed the volume when units changed.
#[test]
fn units_change_nothing() {
    let compliance = |job: &Optimization| job.last().unwrap().compliance;
    for start in Case::all() {
        let one = run(&start, 4);
        for (length, young, load) in [(1.0, 1.0, 1e6), (1.0, 1e-6, 1.0), (1e3, 1.0, 1.0), (1e-3, 2.1e9, 1e3)] {
            let mut case = start.clone();
            case.length *= length;
            case.young *= young;
            case.traction *= load;
            let other = run(&case, 4);
            let difference = largest_difference(&other.state().design, &one.state().design);
            assert!(difference < 1e-5, "{length} {young} {load}: {difference}");
            // Traction² · volume / E
            let expected = compliance(&one) * load * load * length.powi(3) / young;
            assert!((compliance(&other) / expected - 1.0).abs() < 1e-6);
            assert!((other.last().unwrap().volume - one.last().unwrap().volume).abs() < 1e-6);
        }
    }
}

/// A rod between the springs of both ends: with F at one end and stiffnesses a, b and k of the rod, k b / (k + b) = s
/// resists the actuator, which moves by F / (a + s), and the other end by s / b of that.
#[test]
fn a_rod_moves_its_output_as_computed_by_hand() {
    let grid = Grid {
        cells: [16, 4, 4],
        size: [1.0; 3],
        origin: [0.0; 3],
    };
    let side = |x: f64| {
        vec![Block {
            min: [x, 0.0, 0.0],
            max: [x, 4.0, 4.0],
        }]
    };
    let mut all = side(0.0);
    all[0].max[0] = 16.0;
    let (force, a, b, sign) = (3.0, 30.0, 7.0, -1.0);
    let conditions = [
        Condition::Fixed {
            blocks: all,
            components: [false, true, true],
        },
        Condition::Load {
            blocks: side(0.0),
            traction: [force / 16.0, 0.0, 0.0],
        },
        Condition::Spring {
            blocks: side(0.0),
            stiffness: [a, 0.0, 0.0],
        },
        Condition::Spring {
            blocks: side(16.0),
            stiffness: [b, 0.0, 0.0],
        },
        Condition::Output {
            blocks: side(16.0),
            direction: [sign, 0.0, 0.0],
        },
    ];
    let material = Material {
        young: 100.0,
        poisson: 0.0,
    };
    let problem = grid.problem(material, &conditions).unwrap();
    let from = State {
        design: vec![1.0; 256],
        iterations: 0,
        beta: 1.0,
        contact: vec![],
        asymptotes: vec![],
        finished: vec![],
    };
    let parameters = Parameters {
        max_iterations: 1,
        max_compliance: Some(1.0),
        ..Case::new().parameters
    };
    let mut job = Optimization::on_grid(&grid, problem, parameters, Some(from)).unwrap();
    finish(&mut job, 2);
    let (pool, cancel) = (NativePool::new(2).unwrap(), CancelWord::new());
    let cx = Context {
        pool: &pool,
        cancel: &cancel,
        id: 1,
    };
    let rod = 100.0 * 16.0 / 16.0;
    let resists = rod * b / (rod + b);
    let input = force / (a + resists);
    let output = sign * input * resists / b;
    let last = job.last().unwrap();
    let solid = job.solid(&cx, 0.5, 0).unwrap().unwrap();
    for (found, by_hand) in [
        (last.compliance / force, input),
        (last.output.unwrap(), output),
        (solid.output.unwrap(), output),
    ] {
        assert!((found / by_hand - 1.0).abs() < 1e-6, "{found} {by_hand}");
    }
}

/// Both limits are met, and the output moves the way it should although the push goes the other way.
#[test]
fn a_mechanism_moves_its_output_and_keeps_its_limits() {
    let mut case = Case::new();
    case.part = Part::Mechanism;
    case.parameters.max_iterations = 60;
    case.parameters.beta_interval = 30;
    case.parameters.beta_max = 2.0;
    let limit = 0.3 * 1.6 * 1.6 / 5.0;
    let results = [1, 2, 3].map(|refine| {
        case.refine = refine;
        let last = run(&case, 4).last().unwrap();
        (last.output.unwrap(), last.compliance / limit, last.volume)
    });
    let step = |i: usize| (results[i + 1].0 / results[i].0 - 1.0).abs();
    assert!(step(0) < 0.3 && step(1) < 0.5 * step(0), "{results:?}");
    for (output, compliance, volume) in results {
        assert!(output > 0.0 && (compliance - 1.0).abs() < 0.01, "{results:?}");
        assert!(volume < 0.401, "{results:?}");
    }
}

#[test]
fn the_design_hardly_depends_on_the_mesh() {
    for part in [Part::Box, Part::Turning] {
        let results = [1, 2, 3].map(|refine| {
            let mut case = Case::new();
            (case.part, case.refine) = (part, refine);
            let last = run(&case, 4).last().unwrap();
            (last.compliance, last.volume)
        });
        let step = |i: usize| (results[i + 1].0 / results[i].0 - 1.0).abs();
        assert!(
            step(0) < 0.15 && step(1) < f64::max(0.6 * step(0), 0.005),
            "{results:?}"
        );
        assert!(results.iter().all(|r| (r.1 - 0.4).abs() < 0.02), "{results:?}");
    }
}

/// In any unit and with finer cells. A mechanism is left out: it answers to the smallest differences.
#[test]
fn a_larger_tolerance_of_the_solver_saves_steps_and_hardly_changes_the_result() {
    let [cube, cut, on_face, _, turning] = Case::all();
    let small = Case {
        length: 1e-3,
        young: 2e5,
        ..cube.clone()
    };
    let fine = Case {
        refine: 2,
        ..cube.clone()
    };
    for case in [cube, cut, on_face, turning, small, fine] {
        let rows = |solver_tolerance| {
            let mut job = case.clone();
            job.parameters.solver_tolerance = solver_tolerance;
            let mut job = job.start(None);
            let (pool, cancel) = (NativePool::new(3).unwrap(), CancelWord::new());
            let cx = Context {
                pool: &pool,
                cancel: &cancel,
                id: 1,
            };
            let mut rows = vec![];
            while job.step(&cx).unwrap() == Status::Running {
                rows.extend(job.last().map(|i| (i.compliance, i.solver_iterations)));
            }
            rows
        };
        let (exact, larger) = (rows(None), rows(Some(1e-6)));
        assert!(exact == rows(Some(1e-8)) && exact.len() == larger.len() && exact.len() > 10);
        let steps = |rows: &[(f64, usize)]| rows.iter().map(|row| row.1).sum::<usize>();
        assert!(
            10 * steps(&larger) < 9 * steps(&exact),
            "{} {}",
            steps(&larger),
            steps(&exact)
        );
        for ((a, _), (b, _)) in larger.iter().zip(&exact) {
            assert!((a / b - 1.0).abs() < 1e-5, "{a} {b}");
        }
    }
}

#[test]
fn zones_stay_solid_and_void() {
    let job = run(&Case::new(), 2);
    let cell = |i: usize, j: usize, k: usize| job.state().design[i + 16 * (j + 8 * k)];
    let node = |i: usize, j: usize, k: usize| job.physical()[i + 17 * (j + 9 * k)];
    assert!(cell(15, 3, 2) >= 0.99 && cell(7, 3, 3) <= 0.01);
    // Inside the zones, up to the surface of the box, but not on their border with free cells
    assert_eq!((node(15, 4, 3), node(16, 4, 3), node(7, 3, 0)), (1.0, 1.0, 0.0));
    assert!(node(14, 4, 3) < 1.0 && node(6, 3, 3) > 0.0);
}

#[test]
fn going_on_after_the_limit_equals_one_run() {
    for case in Case::all() {
        goes_on(case);
    }
}

fn goes_on(mut case: Case) {
    let whole = run(&case, 3);
    case.parameters.max_iterations = 7;
    let mut job = case.start(None);
    finish(&mut job, 3);
    assert_eq!((job.state().iterations, job.converged()), (7, false));
    // At the limit a step changes nothing, nor does solving the solid part.
    let before = (job.state().clone(), job.physical().to_vec());
    finish(&mut job, 3);
    let (pool, cancel) = (NativePool::new(3).unwrap(), CancelWord::new());
    let cx = Context {
        pool: &pool,
        cancel: &cancel,
        id: 1,
    };
    job.solid(&cx, 0.5, 0).unwrap();
    assert_eq!((job.state().clone(), job.physical().to_vec()), before);

    job.set_max_iterations(18);
    finish(&mut job, 2);
    assert_eq!((job.state(), job.physical()), (whole.state(), whole.physical()));

    // From a saved state only the start vectors are missing.
    case.parameters.max_iterations = 18;
    let mut saved = case.start(Some(before.0));
    finish(&mut saved, 3);
    assert_eq!((saved.state().iterations, saved.state().beta), (18, whole.state().beta));
    let difference = largest_difference(&saved.state().design, &whole.state().design);
    assert!(difference < 1e-5, "{difference}");
}

/// β doubles in the iteration that is cancelled; the state must not show it.
#[test]
fn a_cancel_leaves_the_state_of_the_last_iteration() {
    for case in Case::all() {
        cancels(case);
    }
}

fn cancels(mut case: Case) {
    case.refine = 3;
    case.parameters.beta_interval = 2;
    let mut job = case.start(None);
    let (pool, cancel) = (NativePool::new(2).unwrap(), CancelWord::new());
    let cx = Context {
        pool: &pool,
        cancel: &cancel,
        id: 1,
    };
    job.step(&cx).unwrap();
    let before = job.state().clone();
    std::thread::scope(|scope| {
        scope.spawn(|| {
            std::thread::sleep(Duration::from_millis(5));
            cancel.request(1);
        });
        assert_eq!(job.step(&cx), Err(JobError::Cancelled));
    });
    assert_eq!(*job.state(), before);
}

#[test]
fn a_run_that_starts_at_its_limit_shows_its_density() {
    let whole = run(&Case::new(), 1);
    let mut again = Case::new().start(Some(whole.state().clone()));
    assert!(again.physical().is_empty());
    finish(&mut again, 1);
    assert_eq!((again.physical().len(), again.last()), (17 * 9 * 7, None));
    assert_eq!(again.state(), whole.state());
}

#[test]
fn a_run_ends_when_nothing_changes_any_more() {
    let mut case = Case::new();
    case.parameters.tolerance = 0.06;
    let job = run(&case, 1);
    assert!(job.converged() && job.state().iterations == 1);
}

/// A cancel during a solve on 331,776 cells has to take effect within a second.
#[test]
#[ignore = "takes half a minute"]
fn a_cancel_during_a_large_solve_is_quick() {
    let mut case = Case::new();
    case.refine = 1;
    let grid = Grid {
        cells: [48, 144, 48],
        size: [10.0 / 48.0; 3],
        origin: [0.0; 3],
    };
    let side = |y: f64| {
        vec![Block {
            min: [0.0, y, 0.0],
            max: [10.0, y, 10.0],
        }]
    };
    let conditions = [
        Condition::Fixed {
            blocks: side(0.0),
            components: [true; 3],
        },
        Condition::Load {
            blocks: side(30.0),
            traction: [0.0, 0.0, -1.0],
        },
    ];
    let material = Material {
        young: 100.0,
        poisson: 0.25,
    };
    let problem = grid.problem(material, &conditions).unwrap();
    let pool = NativePool::new(4).unwrap();
    // A step takes about a second here; cancels spread over it hit the filter, the setup and the solve. One after the
    // solve would come too late.
    for (id, delay) in (1..).zip([20, 100, 250, 400, 550]) {
        let mut job = Optimization::on_grid(&grid, problem.clone(), case.parameters, None).unwrap();
        let cancel = CancelWord::new();
        let cx = Context {
            pool: &pool,
            cancel: &cancel,
            id,
        };
        let took = std::thread::scope(|scope| {
            let asked = scope.spawn(|| {
                std::thread::sleep(Duration::from_millis(delay));
                cancel.request(id);
                Instant::now()
            });
            assert_eq!(job.step(&cx), Err(JobError::Cancelled), "after {delay} ms");
            asked.join().unwrap().elapsed()
        });
        println!("cancel after {delay} ms took {took:?}");
        assert!(took < Duration::from_secs(1), "{took:?}");
    }
}
