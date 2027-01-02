//! How fast a part swings that carries devices: as high as possible, or limited, alone and beside what its loads may do.

use std::f64::consts::PI;
use topo_core::discretization::{CellKind, Grid, Mesh, number, place};
use topo_core::job::{CancelWord, Context, Job, JobError, Status};
use topo_core::masses::Component;
use topo_core::opt::{Iteration, Optimization, State};
use topo_core::pool::NativePool;
use topo_core::problem::{Block, Condition, Material, Parameters, Problem, Swinging};
use topo_core::symmetry::{Symmetry, Turn};

/// In mm, t and N, so that frequencies are in Hz
const YOUNG: f64 = 210e3;
const DENSITY: f64 = 7.85e-9;
const PARAMETERS: Parameters = Parameters {
    volume_fraction: 1.0,
    penalty: 3.0,
    epsilon: 1e-6,
    filter_radius: 5.0,
    move_limit: 0.05,
    beta_interval: 12,
    beta_max: 64.0,
    max_iterations: 90,
    tolerance: 1e-9,
    max_compliance: None,
    max_displacement: None,
    max_stress: None,
    least_frequency: None,
    conservatism: None,
    bending_modes: false,
    solver_tolerance: None,
};

fn with<T>(threads: usize, run: impl FnOnce(&Context<'_>) -> T) -> T {
    let (pool, cancel) = (NativePool::new(threads).unwrap(), CancelWord::new());
    run(&Context {
        pool: &pool,
        cancel: &cancel,
        id: 1,
    })
}

/// An arm along x, held at x = 0, with devices on its end that it carries at these places. Lengths are in mm, and 1 / `unit` of their
/// numbers is used.
struct Arm {
    size: [f64; 3],
    cell: f64,
    unit: f64,
    poisson: f64,
    /// Mass in t, and place
    carried: Vec<(f64, [f64; 3])>,
    /// Forces on the end, each a load of its own
    forces: Vec<[f64; 3]>,
}

/// With a device of 2 kg that sits beside its end
const fn arm() -> Arm {
    Arm {
        size: [80.0, 20.0, 20.0],
        cell: 2.5,
        unit: 1.0,
        poisson: 0.3,
        carried: vec![],
        forces: vec![],
    }
}

/// Enough where no number of the part itself counts
fn coarse() -> Arm {
    Arm {
        cell: 10.0 / 3.0,
        ..arm()
    }
}

const DEVICE: (f64, [f64; 3]) = (2e-3, [100.0, 10.0, 20.0]);

impl Arm {
    fn grid(&self) -> Grid {
        Grid {
            cells: self.size.map(|x| (x / self.cell).round() as usize),
            size: [self.cell / self.unit; 3],
            origin: [0.0; 3],
        }
    }

    fn problem(&self) -> Problem {
        let (grid, unit) = (self.grid(), self.unit);
        let [x, y, z] = self.size.map(|x| x / unit);
        let material = Material {
            young: YOUNG * unit * unit,
            poisson: self.poisson,
        };
        let on = |min, max| vec![Block { min, max }];
        let held = Condition::Fixed {
            blocks: on([0.0; 3], [0.0, y, z]),
            components: [true; 3],
        };
        let under = |force: [f64; 3]| {
            let pulled = Condition::Load {
                blocks: on([x, 0.0, 0.0], [x, y, z]),
                traction: force.map(|f| f / (y * z)),
            };
            grid.problem(material, &[held.clone(), pulled]).unwrap()
        };
        let mut problem = under([1.0; 3]);
        problem.load = match self.forces.is_empty() {
            true => vec![0.0; problem.load.len()],
            false => self.forces.iter().flat_map(|force| under(*force).load).collect(),
        };
        problem.weights = vec![1.0; self.forces.len()];
        let end = (0..grid.node_count()).filter_map(|node| {
            let count = grid.cells.map(|c| c + 1);
            let [i, j, k] = place(count, node);
            let share = |at, count| if at == 0 || at + 1 == count { 0.5 } else { 1.0 };
            (i + 1 == count[0]).then(|| (node as u32, share(j, count[1]) * share(k, count[2])))
        });
        let shares: Vec<_> = end.collect();
        let carried = self.carried.iter().map(|(mass, at)| Component {
            mass: mass * unit,
            at: at.map(|x| x / unit),
            shares: shares.clone(),
        });
        problem.swinging = Some(Swinging {
            density: DENSITY * unit.powi(4),
            carried: carried.collect(),
        });
        // Where the stress has no bound
        let near = |node| {
            let [i, ..] = place(grid.cells.map(|c| c + 1), node);
            let x = i as f64 * self.cell;
            x.min(self.size[0] - x) < 6.0
        };
        problem.spared = (0..grid.node_count()).map(near).collect();
        problem
    }

    fn job(&self, parameters: Parameters, from: Option<State>) -> Optimization {
        let filter_radius = parameters.filter_radius / self.unit;
        let parameters = Parameters {
            filter_radius,
            ..parameters
        };
        Optimization::on_grid(&self.grid(), self.problem(), parameters, from).unwrap()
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

/// A mass far heavier than the rod, which bends and shears: δ = ((L + d)³ - d³) / 3 E I + L / κ G A
#[test]
fn a_rod_swings_as_a_beam_with_a_mass_beside_its_end() {
    let (kg, beyond) = (5.0, 30.0);
    let swings = |cell, unit, aside| {
        let rod = Arm {
            size: [80.0, 10.0, 10.0],
            cell,
            unit,
            poisson: 0.0,
            carried: vec![(kg * 1e-3, [80.0 + beyond, 5.0 + aside, 5.0])],
            ..arm()
        };
        let once = Parameters {
            max_iterations: 1,
            filter_radius: 3.0,
            ..PARAMETERS
        };
        with(4, |cx| {
            let mut job = rod.job(once, None);
            let of_design = go(&mut job, cx)[0].frequency.unwrap();
            [of_design, job.finished_frequency(cx, 0.5).unwrap().unwrap()]
        })
    };
    let (area, inertia) = (100.0, 1e4 / 12.0);
    let bends = ((80.0 + beyond).powi(3) - beyond.powi(3)) / (3.0 * YOUNG * inertia);
    let gives = bends + 80.0 / (5.0 / 6.0 * (YOUNG / 2.0) * area);
    let known = (1.0 / (gives * (kg * 1e-3 + 0.2357 * DENSITY * 8000.0))).sqrt() / (2.0 * PI);
    let [coarse, fine] = [2.5, 1.25].map(|cell| swings(cell, 1.0, 0.0));
    for [design, finished] in [coarse, fine] {
        assert!((design / known - 1.0).abs() < 0.02, "{design} {known}");
        assert!((finished / design - 1.0).abs() < 2e-3, "{finished} {design}");
    }
    let meters = swings(2.5, 1000.0, 0.0);
    assert!((meters[0] / coarse[0] - 1.0).abs() < 1e-3, "{meters:?} {coarse:?}");
    let aside = swings(2.5, 1.0, 40.0);
    assert!(aside[0] < 0.99 * coarse[0], "{aside:?} {coarse:?}");
}

const LEAST: f64 = 150.0;

fn light(max_iterations: usize) -> Parameters {
    Parameters {
        least_frequency: Some(LEAST),
        max_iterations,
        ..PARAMETERS
    }
}

#[test]
fn a_light_part_swings_as_fast_as_asked_for_in_every_unit_and_mesh() {
    let run = |cell, unit| {
        let one = Arm {
            cell,
            unit,
            carried: vec![DEVICE],
            ..arm()
        };
        with(4, |cx| {
            let mut job = one.job(light(90), None);
            let rows = go(&mut job, cx);
            let last = *rows.last().unwrap();
            let again = job.finished_frequency(cx, 0.5).unwrap().unwrap();
            assert!((last.finished_frequency.unwrap() / again - 1.0).abs() < 1e-3);
            (rows, again, last.volume)
        })
    };
    let [plain, meters, fine] = [(2.5, 1.0), (2.5, 1000.0), (5.0 / 3.0, 1.0)].map(|(cell, unit)| run(cell, unit));
    for (_, frequency, volume) in [&plain, &meters, &fine] {
        assert!((0.97 * LEAST..1.05 * LEAST).contains(frequency), "{frequency}");
        assert!(*volume < 0.3, "{volume}");
    }
    for (a, b) in plain.0.iter().zip(&meters.0).take(36) {
        assert!((a.volume / b.volume - 1.0).abs() < 1e-3, "{a:?} {b:?}");
    }
    // Its struts are about one cell thick.
    assert!((meters.2 / plain.2 - 1.0).abs() < 0.06, "{} {}", meters.2, plain.2);
    assert!((fine.2 / plain.2 - 1.0).abs() < 0.1, "{} {}", fine.2, plain.2);
}

#[test]
fn what_cannot_swing_so_fast_stays_full() {
    let one = Arm {
        carried: vec![DEVICE],
        ..coarse()
    };
    let too_much = Parameters {
        least_frequency: Some(600.0),
        tolerance: 1e-3,
        ..light(90)
    };
    with(4, |cx| {
        let rows = go(&mut one.job(too_much, None), cx);
        assert!(rows.iter().all(|row| row.volume > 0.999_999), "{rows:?}");
        assert!(rows[0].frequency.unwrap() < 330.0 && rows.len() < 40, "{rows:?}");
    });
}

#[test]
fn a_light_device_needs_hardly_any_part_but_one_that_holds_it() {
    let one = Arm {
        carried: vec![(1e-4, DEVICE.1)],
        ..coarse()
    };
    let slow = Parameters {
        least_frequency: Some(100.0),
        ..light(90)
    };
    with(4, |cx| {
        let mut job = one.job(slow, None);
        job.keep_best(None).unwrap();
        go(&mut job, cx);
        let volume = job.kept().unwrap().iteration.volume;
        job.show_kept();
        let frequency = job.finished_frequency(cx, 0.5).unwrap().unwrap();
        assert!(frequency > 99.9 && volume < 0.15, "{frequency} {volume}");
    });
}

/// What the finished part has: its stress where it counts and the farthest movement, both under each load
fn loaded(job: &mut Optimization, spared: &[bool], cx: &Context<'_>) -> Vec<[f64; 2]> {
    let loads = 0..job.loads();
    let highest = |load| {
        let solid = job.solid(cx, 0.5, load).unwrap().unwrap();
        let there = |node: &usize| solid.density[*node] >= 0.5;
        let counts = (0..spared.len()).filter(there).filter(|node| !spared[*node]);
        let stress = counts.map(|node| solid.stress[node]).fold(0.0, f64::max);
        let length = |node: usize| {
            solid.displacement[3 * node..][..3]
                .iter()
                .map(|u| u * u)
                .sum::<f64>()
                .sqrt()
        };
        [stress, (0..spared.len()).filter(there).map(length).fold(0.0, f64::max)]
    };
    loads.map(highest).collect()
}

/// To the side, where the device hardly bends the arm, and along it
const FORCES: [[f64; 3]; 2] = [[0.0, 400.0, 0.0], [2000.0, 0.0, 300.0]];

#[test]
fn all_limits_hold_together() {
    let one = Arm {
        carried: vec![DEVICE],
        forces: FORCES.to_vec(),
        ..coarse()
    };
    let spared = one.problem().spared;
    with(4, |cx| {
        for (least, stress, displacement) in [(LEAST, 40.0, None), (280.0, 40.0, None), (LEAST, 60.0, Some(0.05))] {
            let limited = Parameters {
                least_frequency: Some(least),
                max_stress: Some(stress),
                max_displacement: displacement,
                ..light(90)
            };
            let mut job = one.job(limited, None);
            job.keep_best(None).unwrap();
            go(&mut job, cx);
            let best = job.kept().unwrap().iteration;
            job.show_kept();
            let mut shares = vec![least / job.finished_frequency(cx, 0.5).unwrap().unwrap()];
            for [has, moves] in loaded(&mut job, &spared, cx) {
                shares.extend([has / stress, moves / displacement.unwrap_or(f64::INFINITY)]);
            }
            let highest = shares.iter().copied().fold(0.0, f64::max);
            assert!((0.8..1.001).contains(&highest), "{shares:?}");
            assert!(best.volume < 0.6, "{best:?}");
        }
    });
}

/// The loads are only measured.
#[test]
fn a_part_of_given_volume_becomes_as_fast_as_possible() {
    let given = Parameters {
        volume_fraction: 0.3,
        max_iterations: 70,
        ..PARAMETERS
    };
    with(4, |cx| {
        let run = |forces: &[[f64; 3]]| {
            let one = Arm {
                carried: vec![DEVICE],
                forces: forces.to_vec(),
                ..coarse()
            };
            let mut job = one.job(given, None);
            let rows = go(&mut job, cx);
            let finished = job.finished_frequency(cx, 0.5).unwrap().unwrap();
            (rows, finished, job.state().design.clone())
        };
        let (rows, finished, design) = run(&[]);
        let last = rows.last().unwrap();
        assert!(last.frequency.unwrap() > 1.8 * rows[0].frequency.unwrap(), "{rows:?}");
        assert!((last.volume / 0.3 - 1.0).abs() < 2e-3 && finished > last.frequency.unwrap());
        let (loaded, _, same) = run(&FORCES);
        assert!(loaded.iter().all(|row| row.compliance > 0.0));
        assert_eq!(design, same);
    });
}

#[test]
fn threads_change_nothing_and_a_mesh_hardly_anything() {
    let one = Arm {
        carried: vec![DEVICE],
        forces: FORCES.to_vec(),
        ..coarse()
    };
    let limited = Parameters {
        max_stress: Some(40.0),
        solver_tolerance: Some(1e-9),
        ..light(40)
    };
    let on_cubes = |threads| with(threads, |cx| go(&mut one.job(limited, None), cx));
    let rows = on_cubes(1);
    assert_eq!(rows, on_cubes(3));
    let grid = one.grid();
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
    let on_mesh = with(4, |cx| {
        go(
            &mut Optimization::on_mesh(&mesh, one.problem(), limited, None).unwrap(),
            cx,
        )
    });
    for (a, b) in rows.iter().zip(&on_mesh) {
        let far = (a.frequency.unwrap() / b.frequency.unwrap() - 1.0).abs();
        assert!(far < 1e-3 && (a.volume - b.volume).abs() < 1e-3, "{a:?} {b:?}");
    }
}

/// The movements found last are not saved.
#[test]
fn a_saved_run_goes_on_where_it_was() {
    let one = Arm {
        carried: vec![DEVICE],
        forces: FORCES.to_vec(),
        ..coarse()
    };
    let limited = |most| Parameters {
        max_stress: Some(40.0),
        ..light(most)
    };
    with(4, |cx| {
        let run = |from: Option<State>, most| {
            let mut job = one.job(limited(most), from);
            go(&mut job, cx);
            job.state().clone()
        };
        let whole = run(None, 45);
        assert_eq!(whole.finished.len(), 3);
        let saved = run(None, 42);
        // The finished part is looked at again in iteration 45 only.
        assert_eq!(run(Some(saved.clone()), 43).finished, saved.finished);
        for (at, saved) in [(5, run(None, 5)), (42, saved)] {
            let rest = run(Some(saved), 45);
            let far = rest
                .design
                .iter()
                .zip(&whole.design)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0, f64::max);
            assert!(far < 1e-4, "from {at}: {far}");
        }
    });
}

/// The slowest vibration goes to one side, which a half would not know of.
#[test]
fn a_symmetric_design_swings_as_a_whole() {
    let one = Arm {
        carried: vec![DEVICE],
        ..coarse()
    };
    let (grid, problem) = (one.grid(), one.problem());
    let run = |turns: &[Turn], halved| {
        let symmetry = Symmetry::new(turns, [false, halved, false]);
        let job = Optimization::on_symmetric_grid(&grid, None, problem.clone(), &symmetry, light(30), None);
        job.map(|mut job| (with(4, |cx| go(&mut job, cx)), job.state().design.clone()))
    };
    let (rows, design) = run(&[Turn::mirror(1)], false).unwrap();
    for (cell, x) in design.iter().enumerate() {
        let [i, j, k] = place(grid.cells, cell);
        assert_eq!(*x, design[number(grid.cells, [i, grid.cells[1] - 1 - j, k])]);
    }
    for (a, b) in rows.iter().zip(&run(&[], false).unwrap().0) {
        let far = (a.frequency.unwrap() / b.frequency.unwrap() - 1.0).abs();
        assert!(far < 1e-3 && (a.volume - b.volume).abs() < 1e-3, "{a:?} {b:?}");
    }
    assert!(matches!(run(&[Turn::mirror(1)], true), Err(JobError::BadInput(_))));
}

#[test]
fn what_does_not_fit_together_is_refused() {
    let one = Arm {
        carried: vec![DEVICE],
        forces: FORCES.to_vec(),
        ..coarse()
    };
    let refused = |change: &dyn Fn(&mut Problem), parameters| {
        let mut problem = one.problem();
        change(&mut problem);
        match Optimization::on_grid(&one.grid(), problem, parameters, None) {
            Err(JobError::BadInput(why)) => why,
            other => panic!("{:?}", other.map(|_| ())),
        }
    };
    let least = light(10);
    let masses = |change: fn(&mut Swinging)| move |problem: &mut Problem| change(problem.swinging.as_mut().unwrap());
    for (change, parameters, why) in [
        (
            &(|p: &mut Problem| p.swinging = None) as &dyn Fn(&mut Problem),
            least,
            "masses",
        ),
        (
            &|_| (),
            Parameters {
                least_frequency: None,
                max_stress: Some(40.0),
                ..least
            },
            "least frequency",
        ),
        (
            &|_| (),
            Parameters {
                volume_fraction: 0.5,
                ..least
            },
            "volume fraction",
        ),
        (
            &|_| (),
            Parameters {
                least_frequency: Some(0.0),
                ..least
            },
            "must be positive",
        ),
        (&masses(|s| s.density = 0.0), least, "mass per volume"),
        (&masses(|s| s.carried[0].mass = 0.0), least, "a mass must be above 0"),
        (&masses(|s| s.carried[0].shares.clear()), least, "not joined"),
        (&masses(|s| s.carried[0].shares[0].0 = 1_000_000), least, "not joined"),
        (
            &|p| {
                p.load.truncate(p.fixed.len());
                p.weights.truncate(1);
                p.output = p.load.clone();
            },
            PARAMETERS,
            "goes neither with a mechanism",
        ),
    ] {
        let told = refused(change, parameters);
        assert!(told.contains(why), "{told}: {why}");
    }
}
