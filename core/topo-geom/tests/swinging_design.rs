//! Parts that carry devices on their faces, from the surface to the run.

mod support;

use support::*;
use topo_core::job::{CancelWord, Context, JobError, Status};
use topo_core::opt::{Iteration, State};
use topo_core::pool::NativePool;
use topo_core::problem::{Material, Parameters};
use topo_core::symmetry::Turn;
use topo_geom::Surface;
use topo_geom::body_fitted;
use topo_geom::place::{FaceCondition, Mass, Per, Spot, Swinging, plan, sampling_grid};
use topo_geom::run::{Coarse, PartInGrid, Run, Stage, Start};

/// In mm, t and N
const YOUNG: f64 = 210e3;
const DENSITY: f64 = 7.85e-9;
const PARAMETERS: Parameters = Parameters {
    volume_fraction: 1.0,
    penalty: 3.0,
    epsilon: 1e-6,
    filter_radius: 5.0,
    move_limit: 0.05,
    beta_interval: 12,
    beta_max: 32.0,
    max_iterations: 1,
    tolerance: 1e-9,
    max_compliance: None,
    max_displacement: None,
    max_stress: None,
    least_frequency: None,
    conservatism: None,
    bending_modes: false,
    solver_tolerance: None,
};

fn on<T>(threads: usize, run: impl FnOnce(&Context<'_>) -> T) -> T {
    let (pool, cancel) = (NativePool::new(threads).unwrap(), CancelWord::new());
    run(&Context {
        pool: &pool,
        cancel: &cancel,
        id: 1,
    })
}

fn end(surface: &Surface, at: f64) -> Vec<u32> {
    where_all(surface, |p| (p[0] - at).abs() < 1e-6)
}

/// A rod along x, held at x = 0
#[derive(Clone)]
struct Rod {
    size: [f64; 3],
    cell: f64,
    poisson: f64,
    /// Held at its other end as well, and movable within a plane only
    plane: bool,
    /// Whether it is computed on a mesh along its surface
    on_mesh: bool,
    /// On a mesh of 8 × 2 × 2 bricks cut like this
    cut: Option<Cut>,
    chosen: Vec<Turn>,
    /// Mass in t, and place, of devices on the end
    devices: Vec<(f64, [f64; 3])>,
    /// On the end
    forces: Vec<[f64; 3]>,
    weighs: bool,
    together: Vec<Vec<usize>>,
    coarse: Option<Coarse>,
    from: Option<State>,
    parameters: Parameters,
}

const DEVICE: (f64, [f64; 3]) = (2e-3, [100.0, 10.0, 20.0]);

fn rod() -> Rod {
    Rod {
        size: [80.0, 20.0, 20.0],
        cell: 2.5,
        poisson: 0.3,
        plane: false,
        on_mesh: false,
        cut: None,
        chosen: vec![],
        devices: vec![DEVICE],
        forces: vec![],
        weighs: false,
        together: vec![],
        coarse: None,
        from: None,
        parameters: PARAMETERS,
    }
}

impl Rod {
    fn start(&self, cx: &Context<'_>, on_faces: impl Fn(FaceCondition) -> FaceCondition) -> Result<Box<Run>, JobError> {
        let mut part = open("", &text(&cuboid([0.0; 3], self.size, 2))).unwrap();
        if let Some(cut) = self.cut {
            let at = |p: [f64; 3]| [0, 1, 2].map(|d| p[d] * self.size[d]);
            part = open("", &bricks([8, 2, 2], cut, false, at)).unwrap();
        }
        let (grid, volume) = match self.on_mesh || self.cut.is_some() {
            true => {
                if self.cut.is_none() {
                    part = body_fitted(&part, 30.0, self.cell, cx)?.part;
                }
                let volume = part.volume.unwrap();
                (sampling_grid(&part.surface, &volume)?, Some(volume))
            }
            false => {
                let plan = plan(&part.surface, self.cell, &self.chosen, self.coarse.is_some(), cx)?;
                (plan.grid, None)
            }
        };
        let surface = part.surface;
        let force = |force| FaceCondition::Force {
            triangles: end(&surface, self.size[0]),
            force,
            per: Per::Total,
            aim: None,
        };
        let held = FaceCondition::Fixed {
            triangles: end(&surface, 0.0),
            components: [true; 3],
        };
        let masses = self.devices.iter().map(|(mass, at)| Mass {
            mass: *mass,
            at: *at,
            pull: on_faces(force([1.0, 0.0, 0.0])),
        });
        let swinging = Swinging {
            density: DENSITY,
            masses: masses.collect(),
        };
        let mut conditions = vec![held];
        if self.plane {
            conditions.push(FaceCondition::Fixed {
                triangles: end(&surface, self.size[0]),
                components: [true; 3],
            });
            conditions.push(FaceCondition::Fixed {
                triangles: where_all(&surface, |p| p[2].abs() < 1e-6),
                components: [false, false, true],
            });
        }
        conditions.extend(self.forces.iter().map(|one| force(*one)));
        if self.weighs {
            conditions.push(FaceCondition::BodyForce {
                force: [0.0, 0.0, -9810.0 * DENSITY],
            });
        }
        let part = PartInGrid {
            volume,
            grid,
            material: Material {
                young: YOUNG,
                poisson: self.poisson,
            },
            conditions,
            weights: vec![1.0; self.together.len()],
            worst: false,
            swinging: Some(swinging),
            together: self.together.clone(),
            chosen: self.chosen.clone(),
            mirror_each: false,
            half: [None; 3],
            surface,
        };
        let start = Start {
            parameters: self.parameters,
            from: self.from.clone(),
            keeps_best: false,
            kept: None,
            coarse: self.coarse,
            for_evaluation: false,
        };
        let mut stage = Stage::Part(part, start);
        loop {
            stage = match stage.next(cx)? {
                Stage::Running(run) => return Ok(run),
                next => next,
            };
        }
    }

    fn go(&self, cx: &Context<'_>) -> (Vec<Iteration>, Box<Run>) {
        let mut run = self.start(cx, |pull| pull).unwrap();
        let mut rows: Vec<Iteration> = vec![];
        loop {
            let status = run.step(cx).unwrap();
            let last = run.job().last();
            rows.extend(last.filter(|i| rows.last().is_none_or(|before| before.number < i.number)));
            if status == Status::Done {
                return (rows, run);
            }
        }
    }
}

/// A mass far heavier than the rod, which bends and shears: δ = ((L + d)³ - d³) / 3 E I + L / κ G A
#[test]
fn a_rod_swings_as_a_beam_with_a_device_beside_its_end() {
    let (area, inertia, mass) = (100.0, 1e4 / 12.0, 5e-3);
    let (length, beyond) = (77.0f64, 30.0f64);
    let bends = ((length + beyond).powi(3) - beyond.powi(3)) / (3.0 * YOUNG * inertia);
    let gives = bends + length / (5.0 / 6.0 * (YOUNG / 2.0) * area);
    let known = 0.5 / std::f64::consts::PI / (gives * (mass + 0.2357 * DENSITY * area * length)).sqrt();
    // The end of the rod cuts through cells, and two devices at one place are one.
    for (on_mesh, devices, threads) in [(false, 1, 1), (false, 2, 3), (true, 1, 3)] {
        let one = Rod {
            size: [length, 10.0, 10.0],
            on_mesh,
            poisson: 0.0,
            devices: vec![(mass / devices as f64, [length + beyond, 5.0, 5.0]); devices],
            ..rod()
        };
        let found = on(threads, |cx| one.go(cx).0[0].frequency.unwrap());
        close(found, known, 0.02);
    }
}

fn light(rod: Rod) -> Rod {
    Rod {
        parameters: Parameters {
            least_frequency: Some(150.0),
            // Some time after the last step of β: right after it a rod may be far too slow.
            max_iterations: rod.parameters.max_iterations.max(80),
            ..rod.parameters
        },
        ..rod
    }
}

/// From cubes twice as large on, with a symmetry, on a mesh, with forces of which some act together, and with a
/// limited stress though no force acts. A stop right after a step of beta would give a finished part that is not joined yet.
#[test]
fn a_light_part_swings_as_fast_as_asked_for() {
    let forces = || vec![[0.0, 400.0, 0.0], [2000.0, 0.0, 300.0]];
    for (one, loads) in [
        (rod(), 1),
        (
            Rod {
                coarse: Some(Coarse {
                    iterations: 20,
                    near: None,
                }),
                chosen: vec![Turn::mirror(1)],
                ..rod()
            },
            1,
        ),
        (
            Rod {
                on_mesh: true,
                forces: forces(),
                ..rod()
            },
            1,
        ),
        (
            Rod {
                on_mesh: true,
                chosen: vec![Turn::mirror(1)],
                ..rod()
            },
            1,
        ),
        (
            Rod {
                coarse: Some(Coarse {
                    iterations: 20,
                    near: None,
                }),
                forces: forces(),
                together: vec![vec![1], vec![2]],
                ..rod()
            },
            2,
        ),
        (
            Rod {
                parameters: Parameters {
                    max_stress: Some(1.0),
                    ..PARAMETERS
                },
                ..rod()
            },
            1,
        ),
    ] {
        let one = light(Rod {
            cell: 10.0 / 3.0,
            ..one
        });
        on(4, |cx| {
            let cells = |run: &Run| run.job().zones().len();
            let first = cells(&one.start(cx, |pull| pull).unwrap());
            let (rows, mut run) = one.go(cx);
            let last = rows.last().unwrap();
            assert_eq!(run.job().loads(), loads);
            assert_eq!(first < cells(&run), one.coarse.is_some());
            assert_eq!(last.compliance > 0.0, !one.forces.is_empty());
            let again = run.job_mut().finished_frequency(cx, 0.5).unwrap().unwrap();
            close(last.finished_frequency.unwrap(), again, 1e-3);
            assert!(again > 0.95 * 150.0 && last.volume < 0.25, "{again} {last:?}");
        });
    }
}

/// Only the planes that have the same masses, loads and supports on both sides divide what is computed. The slowest vibration is not
/// symmetric to them, and still it is that of the whole.
#[test]
fn the_planes_that_fit_the_devices_divide_the_part() {
    let pair = |[low, high]: [f64; 2]| vec![(low, [90.0, 10.0, 0.0]), (high, [90.0, 10.0, 20.0])];
    let both = vec![Turn::mirror(1), Turn::mirror(2)];
    let near = Coarse {
        iterations: 12,
        near: Some(10.0),
    };
    for (one, copies) in [
        (rod(), 2),
        (
            Rod {
                devices: pair([1e-3; 2]),
                ..rod()
            },
            4,
        ),
        (
            Rod {
                devices: pair([1e-3, 2e-3]),
                ..rod()
            },
            2,
        ),
        (
            Rod {
                devices: vec![(1e-3, [90.0, 12.0, 10.0])],
                ..rod()
            },
            2,
        ),
        (
            Rod {
                devices: vec![],
                forces: vec![[0.0, 400.0, 0.0]],
                ..rod()
            },
            4,
        ),
        (
            Rod {
                devices: pair([1e-3; 2]),
                coarse: Some(near),
                ..rod()
            },
            4,
        ),
        (
            Rod {
                devices: pair([1e-3; 2]),
                on_mesh: true,
                ..rod()
            },
            4,
        ),
    ] {
        let share = Rod {
            // Cubes twice as large have to fit between the planes as well.
            cell: if one.coarse.is_some() { 2.5 } else { 10.0 / 3.0 },
            chosen: both.clone(),
            parameters: Parameters {
                volume_fraction: 0.3,
                max_iterations: 24,
                ..PARAMETERS
            },
            ..one
        };
        on(4, |cx| {
            let (rows, run) = share.go(cx);
            let mut all = Rod {
                chosen: vec![],
                ..share.clone()
            };
            if share.coarse.is_none() {
                // With a design of the whole to begin with, all of it is computed.
                all.from = Some(all.start(cx, |pull| pull).unwrap().job().state().clone());
                all.chosen = share.chosen.clone();
            }
            let (expected, whole) = all.go(cx);
            let cells = |run: &Run| run.job().state().design.len();
            assert_eq!(copies * cells(&run), cells(&whole));
            for (a, b) in rows.iter().zip(&expected) {
                // What the searches leave open grows from one design to the next.
                let off = if a.number <= 4 { 1e-4 } else { 1e-2 };
                close(a.frequency.unwrap(), b.frequency.unwrap(), off);
            }
        });
    }
}

/// Two equal devices at places that are images of each other, of which one is on half the end only
#[test]
fn devices_on_other_faces_do_not_fit_a_plane() {
    let cells = |is_half: bool| {
        let one = Rod {
            devices: vec![(1e-3, [90.0, 10.0, 0.0]), (1e-3, [90.0, 10.0, 20.0])],
            chosen: vec![Turn::mirror(2)],
            ..rod()
        };
        let surface = open("", &text(&cuboid([0.0; 3], one.size, 2))).unwrap().surface;
        let half = where_all(&surface, |p| p[0] == one.size[0] && p[2] <= 10.0);
        let is_first = std::cell::Cell::new(true);
        let on_faces = |mut pull| {
            if let FaceCondition::Force { triangles, .. } = &mut pull
                && is_first.replace(false)
                && is_half
            {
                triangles.clone_from(&half);
            }
            pull
        };
        on(4, |cx| one.start(cx, on_faces).unwrap().job().state().design.len())
    };
    assert_eq!(cells(true), 2 * cells(false));
}

/// The plane between y and z divides these tetrahedra, but across it a movement need not be kept or reversed.
#[test]
fn a_plane_across_the_axes_does_not_divide_the_part() {
    let one = Rod {
        devices: vec![],
        cut: Some(Cut::Tetrahedra),
        chosen: vec![Turn::diagonal([1, 2], false)],
        ..rod()
    };
    let cells = on(4, |cx| one.start(cx, |pull| pull).unwrap().job().state().design.len());
    assert_eq!(cells, 6 * 8 * 2 * 2);
}

/// Up to version 1.15 the whole part was computed.
#[test]
fn a_saved_run_of_the_whole_goes_on() {
    let rows = |rod: &Rod| {
        on(4, |cx| {
            let (rows, run) = rod.go(cx);
            (rows, run.job().state().clone())
        })
    };
    let until = |max_iterations| Parameters {
        volume_fraction: 0.3,
        max_iterations,
        ..PARAMETERS
    };
    let (_, saved) = rows(&Rod {
        parameters: until(5),
        ..rod()
    });
    let cells = saved.design.len();
    let (after, state) = rows(&Rod {
        from: Some(saved),
        chosen: vec![Turn::mirror(1)],
        parameters: until(8),
        ..rod()
    });
    assert_eq!((after.len(), state.design.len()), (3, cells));
}

/// With a device, though no force acts
#[test]
fn cubes_near_the_material_are_enough() {
    let one = light(Rod {
        chosen: vec![Turn::mirror(1)],
        coarse: Some(Coarse {
            iterations: 20,
            near: Some(5.0),
        }),
        parameters: Parameters {
            max_iterations: 80,
            ..PARAMETERS
        },
        ..rod()
    });
    on(4, |cx| {
        let (rows, run) = one.go(cx);
        let last = rows.last().unwrap();
        assert!(
            last.finished_frequency.unwrap() > 0.9 * 150.0 && last.volume < 0.3,
            "{last:?}"
        );
        assert!(run.job().state().design.contains(&0.0));
    });
}

/// What is stiffest against its own weight is a lump beside the support, which a limit that is never reached must not ask for.
#[test]
fn its_own_weight_takes_no_more_material() {
    let [without, with] = [false, true].map(|weighs| {
        let one = light(Rod {
            cell: 10.0 / 3.0,
            weighs,
            parameters: Parameters {
                max_displacement: weighs.then_some(0.1),
                ..PARAMETERS
            },
            ..rod()
        });
        on(4, |cx| one.go(cx).0.last().unwrap().volume)
    });
    assert!(with < 1.1 * without, "{without} {with}");
}

/// A force on a face that is held stresses nothing, so no material could carry it better.
#[test]
fn a_force_that_does_nothing_takes_no_material() {
    let one = Rod {
        cell: 10.0 / 3.0,
        plane: true,
        on_mesh: true,
        devices: vec![],
        forces: vec![[0.0, 1.0, 0.0]],
        parameters: Parameters {
            least_frequency: Some(5e3),
            max_stress: Some(1.0),
            max_iterations: 40,
            ..PARAMETERS
        },
        ..rod()
    };
    on(4, |cx| {
        let last = *one.go(cx).0.last().unwrap();
        assert!(last.stress == Some(0.0) && last.volume < 0.1, "{last:?}");
    });
}

/// The work of the forces there shows less than a solution as rough as it is enough for the compliance otherwise.
#[test]
fn a_slender_rod_becomes_fast() {
    let one = Rod {
        size: [400.0, 2.0, 2.0],
        cell: 1.0,
        devices: vec![(1e-7, [400.0, 1.0, 1.0])],
        forces: vec![[0.0, 0.0, 1.0]],
        parameters: Parameters {
            volume_fraction: 0.5,
            filter_radius: 1.5,
            max_iterations: 4,
            ..PARAMETERS
        },
        ..rod()
    };
    on(4, |cx| {
        let rows = one.go(cx).0;
        assert!(rows[3].frequency > rows[0].frequency, "{rows:?}");
    });
}

#[test]
fn a_device_beside_the_part_is_refused() {
    let away = |pull| FaceCondition::Within {
        spot: Spot::Ball {
            center: [80.0, 100.0, 0.0],
            radius: 1.0,
        },
        condition: Box::new(pull),
    };
    for on_mesh in [false, true] {
        let one = Rod {
            on_mesh,
            forces: vec![[0.0, 1.0, 0.0]],
            devices: vec![DEVICE; 2],
            ..rod()
        };
        let why = on(1, |cx| one.start(cx, away).err().unwrap().to_string());
        assert!(why.starts_with("mass 1: its circle"), "{why}");
    }
}

#[test]
fn a_device_where_the_part_is_held_is_refused() {
    let one = rod();
    let held = end(&open("", &text(&cuboid([0.0; 3], one.size, 2))).unwrap().surface, 0.0);
    let there = |pull| match pull {
        FaceCondition::Force { force, per, aim, .. } => FaceCondition::Force {
            triangles: held.clone(),
            force,
            per,
            aim,
        },
        other => other,
    };
    let why = on(1, |cx| one.start(cx, there).err().unwrap().to_string());
    assert!(why.starts_with("all masses are on faces that are held"), "{why}");
}

#[test]
fn a_load_case_cannot_name_a_device() {
    let one = Rod {
        forces: vec![[0.0, 1.0, 0.0]],
        together: vec![vec![1, 2]],
        ..rod()
    };
    let why = on(1, |cx| one.start(cx, |pull| pull).err().unwrap().to_string());
    assert!(why.starts_with("load 1: condition 3"), "{why}");
}

/// J. Du, N. Olhoff, Struct. Multidiscip. Optim. 34 (2007), 91-110: a beam of 8 × 1 that is held at both ends, with half of the material
#[test]
fn a_plane_beam_becomes_fast() {
    let beam = Rod {
        size: [80.0, 10.0, 0.5],
        cell: 0.5,
        plane: true,
        chosen: vec![Turn::mirror(0), Turn::mirror(1)],
        devices: vec![],
        parameters: Parameters {
            volume_fraction: 0.5,
            filter_radius: 1.0,
            beta_interval: 15,
            max_iterations: 50,
            ..PARAMETERS
        },
        ..rod()
    };
    on(4, |cx| {
        let (rows, _) = beam.go(cx);
        let even = 146.1 * (YOUNG / DENSITY / 1e7).sqrt() / 10.0 / (2.0 * std::f64::consts::PI);
        let [first, last] = [rows[0], rows[49]].map(|row| row.frequency.unwrap());
        close(first, even, 0.01);
        assert!(last > 2.5 * first, "{last} {first}");
    });
}
