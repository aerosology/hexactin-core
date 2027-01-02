//! Runs that start with cubes twice as large, and those that compute a share of a mesh.

mod support;

use std::cell::RefCell;
use std::rc::Rc;
use support::*;
use topo_core::accelerator::{Accelerator, Answer, System};
use topo_core::job::{CancelWord, Context, JobError, Status};
use topo_core::opt::{Iteration, Kept, State};
use topo_core::pool::NativePool;
use topo_core::problem::{Material, Parameters, Zone};
use topo_core::symmetry::Turn;
use topo_geom::Surface;
use topo_geom::body_fitted;
use topo_geom::place::{FaceCondition, Per, coarser, plan, sampling_grid};
use topo_geom::run::{Coarse, PartInGrid, Run, Stage, Start};

fn on<T>(threads: usize, run: impl FnOnce(&Context<'_>) -> T) -> T {
    let (pool, cancel) = (NativePool::new(threads).unwrap(), CancelWord::new());
    run(&Context {
        pool: &pool,
        cancel: &cancel,
        id: 1,
    })
}

const PARAMETERS: Parameters = Parameters {
    volume_fraction: 0.4,
    penalty: 3.0,
    epsilon: 1e-6,
    filter_radius: 2.0,
    move_limit: 0.05,
    beta_interval: 10,
    beta_max: 4.0,
    max_iterations: 24,
    tolerance: 1e-5,
    max_compliance: None,
    max_displacement: None,
    max_stress: None,
    least_frequency: None,
    conservatism: None,
    bending_modes: false,
    solver_tolerance: None,
};

/// A beam held at one end and pushed down at the other, of which one length is `unit`.
fn beam(unit: f64) -> (Surface, Vec<FaceCondition>) {
    let size = [24.0, 6.0, 9.0].map(|x| x * unit);
    let surface = open("", &text(&cuboid([0.0; 3], size, 2))).unwrap().surface;
    let end = |at: f64| where_all(&surface, |p| (p[0] - at).abs() < 1e-6 * unit);
    let conditions = vec![
        FaceCondition::Fixed {
            triangles: end(0.0),
            components: [true; 3],
        },
        FaceCondition::Force {
            triangles: end(size[0]),
            force: [0.0, 0.0, -100.0],
            per: Per::Total,
            aim: None,
        },
        FaceCondition::Zone {
            triangles: end(size[0]),
            depth: 2.0 * unit,
            straight: false,
            zone: Zone::Solid,
        },
    ];
    (surface, conditions)
}

struct Case {
    unit: f64,
    cell: f64,
    chosen: Vec<Turn>,
    more: Vec<FaceCondition>,
    /// The worst of these loads counts, if there are any, or with a limited stress each of them.
    together: Vec<Vec<usize>>,
    parameters: Parameters,
    coarse: Option<usize>,
    from: Option<State>,
    keeps_best: bool,
    kept: Option<Kept>,
}

impl Case {
    fn new(coarse: Option<usize>) -> Self {
        Self {
            unit: 1.0,
            cell: 1.0,
            chosen: vec![],
            more: vec![],
            together: vec![],
            parameters: PARAMETERS,
            coarse,
            from: None,
            keeps_best: false,
            kept: None,
        }
    }

    fn start(self, cx: &Context<'_>) -> Result<Box<Run>, JobError> {
        let (surface, mut conditions) = beam(self.unit);
        conditions.extend(self.more);
        let cell = self.cell * self.unit;
        let grid = plan(&surface, cell, &self.chosen, self.coarse.is_some(), cx)?.grid;
        let part = PartInGrid {
            surface,
            volume: None,
            grid,
            material: Material {
                young: 1000.0,
                poisson: 0.3,
            },
            conditions,
            weights: vec![1.0; self.together.len()],
            worst: !self.together.is_empty(),
            swinging: None,
            together: self.together,
            chosen: self.chosen,
            mirror_each: false,
            half: [None; 3],
        };
        let start = Start {
            parameters: Parameters {
                filter_radius: self.parameters.filter_radius * self.unit,
                ..self.parameters
            },
            from: self.from,
            keeps_best: self.keeps_best,
            kept: self.kept,
            coarse: self.coarse.map(|iterations| Coarse { iterations, near: None }),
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
}

/// Until the run ends or has done so many iterations.
fn go(run: &mut Run, cx: &Context<'_>, until: usize) -> Vec<Iteration> {
    let mut rows: Vec<Iteration> = vec![];
    while run.job().state().iterations < until {
        let status = run.step(cx).unwrap();
        let last = run.job().last();
        rows.extend(last.filter(|i| rows.last().is_none_or(|before| before.number < i.number)));
        if status == Status::Done {
            break;
        }
    }
    rows
}

fn state(run: &Run) -> State {
    let own = run.job().state();
    State {
        design: run.per_cell(&own.design).unwrap().into_owned(),
        contact: run.contact().to_vec(),
        asymptotes: run.per_cell(&own.asymptotes).unwrap().into_owned(),
        finished: own.finished.clone(),
        iterations: own.iterations,
        beta: own.beta,
    }
}

fn density(run: &Run) -> Vec<f32> {
    let mut shown = vec![0.0; run.nodes()];
    run.read(run.job().physical().as_chunks::<1>().0, 0, shown.as_chunks_mut::<1>().0)
        .unwrap();
    shown
}

#[test]
fn a_grid_for_it_has_one_with_cubes_twice_as_large_in_the_same_place() {
    let (surface, _) = beam(1.0);
    let grid = |chosen: &[Turn], coarse| on(1, |cx| plan(&surface, 1.0, chosen, coarse, cx)).unwrap().grid;
    assert_eq!(grid(&[], false).cells, [24, 6, 9]);
    assert!(coarser(&grid(&[], false), &[]).is_none());
    let fine = grid(&[], true);
    let coarse = coarser(&fine, &[]).unwrap();
    assert_eq!((fine.cells, coarse.cells), ([24, 6, 10], [12, 3, 5]));
    assert_eq!((coarse.size, coarse.origin), ([2.0; 3], fine.origin));
    // Half of the large cubes on each side of the plane
    let halved = [Turn::mirror(1)];
    assert!(coarser(&fine, &halved).is_none());
    assert_eq!(grid(&halved, true).cells, [24, 8, 10]);
}

#[test]
fn it_reports_every_iteration_and_ends_close_to_the_run_with_small_cubes() {
    for chosen in [vec![], vec![Turn::mirror(1)]] {
        let run = |coarse, threads| {
            let case = Case {
                chosen: chosen.clone(),
                ..Case::new(coarse)
            };
            on(threads, |cx| {
                let mut run = case.start(cx).unwrap();
                let rows = go(&mut run, cx, 24);
                (rows, density(&run), state(&run))
            })
        };
        let (rows, shown, state) = run(Some(14), 2);
        assert_eq!(
            rows.iter().map(|i| i.number).collect::<Vec<_>>(),
            (1..=24).collect::<Vec<_>>()
        );
        assert_eq!(
            rows.iter().map(|i| i.beta).collect::<Vec<_>>(),
            run(None, 2).0.iter().map(|i| i.beta).collect::<Vec<_>>()
        );
        close(rows[23].compliance, run(None, 2).0[23].compliance, 0.03);
        close(rows[23].volume, 0.4, 0.01);
        assert_eq!(run(Some(14), 1), (rows, shown, state));
    }
}

#[test]
fn neither_the_unit_nor_the_mesh_decides_the_result() {
    let end = |unit, cell| {
        let case = Case {
            unit,
            cell,
            ..Case::new(Some(14))
        };
        on(4, |cx| go(&mut case.start(cx).unwrap(), cx, 24)[23].compliance)
    };
    // At the same force and Young's modulus the movement goes with 1 / length.
    let one = end(1.0, 1.0);
    close(1000.0 * end(1000.0, 1.0), one, 1e-6);
    close(end(1.0, 0.5), one, 0.03);
}

/// The densities of the large cubes, shown at the nodes of the small ones.
#[test]
fn the_page_sees_the_whole_fine_grid_at_any_time() {
    on(2, |cx| {
        for chosen in [vec![], vec![Turn::mirror(1)]] {
            let rows = if chosen.is_empty() { 7 } else { 9 };
            let case = Case {
                chosen,
                ..Case::new(Some(8))
            };
            let mut run = case.start(cx).unwrap();
            go(&mut run, cx, 8);
            let before = density(&run);
            assert_eq!(before.len(), 25 * rows * 11);
            assert_eq!(state(&run).design.len(), 24 * 10 * if rows == 7 { 6 } else { 4 });
            let at = |i: usize, j: usize, k: usize| f64::from(before[i + 25 * (j + rows * k)]);
            close(at(5, 2, 4), 0.5 * (at(4, 2, 4) + at(6, 2, 4)), 1e-6);
            close(at(4, 3, 4), 0.5 * (at(4, 2, 4) + at(4, 4, 4)), 1e-6);
            let solid = run
                .job_mut()
                .solid(cx, 0.2, 0)
                .unwrap()
                .expect("a part that carries its load");
            let mut moved = vec![[0.0; 3]; run.nodes()];
            run.read(solid.displacement.as_chunks::<3>().0, 0, &mut moved).unwrap();
            let down = |i: usize| -f64::from(moved[i + 25 * (2 + rows * 4)][2]);
            assert!(
                down(0).abs() < 1e-3 * down(24) && down(12) < down(24),
                "{} {}",
                down(12),
                down(24)
            );
            close(down(23), 0.5 * (down(22) + down(24)), 1e-5);
            // The step that changes the cubes changes the densities little.
            go(&mut run, cx, 9);
            let after = density(&run);
            assert_eq!(after.len(), before.len());
            let far: f64 = before.iter().zip(&after).map(|(a, b)| f64::from((a - b).abs())).sum();
            let mean = far / before.len() as f64;
            assert!(mean > 0.0 && mean < 0.15, "{mean}");
        }
    });
}

/// With the asymptotes of a mechanism, the contact of a bolt and a limited displacement as well.
#[test]
fn a_saved_design_goes_on_where_it_was() {
    let mechanism = || {
        let (surface, _) = beam(1.0);
        let top = where_all(&surface, |p| p[2] == 9.0 && p[0] >= 12.0);
        let case = Case::new(Some(8));
        Case {
            more: vec![
                FaceCondition::Output {
                    triangles: top.clone(),
                    direction: [1.0, 0.0, 0.0],
                },
                FaceCondition::Spring {
                    triangles: top,
                    stiffness: [10.0; 3],
                    per: Per::Total,
                },
            ],
            parameters: Parameters {
                max_compliance: Some(1000.0),
                max_iterations: 12,
                ..PARAMETERS
            },
            ..case
        }
    };
    let plain = || Case {
        parameters: Parameters {
            max_iterations: 12,
            ..PARAMETERS
        },
        ..Case::new(Some(8))
    };
    let light = || Case {
        parameters: Parameters {
            volume_fraction: 1.0,
            max_displacement: Some(3.0),
            beta_interval: 3,
            beta_max: 8.0,
            max_iterations: 12,
            ..PARAMETERS
        },
        ..Case::new(Some(8))
    };
    let worst = || {
        let (surface, _) = beam(1.0);
        let force = FaceCondition::Force {
            triangles: where_all(&surface, |p| p[0] == 24.0),
            force: [0.0, 70.0, 0.0],
            per: Per::Total,
            aim: None,
        };
        Case {
            more: vec![force],
            together: vec![vec![1], vec![3]],
            ..plain()
        }
    };
    let safe = || Case {
        parameters: Parameters {
            max_displacement: None,
            max_stress: Some(40.0),
            ..light().parameters
        },
        ..worst()
    };
    on(2, |cx| {
        for case in [&plain as &dyn Fn() -> Case, &mechanism, &light, &worst, &safe] {
            let mut whole = case().start(cx).unwrap();
            go(&mut whole, cx, 12);
            for at in [5, 8, 10] {
                let mut first = case().start(cx).unwrap();
                go(&mut first, cx, at);
                let from = Some(state(&first));
                let mut rest = Case { from, ..case() }.start(cx).unwrap();
                let rows = go(&mut rest, cx, 12);
                assert_eq!(rows[0].number, at + 1);
                let (a, b) = (state(&rest), state(&whole));
                let far = a
                    .design
                    .iter()
                    .zip(&b.design)
                    .fold(0.0, |most: f64, (a, b)| most.max((a - b).abs()));
                assert!(far < 1e-4, "from {at}: {far}");
            }
        }
    });
}

/// On the half that is computed, and not before the small cubes
#[test]
fn the_best_design_is_one_of_the_small_cubes() {
    let case = |coarse, most| Case {
        chosen: vec![Turn::mirror(1)],
        parameters: Parameters {
            volume_fraction: 1.0,
            max_displacement: Some(3.5),
            beta_interval: 4,
            beta_max: 128.0,
            max_iterations: most,
            ..PARAMETERS
        },
        keeps_best: true,
        ..Case::new(coarse)
    };
    on(4, |cx| {
        for (coarse, most) in [(None, 60), (Some(20), 33)] {
            let mut run = case(coarse, most).start(cx).unwrap();
            let mut rows = go(&mut run, cx, most);
            rows.retain(|i| i.beta == 128.0 && i.displacement.is_some_and(|moves| moves <= 3.5));
            let best = rows.iter().min_by(|a, b| a.volume.total_cmp(&b.volume));
            assert!(best.unwrap().number < most && coarse.is_none_or(|coarse| best.unwrap().number > coarse));
            let last = density(&run);
            assert_eq!(run.job_mut().show_kept().as_ref(), best);
            let (shown, kept) = (density(&run), run.job().kept().cloned());
            assert!(shown != last);
            // Going on from there finds nothing better in one iteration.
            let on = Case {
                from: Some(state(&run)),
                kept: kept.clone(),
                ..case(coarse, most + 1)
            };
            let mut on = on.start(cx).unwrap();
            assert_eq!(go(&mut on, cx, most + 1).len(), 1);
            assert!(on.job_mut().show_kept().as_ref() == best && on.job().kept() == kept.as_ref());
            assert_eq!(density(&on), shown);
        }
    });
}

#[test]
fn a_limit_before_the_change_holds_and_can_be_raised() {
    on(2, |cx| {
        let mut whole = Case::new(Some(8)).start(cx).unwrap();
        go(&mut whole, cx, 24);
        let mut run = Case::new(Some(8)).start(cx).unwrap();
        run.set_max_iterations(5);
        assert_eq!(go(&mut run, cx, 24).len(), 5);
        run.set_max_iterations(8);
        assert_eq!(go(&mut run, cx, 24).len(), 3);
        run.set_max_iterations(24);
        assert_eq!(go(&mut run, cx, 24).len(), 16);
        assert_eq!(state(&run), state(&whole));
    });
}

/// A solid zone that only the small cubes can leave small enough
/// A graphics card that takes no system and notes the cells of each one it is offered.
struct Offered(Rc<RefCell<Vec<[usize; 3]>>>);

impl Accelerator for Offered {
    fn set(&mut self, system: &System<'_>) -> bool {
        self.0.borrow_mut().push(system.grids[0].cells);
        false
    }

    fn solve(&mut self, _r: &[Vec<f32>; 3], _x: &mut [Vec<f32>; 3], _goal: f64, _reduction: f64) -> Option<Answer> {
        None
    }
}

#[test]
fn the_small_cubes_take_the_graphics_card_over_from_the_large_ones() {
    let offered = Rc::new(RefCell::new(vec![]));
    on(2, |cx| {
        let mut run = Case::new(Some(4)).start(cx).unwrap();
        run.accelerate(Box::new(Offered(offered.clone())));
        go(&mut run, cx, 6);
    });
    let offered = offered.borrow();
    assert_eq!(offered.first(), Some(&[12, 3, 5]));
    assert_eq!(offered.last(), Some(&[24, 6, 10]));
}

#[test]
fn a_part_that_large_cubes_cannot_hold_starts_with_the_small_ones() {
    let thin = |coarse| {
        let (surface, _) = beam(1.0);
        Case {
            more: vec![FaceCondition::Zone {
                triangles: where_all(&surface, |p| p[2] == 9.0),
                depth: 0.6,
                straight: false,
                zone: Zone::Solid,
            }],
            parameters: Parameters {
                volume_fraction: 0.2,
                max_iterations: 3,
                ..PARAMETERS
            },
            ..Case::new(coarse)
        }
    };
    on(2, |cx| {
        let mut run = thin(Some(2)).start(cx).unwrap();
        go(&mut run, cx, 1);
        assert_eq!(run.job().state().design.len(), 24 * 6 * 10);
    });
}

#[test]
fn what_cannot_be_meant_is_refused() {
    let refused = |case: Case| on(1, |cx| case.start(cx).err().unwrap().to_string());
    assert!(refused(Case::new(Some(0))).contains("at least one"));
    assert!(refused(Case::new(Some(24))).contains("at least one"));
    for coarse in [None, Some(8)] {
        let keeping = Case {
            keeps_best: true,
            ..Case::new(coarse)
        };
        assert!(refused(keeping).contains("can keep its best design"));
    }
}

/// Compliances, cells computed and the density that the page sees in the grid and at the nodes of the mesh, on the mesh along the surface of
/// a round cantilever.
type OnMesh = (Vec<f64>, usize, Vec<f32>, Vec<f32>);

fn on_a_mesh(threads: usize, unit: f64, size: f64, chosen: &[Turn]) -> Result<OnMesh, JobError> {
    on(threads, |cx| {
        let part = open("", &fixture("geometry/round_cantilever.stl")).unwrap();
        let corners = |t: &[u32; 3]| t.map(|p| part.surface.points[p as usize].map(|x| x * unit));
        let scaled: Vec<Triangle> = part.surface.triangles.iter().map(corners).collect();
        let part = body_fitted(&open("", &binary(&scaled)).unwrap(), 30.0, size * unit, cx)?.part;
        let volume = part.volume.unwrap();
        let nodes = volume.mesh.points.len();
        let end = |inside: &dyn Fn(f64) -> bool| where_all(&part.surface, |p| inside(p[0] / unit));
        let conditions = vec![
            FaceCondition::Fixed {
                triangles: end(&|x| x < 1e-3),
                components: [true; 3],
            },
            FaceCondition::Force {
                triangles: end(&|x| x > 42.0),
                force: [0.0, 0.0, -100.0],
                per: Per::Total,
                aim: None,
            },
        ];
        let stage = Stage::Part(
            PartInGrid {
                grid: sampling_grid(&part.surface, &volume)?,
                surface: part.surface,
                volume: Some(volume),
                material: Material {
                    young: 1000.0,
                    poisson: 0.3,
                },
                conditions,
                together: vec![],
                weights: vec![],
                worst: false,
                swinging: None,
                chosen: chosen.to_vec(),
                mirror_each: false,
                half: [None; 3],
            },
            Start {
                parameters: Parameters {
                    filter_radius: 3.0 * unit,
                    max_iterations: 8,
                    ..PARAMETERS
                },
                from: None,
                keeps_best: false,
                kept: None,
                coarse: None,
                for_evaluation: false,
            },
        );
        let mut stage = stage;
        let mut run = loop {
            stage = match stage.next(cx)? {
                Stage::Running(run) => break run,
                next => next,
            };
        };
        let compliances = go(&mut run, cx, 8).iter().map(|i| i.compliance).collect();
        let own = run.on_mesh(run.job().physical().as_chunks::<1>().0, 0)?.unwrap();
        assert_eq!(own.len(), nodes);
        Ok((compliances, state(&run).design.len(), density(&run), own))
    })
}

#[test]
fn a_share_of_a_mesh_along_the_surface_gives_the_same_part() {
    // The force lies in the plane normal to y and points across the one normal to z.
    let both = [Turn::mirror(1), Turn::mirror(2)];
    for size in [2.0, 1.3] {
        let whole = on_a_mesh(2, 1.0, size, &[]).unwrap();
        for (chosen, share) in [(&both[..1], 2), (&both[1..], 2), (&both[..], 4)] {
            let own = on_a_mesh(2, 1.0, size, chosen).unwrap();
            assert_eq!(own.1 * share, whole.1);
            for (a, b) in own.0.iter().zip(&whole.0) {
                assert!((a / b - 1.0).abs() < 1e-5, "{a} {b}");
            }
            for (own, whole) in [(&own.2, &whole.2), (&own.3, &whole.3)] {
                let off = own.iter().zip(whole).map(|(a, b)| (a - b).abs());
                let off = off.fold(0.0, f32::max);
                assert!(off < 2e-3, "{off}");
            }
        }
        let small = on_a_mesh(2, 1e-3, size, &both).unwrap();
        for (a, b) in small.0.iter().zip(&whole.0) {
            // Force squared by stiffness and length. The points of the mesh move a little when the file is rounded.
            assert!((a * 1e-3 / b - 1.0).abs() < 1e-3, "{a} {b}");
        }
    }
    assert_eq!(on_a_mesh(1, 1.0, 1.3, &both), on_a_mesh(3, 1.0, 1.3, &both));
    let refused = on_a_mesh(2, 1.0, 1.3, &[Turn::mirror(0)]).unwrap_err().to_string();
    assert!(refused.contains("symmetry"), "{refused}");
}
