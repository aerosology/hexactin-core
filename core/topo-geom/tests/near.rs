//! Runs that after their start with large cubes compute only the small ones near the material.

mod support;

use support::*;
use topo_core::job::{CancelWord, Context, JobError, Status};
use topo_core::opt::{Iteration, Kept, State};
use topo_core::pool::NativePool;
use topo_core::problem::{Material, Parameters, Zone};
use topo_core::symmetry::Turn;
use topo_geom::place::{FaceCondition, Per, plan};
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
    volume_fraction: 0.2,
    penalty: 3.0,
    epsilon: 1e-6,
    filter_radius: 1.5,
    move_limit: 0.1,
    beta_interval: 12,
    beta_max: 8.0,
    max_iterations: 60,
    tolerance: 1e-5,
    max_compliance: None,
    max_displacement: None,
    max_stress: None,
    least_frequency: None,
    conservatism: None,
    bending_modes: false,
    solver_tolerance: None,
};
const SIZE: [f64; 3] = [40.0, 6.0, 30.0];

/// A beam held at one end and pushed down at the other, of which one length is `unit`.
struct Case {
    unit: f64,
    cell: f64,
    /// Whether the end stays solid
    solid: bool,
    chosen: Vec<Turn>,
    /// Also pushed aside, and the worse of both loads counts
    worst: bool,
    parameters: Parameters,
    /// With large cubes
    first: usize,
    near: Option<f64>,
    from: Option<State>,
    keeps_best: bool,
    kept: Option<Kept>,
}

const PLAIN: Case = Case {
    unit: 1.0,
    cell: 1.0,
    solid: true,
    chosen: vec![],
    worst: false,
    parameters: PARAMETERS,
    first: 20,
    near: Some(3.0),
    from: None,
    keeps_best: false,
    kept: None,
};

impl Case {
    fn start(self, cx: &Context<'_>) -> Result<Box<Run>, JobError> {
        let unit = self.unit;
        let size = SIZE.map(|x| x * unit);
        let surface = open("", &text(&cuboid([0.0; 3], size, 2))).unwrap().surface;
        let end = |at: f64| where_all(&surface, |p| (p[0] - at).abs() < 1e-6 * unit);
        let force = |force| FaceCondition::Force {
            triangles: end(size[0]),
            force,
            per: Per::Total,
            aim: None,
        };
        let mut conditions = vec![
            FaceCondition::Fixed {
                triangles: end(0.0),
                components: [true; 3],
            },
            force([0.0, 0.0, -100.0]),
        ];
        let mut together = vec![];
        if self.worst {
            conditions.push(force([0.0, 40.0, 0.0]));
            together = vec![vec![1], vec![2]];
        }
        if self.solid {
            conditions.push(FaceCondition::Zone {
                triangles: end(size[0]),
                depth: unit,
                straight: false,
                zone: Zone::Solid,
            });
        }
        let grid = plan(&surface, self.cell * unit, &self.chosen, true, cx)?.grid;
        let part = PartInGrid {
            surface,
            volume: None,
            grid,
            material: Material {
                young: 1000.0,
                poisson: 0.3,
            },
            conditions,
            weights: vec![1.0; together.len()],
            worst: self.worst,
            swinging: None,
            together,
            chosen: self.chosen,
            mirror_each: false,
            half: [None; 3],
        };
        let start = Start {
            parameters: Parameters {
                filter_radius: self.parameters.filter_radius * unit,
                ..self.parameters
            },
            from: self.from,
            keeps_best: self.keeps_best,
            kept: self.kept,
            coarse: Some(Coarse {
                iterations: self.first,
                near: self.near.map(|reach| reach * unit),
            }),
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
        ..own.clone()
    }
}

/// The share of the cells that are computed
fn share(run: &Run) -> f64 {
    let design = &run.job().state().design;
    design.iter().filter(|x| **x > 0.0).count() as f64 / design.len() as f64
}

#[test]
fn it_ends_as_stiff_as_the_whole_part_with_a_share_of_the_cells() {
    let run = |near, threads, chosen| {
        on(threads, |cx| {
            let mut run = Case { near, chosen, ..PLAIN }.start(cx).unwrap();
            let rows = go(&mut run, cx, 60);
            (rows, share(&run), state(&run))
        })
    };
    let (rows, share, last) = run(Some(3.0), 4, vec![]);
    let (whole, all, _) = run(None, 4, vec![]);
    assert_eq!(rows.len(), 60);
    assert!(rows[..20] == whole[..20] && all == 1.0);
    assert!((0.25..0.65).contains(&share), "{share}");
    close(rows[59].compliance, whole[59].compliance, 0.02);
    // Of the whole part
    close(rows[59].volume, 0.2, 0.02);
    assert_eq!(run(Some(3.0), 1, vec![]), (rows.clone(), share, last));
    let (half, of_half, _) = run(Some(3.0), 4, vec![Turn::mirror(1)]);
    close(half[59].compliance, rows[59].compliance, 1e-3);
    // Its grid is wider by two rows, as it has to be divided by four along y.
    close(2.0 * of_half * (40.0 * 4.0 * 30.0), share * (40.0 * 6.0 * 30.0), 0.03);
}

#[test]
fn what_is_far_enough_away_to_be_everything_changes_nothing() {
    on(4, |cx| {
        // Without the change of β at the start of the small cubes
        let [all, whole] = [Some(100.0), None].map(|near| {
            let parameters = Parameters {
                beta_max: 1.0,
                max_iterations: 24,
                ..PARAMETERS
            };
            let case = Case {
                near,
                parameters,
                ..PLAIN
            };
            let mut run = case.start(cx).unwrap();
            go(&mut run, cx, 24);
            (run.job().last().unwrap(), share(&run))
        });
        assert_eq!([all.1, whole.1], [1.0; 2]);
        close(all.0.compliance, whole.0.compliance, 1e-3);
    });
}

#[test]
fn neither_the_unit_nor_the_mesh_decides_the_result() {
    let end = |unit, cell, near| {
        on(4, |cx| {
            let mut run = Case {
                unit,
                cell,
                near,
                ..PLAIN
            }
            .start(cx)
            .unwrap();
            (go(&mut run, cx, 60)[59].compliance, share(&run))
        })
    };
    let one = end(1.0, 1.0, Some(3.0));
    let scaled = end(1000.0, 1.0, Some(3.0));
    close(1000.0 * scaled.0, one.0, 1e-5);
    assert_eq!(scaled.1, one.1);
    let fine = end(1.0, 0.5, Some(3.0));
    close(fine.0, one.0, 0.08);
    close(fine.0, end(1.0, 0.5, None).0, 0.02);
    close(fine.1, one.1, 0.1);
}

/// Before, at and after the change to the small cubes, and when what is near is determined anew; also with the method of moving asymptotes.
#[test]
fn a_saved_design_goes_on_where_it_was() {
    let light = Parameters {
        volume_fraction: 1.0,
        max_displacement: Some(3.0),
        beta_interval: 6,
        ..PARAMETERS
    };
    on(4, |cx| {
        // Of two loads that are about equally bad, the rounding of the solver soon decides which one counts.
        let cases = [
            (false, PARAMETERS, 20, 44, 1e-4, &[13, 20, 21, 40][..]),
            (false, light, 20, 26, 1e-3, &[13, 20, 21]),
            (true, PARAMETERS, 12, 36, 1e-2, &[30, 31]),
        ];
        for (worst, parameters, first, last, close, stops) in cases {
            let case = || Case {
                worst,
                first,
                parameters: Parameters {
                    max_iterations: last,
                    ..parameters
                },
                ..PLAIN
            };
            let mut whole = case().start(cx).unwrap();
            go(&mut whole, cx, last);
            assert!(share(&whole) < 0.9, "{worst} {}", share(&whole));
            for &at in stops {
                let mut before = case().start(cx).unwrap();
                go(&mut before, cx, at);
                let from = Some(state(&before));
                let mut rest = Case { from, ..case() }.start(cx).unwrap();
                let rows = go(&mut rest, cx, last);
                assert_eq!(rows[0].number, at + 1);
                let pairs = state(&rest).design.into_iter().zip(state(&whole).design);
                let far = pairs.fold(0.0, |most: f64, (a, b)| most.max((a - b).abs()));
                assert!(far < close, "{worst} {last} from {at}: {far}");
            }
        }
    });
}

#[test]
fn the_small_cubes_begin_with_a_small_beta() {
    on(4, |cx| {
        let parameters = Parameters {
            beta_interval: 5,
            ..PARAMETERS
        };
        let mut run = Case { parameters, ..PLAIN }.start(cx).unwrap();
        let beta: Vec<f64> = go(&mut run, cx, 31).iter().map(|row| row.beta).collect();
        assert_eq!([4, 9, 14, 20, 24, 29].map(|i| beta[i]), [2.0, 4.0, 8.0, 2.0, 4.0, 8.0]);
    });
}

/// After one iteration nothing is dense enough to count as material, so the load hangs on nothing.
#[test]
fn where_the_material_holds_nothing_the_whole_part_is_computed() {
    on(4, |cx| {
        let case = Case {
            first: 1,
            solid: false,
            ..PLAIN
        };
        let mut run = case.start(cx).unwrap();
        go(&mut run, cx, 3);
        assert_eq!(share(&run), 1.0);
        go(&mut run, cx, 60);
        assert!(share(&run) < 0.65, "{}", share(&run));
    });
}

/// Before they are thick again, the cells are determined anew. What was computed shows well enough what goes where.
#[test]
fn struts_that_turn_thin_do_not_bring_the_whole_part_back() {
    on(4, |cx| {
        let mut before = PLAIN.start(cx).unwrap();
        go(&mut before, cx, 50);
        assert!(share(&before) < 0.65, "{}", share(&before));
        let mut from = state(&before);
        let computed: Vec<bool> = from.design.iter().map(|x| *x > 0.0).collect();
        for (cell, x) in from.design.iter_mut().enumerate() {
            if (15..20).contains(&(cell % 40)) {
                *x = x.min(0.1);
            }
        }
        let mut run = Case {
            from: Some(from),
            ..PLAIN
        }
        .start(cx)
        .unwrap();
        go(&mut run, cx, 51);
        let now = state(&run).design;
        assert!(computed.iter().zip(&now).all(|(before, x)| !before || *x > 0.0));
        assert!(
            share(&run) < share(&before) + 0.05,
            "{} {}",
            share(&run),
            share(&before)
        );
    });
}

#[test]
fn the_best_design_outlives_a_change_of_what_is_computed() {
    on(4, |cx| {
        let case = Case {
            keeps_best: true,
            parameters: Parameters {
                volume_fraction: 1.0,
                max_displacement: Some(3.0),
                beta_interval: 4,
                max_iterations: 60,
                ..PARAMETERS
            },
            ..PLAIN
        };
        let mut run = case.start(cx).unwrap();
        let mut before: Option<Kept> = None;
        for until in 21..=60 {
            go(&mut run, cx, until);
            let kept = run.job().kept().cloned();
            if let (Some(before), Some(kept)) = (&before, &kept) {
                let [a, b] = [before, kept].map(|kept| kept.iteration);
                assert!(a == b || b.beta > a.beta || b.volume <= a.volume);
            }
            assert!(before.is_none() || kept.is_some());
            before = kept;
        }
        assert!(before.is_some());
    });
}

#[test]
fn a_reach_below_the_filter_radius_is_refused() {
    on(1, |cx| {
        for near in [1.4, 0.0, -1.0, f64::NAN, f64::INFINITY] {
            let case = Case {
                near: Some(near),
                ..PLAIN
            };
            let refused = case.start(cx).err().unwrap().to_string();
            assert!(refused.contains("filter radius 1.5"), "{refused}");
        }
    });
}

/// The derivatives of two designs count for the worst of several loads. Without any change between them the update would hardly move.
#[test]
fn the_small_cubes_begin_with_large_steps() {
    on(4, |cx| {
        let mut run = Case { worst: true, ..PLAIN }.start(cx).unwrap();
        let rows = go(&mut run, cx, 23);
        assert!(rows[20..].iter().all(|row| row.change > 0.09), "{:?}", &rows[20..]);
    });
}

/// A strut of it may be gone from the design by the time the cells are determined anew.
#[test]
fn the_best_design_is_analyzed_with_all_its_cells() {
    on(4, |cx| {
        let parameters = Parameters {
            volume_fraction: 1.0,
            max_displacement: Some(3.0),
            beta_interval: 4,
            max_iterations: 52,
            ..PARAMETERS
        };
        let case = || Case {
            keeps_best: true,
            near: Some(1.5),
            parameters,
            ..PLAIN
        };
        let farthest = |run: &mut Run| {
            run.job_mut().show_kept();
            let solid = run.job_mut().solid(cx, 0.5, 0).unwrap().unwrap();
            solid.displacement.iter().fold(0.0, |most: f64, u| most.max(u.abs()))
        };
        let mut run = case().start(cx).unwrap();
        go(&mut run, cx, 50);
        let mut from = state(&run);
        let kept = run.job().kept().cloned();
        let before = farthest(&mut run);
        for (cell, x) in from.design.iter_mut().enumerate() {
            let [i, k] = [cell % 40, cell / (40 * 6)];
            if (15..25).contains(&i) && k >= 15 && *x > 0.0 {
                *x = 1e-12;
            }
        }
        let number = kept.as_ref().unwrap().iteration.number;
        let mut run = Case {
            from: Some(from),
            kept,
            ..case()
        }
        .start(cx)
        .unwrap();
        go(&mut run, cx, 51);
        assert_eq!(run.job().kept().unwrap().iteration.number, number);
        close(farthest(&mut run), before, 1e-3);
    });
}

/// Then the small ones begin before the iterations for the large ones are over, and nothing but the design tells.
#[test]
fn a_run_whose_large_cubes_ended_early_goes_on_with_the_same_cells() {
    on(4, |cx| {
        let case = || Case {
            first: 50,
            parameters: Parameters {
                tolerance: 0.07,
                max_iterations: 60,
                ..PARAMETERS
            },
            ..PLAIN
        };
        let mut whole = case().start(cx).unwrap();
        let rows = go(&mut whole, cx, 60);
        assert!(
            share(&whole) < 0.9 && rows.len() < 50,
            "{} {}",
            share(&whole),
            rows.len()
        );
        let mut before = case().start(cx).unwrap();
        go(&mut before, cx, 12);
        assert!(state(&before).iterations == 12 && share(&before) == 1.0 && before.contact().is_empty());
        let from = Some(state(&before));
        let mut rest = Case { from, ..case() }.start(cx).unwrap();
        assert_eq!(go(&mut rest, cx, 60).last().unwrap().number, rows.len());
        close(share(&rest), share(&whole), 1e-2);
    });
}

/// Several loads with a limit for the stress of each
#[test]
fn it_ends_as_light_and_safe_as_the_whole_part_for_each_load() {
    on(4, |cx| {
        let case = || Case {
            worst: true,
            keeps_best: true,
            parameters: Parameters {
                volume_fraction: 1.0,
                max_stress: Some(40.0),
                beta_interval: 10,
                max_iterations: 90,
                ..PARAMETERS
            },
            ..PLAIN
        };
        let end = |near| {
            let mut run = Case { near, ..case() }.start(cx).unwrap();
            go(&mut run, cx, 90);
            (run.job().kept().unwrap().iteration, share(&run))
        };
        let ((near, share), (whole, _)) = (end(Some(3.0)), end(None));
        assert!(share < 0.9, "{share}");
        assert!(near.stress.unwrap() <= 40.0 && whole.stress.unwrap() <= 40.0);
        close(near.volume, whole.volume, 0.03);
    });
}
