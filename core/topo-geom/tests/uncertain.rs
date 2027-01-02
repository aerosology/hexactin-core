//! Parts with forces of uncertain direction, of which a symmetry leaves a share to compute.

mod support;

use support::*;
use topo_core::job::{CancelWord, Context, Status};
use topo_core::opt::State;
use topo_core::pool::NativePool;
use topo_core::problem::{Aim, Material, Parameters};
use topo_core::symmetry::{Loads, Turn};
use topo_geom::body_fitted;
use topo_geom::place::{FaceCondition, Per, plan, sampling_grid};
use topo_geom::run::{Coarse, PartInGrid, Run, Stage, Start};

fn with<T>(threads: usize, run: impl FnOnce(&Context<'_>) -> T) -> T {
    let (pool, cancel) = (NativePool::new(threads).unwrap(), CancelWord::new());
    run(&Context {
        pool: &pool,
        cancel: &cancel,
        id: 1,
    })
}

#[derive(Clone)]
struct Case {
    on_mesh: bool,
    unit: f64,
    cell: f64,
    chosen: Vec<Turn>,
    half: [Option<Loads>; 3],
    weight: f64,
    coarse: Option<usize>,
    for_evaluation: bool,
}

const CASE: Case = Case {
    on_mesh: false,
    unit: 1.0,
    cell: 1.0,
    chosen: vec![],
    half: [None; 3],
    weight: 0.0,
    coarse: None,
    for_evaluation: false,
};
const LAST: usize = 12;

impl Case {
    /// A beam held at one end. The force on the other one may point anywhere, that on its top turns around the axis of the beam.
    fn start(&self, from: Option<State>, cx: &Context<'_>) -> Box<Run> {
        let unit = self.unit;
        let size = [18.0, 6.0, 8.0].map(|x| x * unit);
        let mut surface = open("", &text(&cuboid([0.0; 3], size, 2))).unwrap().surface;
        let mut volume = None;
        // The grid of the whole is the one that its share is taken from.
        let mirrored = [1, 2].map(Turn::mirror);
        let grid = if self.on_mesh {
            let corners = |t: &[u32; 3]| t.map(|p| surface.points[p as usize]);
            let triangles: Vec<Triangle> = surface.triangles.iter().map(corners).collect();
            let fitted = body_fitted(&open("", &binary(&triangles)).unwrap(), 30.0, self.cell * unit, cx).unwrap();
            surface = fitted.part.surface;
            volume = fitted.part.volume;
            sampling_grid(&surface, volume.as_ref().unwrap()).unwrap()
        } else {
            plan(&surface, self.cell * unit, &mirrored, self.coarse.is_some(), cx)
                .unwrap()
                .grid
        };
        let side = |d: usize, at: f64| where_all(&surface, |p| (p[d] - at).abs() < 1e-5 * unit);
        let force = |triangles, force, aim| FaceCondition::Force {
            triangles,
            force,
            per: Per::Total,
            aim: Some(aim),
        };
        let conditions = vec![
            FaceCondition::Fixed {
                triangles: side(0, 0.0),
                components: [true; 3],
            },
            force(side(0, size[0]), [0.0, 0.0, -100.0], Aim::Any),
            force(
                [side(2, size[2]), side(2, 0.0)].concat(),
                [0.0, 0.0, -80.0],
                Aim::Around { normal: 0, angle: 30.0 },
            ),
            FaceCondition::BodyForce {
                force: [0.0, 0.0, -self.weight / unit.powi(3)],
            },
        ];
        let part = PartInGrid {
            surface,
            volume,
            grid,
            material: Material {
                young: 1000.0,
                poisson: 0.3,
            },
            conditions,
            together: vec![],
            weights: vec![],
            worst: false,
            swinging: None,
            chosen: self.chosen.clone(),
            mirror_each: false,
            half: self.half,
        };
        let parameters = Parameters {
            volume_fraction: 0.4,
            penalty: 3.0,
            epsilon: 1e-6,
            filter_radius: 2.0 * unit,
            move_limit: 0.05,
            beta_interval: 4,
            beta_max: 4.0,
            max_iterations: LAST,
            tolerance: 1e-9,
            max_compliance: None,
            max_displacement: None,
            max_stress: None,
            least_frequency: None,
            conservatism: Some(0.6),
            bending_modes: false,
            solver_tolerance: None,
        };
        let mut stage = Stage::Part(
            part,
            Start {
                parameters,
                from,
                keeps_best: false,
                kept: None,
                coarse: self.coarse.map(|iterations| Coarse { iterations, near: None }),
                for_evaluation: self.for_evaluation,
            },
        );
        loop {
            stage = match stage.next(cx).unwrap() {
                Stage::Running(run) => return run,
                next => next,
            };
        }
    }

    /// The compliances of the iterations after `from` until `last`, and where that leads
    fn run(&self, from: Option<State>, last: usize, threads: usize) -> (Vec<f64>, State) {
        with(threads, |cx| {
            let mut run = self.start(from, cx);
            let mut compliances = vec![];
            while run.job().state().iterations < last {
                let before = run.job().state().iterations;
                let status = run.step(cx).unwrap();
                let now = run.job().last().filter(|i| i.number > before);
                compliances.extend(now.map(|i| i.compliance));
                if status == Status::Done {
                    break;
                }
            }
            let own = run.job().state();
            let state = State {
                design: run.per_cell(&own.design).unwrap().into_owned(),
                contact: run.contact().to_vec(),
                asymptotes: run.per_cell(&own.asymptotes).unwrap().into_owned(),
                finished: vec![],
                ..*own
            };
            (compliances, state)
        })
    }
}

fn all_close(a: &[f64], b: &[f64], by: f64) {
    assert!(a.len() == b.len() && !a.is_empty());
    for (a, b) in a.iter().zip(b) {
        close(a / b, 1.0, by);
    }
}

fn mirrors(axes: &[usize]) -> Vec<Turn> {
    axes.iter().map(|axis| Turn::mirror(*axis)).collect()
}

/// In any unit, with any size of the cells and number of threads
#[test]
fn a_share_gives_the_same_part() {
    for (on_mesh, cell, weight) in [
        (false, 1.0, 0.0),
        (false, 1.4, 0.05),
        (true, 2.0, 0.05),
        (true, 1.5, 0.0),
    ] {
        let whole = Case {
            on_mesh,
            cell,
            weight,
            ..CASE
        };
        let (compliances, state) = whole.run(None, LAST, 3);
        for axes in [&[1][..], &[2], &[1, 2]] {
            let share = Case {
                chosen: mirrors(axes),
                ..whole.clone()
            };
            let (own, its) = share.run(None, LAST, 3);
            assert_eq!(its.design.len() << axes.len(), state.design.len());
            all_close(&own, &compliances, 1e-5);
            assert_eq!(share.run(None, LAST, 1).0, own);
            let small = Case { unit: 1e-3, ..share };
            // Force squared by stiffness and length. The points of a mesh move a little when its file is rounded.
            let small: Vec<f64> = small.run(None, LAST, 3).0.iter().map(|c| c * 1e-3).collect();
            all_close(&small, &own, if on_mesh { 1e-3 } else { 1e-5 });
        }
    }
}

/// Up to version 1.5 the whole was computed.
#[test]
fn a_saved_design_of_the_whole_goes_on_in_the_share() {
    for (on_mesh, weight, coarse) in [
        (false, 0.0, None),
        (false, 0.05, Some(6)),
        (true, 0.05, None),
        (true, 0.0, None),
    ] {
        let whole = Case {
            on_mesh,
            weight,
            coarse,
            cell: 2.0,
            ..CASE
        };
        let share = Case {
            chosen: mirrors(&[1, 2]),
            ..whole.clone()
        };
        let (compliances, last) = whole.run(None, LAST, 2);
        for at in [3, 8] {
            let (_, saved) = whole.run(None, at, 2);
            assert_eq!(saved.asymptotes.is_empty(), weight == 0.0);
            let (rest, state) = share.run(Some(saved), LAST, 2);
            all_close(&rest, &compliances[at..], 1e-4);
            assert_eq!(4 * state.design.len(), last.design.len());
        }
    }
}

/// Its designs have as many cells as before the share was computed.
#[test]
fn an_optimizer_outside_still_has_the_whole() {
    for on_mesh in [false, true] {
        let cells = |chosen: &[usize], for_evaluation| {
            let case = Case {
                on_mesh,
                cell: 2.0,
                chosen: mirrors(chosen),
                for_evaluation,
                ..CASE
            };
            with(2, |cx| case.start(None, cx).job().zones().len())
        };
        let whole = cells(&[], true);
        assert_eq!([cells(&[1], true), 2 * cells(&[1], false)], [whole; 2]);
    }
}

/// For forces from outside, the force as entered acts beside them.
#[test]
fn a_half_for_itself_can_be_placed() {
    for like in [Loads::Kept, Loads::Reversed] {
        let case = Case {
            half: [None, Some(like), None],
            ..CASE
        };
        let cells = |case: &Case| with(2, |cx| case.start(None, cx).job().zones().len());
        assert_eq!(2 * cells(&case), cells(&CASE));
    }
}
