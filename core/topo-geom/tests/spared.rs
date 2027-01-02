//! Where a limited stress may be higher: close to supports and loads.

mod support;

use support::*;
use topo_core::discretization::{Grid, place};
use topo_core::job::{CancelWord, Context, JobError, Status};
use topo_core::opt::{Iteration, Stress};
use topo_core::pool::NativePool;
use topo_core::problem::{Material, Parameters};
use topo_core::symmetry::Turn;
use topo_geom::place::{FaceCondition, Held, Per, plan, sampling_grid};
use topo_geom::run::{Coarse, PartInGrid, Run, Stage, Start};
use topo_geom::{Surface, Volume, body_fitted};

fn with<T>(run: impl FnOnce(&Context<'_>) -> T) -> T {
    let (pool, cancel) = (NativePool::new(4).unwrap(), CancelWord::new());
    run(&Context {
        pool: &pool,
        cancel: &cancel,
        id: 1,
    })
}

/// A beam of 12 × 4 × 6 `unit`, held at x = 0, pushed at the other end, and between two planes on which it slides
fn beam(unit: f64) -> (Surface, Vec<FaceCondition>) {
    let surface = open("", &text(&cuboid([0.0; 3], [12.0, 4.0, 6.0].map(|x| x * unit), 2)))
        .unwrap()
        .surface;
    let end = |d: usize, at: f64| where_all(&surface, |p| (p[d] - at * unit).abs() < 1e-6 * unit);
    let slides = |at| FaceCondition::Fixed {
        triangles: end(1, at),
        components: [false, true, false],
    };
    let conditions = vec![
        FaceCondition::Fixed {
            triangles: end(0, 0.0),
            components: [true; 3],
        },
        FaceCondition::Force {
            triangles: end(0, 12.0),
            force: [0.0, 0.0, -100.0],
            per: Per::Total,
            aim: None,
        },
        slides(0.0),
        slides(4.0),
    ];
    (surface, conditions)
}

fn grid(unit: f64, cell: f64) -> Grid {
    Grid {
        cells: [12.0, 4.0, 6.0].map(|x: f64| (x / cell) as usize),
        size: [cell * unit; 3],
        origin: [0.0; 3],
    }
}

#[test]
fn near_is_what_lies_close_to_supports_and_loads_but_not_to_planes_the_part_slides_on() {
    for (unit, cell) in [(1.0, 1.0), (1e-3, 1.0), (1e3, 0.5)] {
        let (surface, conditions) = beam(unit);
        let grid = grid(unit, cell);
        let points: Vec<[f64; 3]> = (0..grid.node_count())
            .map(|node| place(grid.cells.map(|c| c + 1), node).map(|i| i as f64 * cell * unit))
            .collect();
        let expected: Vec<bool> = points
            .iter()
            .map(|p| p[0].min(12.0 * unit - p[0]) < 2.2 * unit)
            .collect();
        let (nodes, places) = with(|cx| {
            let held = Held::new(&surface, &conditions, cx).unwrap();
            let nodes = held.near_nodes(&grid, 2.2 * unit, cx).unwrap();
            (nodes, held.near(&points, 2.2 * unit, cx).unwrap())
        });
        assert!(nodes == expected && places == expected, "{unit} {cell}");
    }
}

/// A run with a limit of the stress, or without one for evaluations
fn begin(
    (surface, volume, conditions): (Surface, Option<Volume>, Vec<FaceCondition>),
    grid: Grid,
    radius: f64,
    chosen: Vec<Turn>,
    coarse: Option<usize>,
    max_stress: Option<f64>,
    cx: &Context<'_>,
) -> Result<Box<Run>, JobError> {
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
        chosen,
        mirror_each: false,
        half: [None; 3],
    };
    let parameters = Parameters {
        volume_fraction: 1.0,
        penalty: 3.0,
        epsilon: 1e-6,
        filter_radius: radius,
        move_limit: 0.05,
        beta_interval: 4,
        beta_max: 16.0,
        max_iterations: 16,
        tolerance: 1e-9,
        max_compliance: None,
        max_displacement: None,
        max_stress,
        least_frequency: None,
        conservatism: None,
        bending_modes: false,
        solver_tolerance: None,
    };
    let start = Start {
        parameters,
        from: None,
        keeps_best: false,
        kept: None,
        coarse: coarse.map(|iterations| Coarse { iterations, near: None }),
        for_evaluation: max_stress.is_none(),
    };
    let mut stage = Stage::Part(part, start);
    loop {
        stage = match stage.next(cx)? {
            Stage::Running(run) => return Ok(run),
            next => next,
        };
    }
}

fn run(radius: f64, chosen: Vec<Turn>, coarse: Option<usize>) -> Result<Vec<Iteration>, JobError> {
    let (surface, conditions) = beam(1.0);
    with(|cx| {
        let part = (surface, None, conditions);
        let mut run = begin(part, grid(1.0, 0.5), radius, chosen, coarse, Some(60.0), cx)?;
        let mut rows: Vec<Iteration> = vec![];
        loop {
            let status = run.step(cx)?;
            rows.extend(
                run.job()
                    .last()
                    .filter(|i| rows.last().is_none_or(|r| r.number < i.number)),
            );
            if status == Status::Done {
                return Ok(rows);
            }
        }
    })
}

#[test]
fn a_run_spares_them_on_every_grid() {
    // Everything is closer than this.
    for coarse in [None, Some(6)] {
        let refused = run(7.0, vec![], coarse).unwrap_err().to_string();
        assert!(refused.contains("no place is left"), "{refused}");
    }
    let whole = run(0.8, vec![], None).unwrap();
    let half = run(0.8, vec![Turn::mirror(1)], None).unwrap();
    for (a, b) in whole.iter().zip(&half) {
        let far = a.stress.unwrap() / b.stress.unwrap() - 1.0;
        assert!(far.abs() < 1e-3 && (a.volume - b.volume).abs() < 1e-4, "{a:?} {b:?}");
    }
    let refined = run(0.8, vec![], Some(6)).unwrap();
    assert_eq!(refined.last().unwrap().number, 16);
    assert!(refined.last().unwrap().stress.is_some());
}

/// Each iteration from β = 8 on is evaluated again in a run without a limit, on cubes that the surface cuts and on a mesh. Both start from the
/// full part, so the values are the same to the last bit.
#[test]
fn an_evaluation_spares_what_a_run_with_a_limit_does() {
    for (on_mesh, chosen) in [(false, vec![]), (false, vec![Turn::mirror(1)]), (true, vec![])] {
        let compared = with(|cx| {
            let part = || {
                let (surface, conditions) = beam(1.0);
                if !on_mesh {
                    let grid = plan(&surface, 0.47, &chosen, false, cx).unwrap().grid;
                    return ((surface, None, conditions), grid);
                }
                let part = open("", &text(&cuboid([0.0; 3], [12.0, 4.0, 6.0], 2))).unwrap();
                let fitted = body_fitted(&part, 30.0, 0.8, cx).unwrap().part;
                let end = |d: usize, at: f64| where_all(&fitted.surface, |p| (p[d] - at).abs() < 1e-6);
                let ends = [end(0, 0.0), end(0, 12.0), end(1, 0.0), end(1, 4.0)];
                let mut conditions = conditions;
                for (condition, end) in conditions.iter_mut().zip(ends) {
                    if let FaceCondition::Fixed { triangles, .. } | FaceCondition::Force { triangles, .. } = condition {
                        *triangles = end;
                    }
                }
                let volume = fitted.volume.unwrap();
                let grid = sampling_grid(&fitted.surface, &volume).unwrap();
                ((fitted.surface, Some(volume), conditions), grid)
            };
            let new = |max_stress| {
                let (part, grid) = part();
                begin(part, grid, 0.8, chosen.clone(), None, max_stress, cx).unwrap()
            };
            let (mut limited, mut outside) = (new(Some(60.0)), new(None));
            let cells = outside.job().zones().len();
            let full = vec![1.0; cells];
            outside.job_mut().evaluate(cx, full, 1.0, Stress::Nothing).unwrap();
            let mut compared = 0;
            let mut design = limited.job().state().design.clone();
            while limited.step(cx).unwrap() != Status::Done {
                let next = limited.job().state().design.clone();
                if let Some(iteration) = limited.job().last() {
                    let found = outside
                        .job_mut()
                        .evaluate(cx, design, iteration.beta, Stress::Mean)
                        .unwrap();
                    assert_eq!(found.compliances[0].0, iteration.compliance);
                    // In between the run only estimates the stress of the finished part.
                    if iteration.beta >= 8.0 && iteration.number.is_multiple_of(3) {
                        let highest = outside.job_mut().finished_stress(cx).unwrap();
                        assert_eq!(highest[0], iteration.stress);
                        compared += 1;
                    }
                }
                design = next;
            }
            compared
        });
        assert!(compared > 0);
    }
}
