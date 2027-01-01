//! Where a limited stress may be higher: close to supports and loads.

mod support;

use support::*;
use topo_core::discretization::{Grid, place};
use topo_core::job::{CancelWord, Context, JobError, Status};
use topo_core::opt::Iteration;
use topo_core::pool::NativePool;
use topo_core::problem::{Material, Parameters};
use topo_core::symmetry::Turn;
use topo_geom::Surface;
use topo_geom::place::{FaceCondition, Held, Per};
use topo_geom::run::{PartInGrid, Stage, Start};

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

fn run(radius: f64, chosen: Vec<Turn>, coarse: Option<usize>) -> Result<Vec<Iteration>, JobError> {
    let (surface, conditions) = beam(1.0);
    let part = PartInGrid {
        surface,
        volume: None,
        grid: grid(1.0, 0.5),
        material: Material {
            young: 1000.0,
            poisson: 0.3,
        },
        conditions,
        together: vec![],
        chosen,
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
        max_stress: Some(60.0),
        conservatism: None,
        bending_modes: false,
    };
    let start = Start {
        parameters,
        from: None,
        coarse,
        for_evaluation: false,
    };
    with(|cx| {
        let mut stage = Stage::Part(part, start);
        let mut run = loop {
            stage = match stage.next(cx)? {
                Stage::Running(run) => break run,
                next => next,
            };
        };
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
