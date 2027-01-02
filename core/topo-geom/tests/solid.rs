//! Solid parts in the grid against meshes that follow their curves (fixtures/README.md, "Solid parts").

mod support;

use serde_json::Value;
use support::*;
use topo_core::discretization::Grid;
use topo_core::job::{CancelWord, Context, Job, JobError};
use topo_core::opt::{Optimization, State};
use topo_core::pool::NativePool;
use topo_core::problem::{Material, Parameters};
use topo_geom::Surface;
use topo_geom::place::{FaceCondition, Per, place, plan};

fn with<T>(run: impl FnOnce(&Context<'_>) -> T) -> T {
    let (pool, cancel) = (NativePool::new(2).unwrap(), CancelWord::new());
    run(&Context {
        pool: &pool,
        cancel: &cancel,
        id: 1,
    })
}

struct Case {
    surface: Surface,
    material: Material,
    conditions: Vec<FaceCondition>,
    compliance: f64,
}

fn case(name: &str) -> Case {
    let file: Value = serde_json::from_slice(&fixture(&format!("reference/{name}.json"))).unwrap();
    let number = |v: &Value| v.as_f64().unwrap();
    let condition = |c: &Value| {
        let triangles = c["triangles"].as_array().unwrap();
        let triangles = triangles.iter().map(|t| t.as_u64().unwrap() as u32).collect();
        match c["type"].as_str().unwrap() {
            "fixed" => FaceCondition::Fixed {
                triangles,
                components: [0, 1, 2].map(|d| c["components"][d].as_bool().unwrap()),
            },
            "force" => FaceCondition::Force {
                triangles,
                force: [0, 1, 2].map(|d| number(&c["force"][d])),
                per: if c["per"] == "area" { Per::Area } else { Per::Total },
                aim: None,
            },
            other => panic!("{other}"),
        }
    };
    Case {
        surface: open("", &fixture(file["surface"].as_str().unwrap())).unwrap().surface,
        material: Material {
            young: number(&file["material"]["young"]),
            poisson: number(&file["material"]["poisson"]),
        },
        conditions: file["conditions"].as_array().unwrap().iter().map(condition).collect(),
        compliance: number(&file["compliance"]),
    }
}

fn shifted(surface: &Surface, cell: f64, by: f64) -> Grid {
    let grid = with(|cx| plan(surface, cell, &[], false, cx)).unwrap().grid;
    Grid {
        cells: grid.cells.map(|c| c + 1),
        size: grid.size,
        origin: grid.origin.map(|x| x - by * cell),
    }
}

const PARAMETERS: Parameters = Parameters {
    volume_fraction: 1.0,
    penalty: 3.0,
    epsilon: 1e-6,
    filter_radius: 1.0,
    move_limit: 0.02,
    beta_interval: 50,
    beta_max: 128.0,
    max_iterations: 1,
    tolerance: 1e-5,
    max_compliance: None,
    max_displacement: None,
    max_stress: None,
    least_frequency: None,
    conservatism: None,
    bending_modes: false,
    solver_tolerance: None,
};

/// How far the compliance of the solid part is from the reference, in percent; below 0 the part is too stiff.
fn error(case: &Case, cell: f64, by: f64) -> f64 {
    let grid = shifted(&case.surface, cell, by);
    with(|cx| {
        let placed = place(&case.surface, &grid, case.material, &case.conditions, None, cx)?;
        let solid = State {
            design: vec![1.0; grid.cell_count()],
            iterations: 0,
            beta: 1.0,
            contact: vec![],
            asymptotes: vec![],
            finished: vec![],
        };
        let mut run = Optimization::on_cut_grid(&grid, &placed.inside, placed.problem, PARAMETERS, Some(solid))?;
        run.step(cx)?;
        Ok::<_, JobError>(100.0 * (run.last().unwrap().compliance / case.compliance - 1.0))
    })
    .unwrap()
}

fn meets_the_reference(name: &str) {
    let case = case(name);
    let largest = |cell: f64, shifts: &[f64]| {
        let errors: Vec<f64> = shifts.iter().map(|by| error(&case, cell, *by)).collect();
        println!("{name}, cells of {cell}: {errors:.2?} %");
        errors.iter().fold(0.0, |most: f64, e| most.max(e.abs()))
    };
    // Halfway between two borders of cells is the worst place for the cantilever, with cells of any size: it has to be
    // in both lists. At single places finer cells can be worse by a little over 0.1 points, as errors of opposite sign
    // meet in large ones.
    let coarse = largest(1.0, &[0.0, 0.02, 0.2, 0.4, 0.5, 0.8, 0.98]);
    let fine = largest(0.5, &[0.0, 0.02, 0.5]);
    assert!(coarse < 1.0 && fine < 1.0, "{coarse} and {fine} %");
    assert!(fine <= coarse + 0.1, "{fine} % with finer cells after {coarse} %");
}

#[test]
fn a_tube_is_as_stiff_as_on_a_mesh_that_follows_it() {
    meets_the_reference("solid_tube");
}

#[test]
fn a_plate_held_and_pulled_in_its_holes_is_as_stiff_as_on_a_mesh_that_follows_it() {
    meets_the_reference("solid_plate_with_holes");
}

#[test]
fn a_cantilever_loaded_on_its_round_end_is_as_stiff_as_on_a_mesh_that_follows_it() {
    meets_the_reference("solid_round_cantilever");
}
