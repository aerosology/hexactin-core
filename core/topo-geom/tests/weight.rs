//! Parts under their own weight: bodies and crumbs, symmetries, several loads, runs that begin with larger cubes, and
//! the result calculated once more.

mod support;

use support::*;
use topo_core::job::{CancelWord, Context, Job, JobError, Status};
use topo_core::opt::Stress;
use topo_core::pool::NativePool;
use topo_core::problem::{Material, Parameters, Zone};
use topo_core::symmetry::Turn;
use topo_geom::Surface;
use topo_geom::place::{Allowed, Effect, FaceCondition, Per, Spot, plan, symmetries};
use topo_geom::recalculate::Recalculation;
use topo_geom::run::{Coarse, PartInGrid, Run, Stage, Start};

type Vec3 = [f64; 3];

const MATERIAL: Material = Material {
    young: 1000.0,
    poisson: 0.0,
};

const PARAMETERS: Parameters = Parameters {
    volume_fraction: 1.0,
    penalty: 3.0,
    epsilon: 1e-6,
    filter_radius: 1.5,
    move_limit: 0.1,
    beta_interval: 6,
    beta_max: 8.0,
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

fn with<T>(run: impl FnOnce(&Context<'_>) -> T) -> T {
    let (pool, cancel) = (NativePool::new(4).unwrap(), CancelWord::new());
    run(&Context {
        pool: &pool,
        cancel: &cancel,
        id: 1,
    })
}

fn surface(triangles: &[Triangle]) -> Surface {
    open("", &text(triangles)).unwrap().surface
}

fn on(surface: &Surface, axis: usize, at: f64) -> Vec<u32> {
    where_all(surface, |p| (p[axis] - at).abs() < 1e-6)
}

fn hold(triangles: Vec<u32>) -> FaceCondition {
    FaceCondition::Fixed {
        triangles,
        components: [true; 3],
    }
}

fn weight(force: Vec3) -> FaceCondition {
    FaceCondition::BodyForce { force }
}

fn push(triangles: Vec<u32>, force: Vec3) -> FaceCondition {
    FaceCondition::Force {
        triangles,
        force,
        per: Per::Total,
        aim: None,
    }
}

/// In cubes with the edge 1, at its last iteration
fn run(
    surface: &Surface,
    conditions: Vec<FaceCondition>,
    parameters: Parameters,
    chosen: &[Turn],
    coarse: Option<usize>,
    together: Vec<Vec<usize>>,
) -> Result<Box<Run>, JobError> {
    with(|cx| {
        let grid = plan(surface, 1.0, chosen, coarse.is_some(), cx)?.grid;
        let part = PartInGrid {
            surface: surface.clone(),
            volume: None,
            grid,
            material: MATERIAL,
            conditions,
            together: together.clone(),
            weights: vec![],
            worst: false,
            swinging: None,
            chosen: chosen.to_vec(),
            mirror_each: false,
            half: [None; 3],
        };
        let start = Start {
            parameters,
            from: None,
            keeps_best: false,
            kept: None,
            coarse: coarse.map(|iterations| Coarse { iterations, near: None }),
            for_evaluation: false,
        };
        let mut stage = Stage::Part(part, start);
        let mut run = loop {
            stage = match stage.next(cx)? {
                Stage::Running(run) => break run,
                next => next,
            };
        };
        if together.is_empty() {
            while run.step(cx)? == Status::Running {}
        }
        Ok(run)
    })
}

/// Where a crumb touches the part at an edge only, a force on it would turn it without end.
/// It ends at 5, so that the cells end at 4 as those of the block alone.
#[test]
fn a_crumb_weighs_nothing_and_a_body_needs_a_support() {
    let block = cuboid([0.0; 3], [4.0; 3], 1);
    let conditions = |both: &Surface, held: bool| {
        let own = (0..12).filter(|t| {
            both.triangles[*t as usize]
                .iter()
                .all(|p| both.points[*p as usize][2] == 0.0)
        });
        let mut all = vec![
            hold(own.collect()),
            FaceCondition::Zone {
                triangles: (0..12).collect(),
                depth: 1.0,
                straight: false,
                zone: Zone::Solid,
            },
            weight([0.3, 0.0, -0.5]),
        ];
        if held {
            all.push(hold(vec![12]));
        }
        all
    };
    let result = |crumb: Vec<Triangle>, held| {
        let both = surface(&[block.clone(), crumb].concat());
        run(&both, conditions(&both, held), PARAMETERS, &[], None, vec![])
    };
    let compliance = |run: Result<Box<Run>, JobError>| {
        let mut run = run.unwrap();
        assert!(with(|cx| run.job_mut().solid(cx, 0.4, 0)).unwrap().is_some());
        run.job().last().unwrap().compliance
    };
    let alone = surface(&block);
    let alone = compliance(run(&alone, conditions(&alone, false), PARAMETERS, &[], None, vec![]));
    close(
        compliance(result(cuboid([4.7, 1.1, 4.7], [0.3; 3], 1), false)),
        alone,
        5e-3,
    );
    let body = cuboid([6.0; 3], [2.0; 3], 1);
    let message = result(body.clone(), false).err().unwrap().to_string();
    assert!(
        message.contains("has weight, but nothing holds it in the x direction"),
        "{message}"
    );
    assert!(compliance(result(body, true)) > alone);
}

#[test]
fn a_symmetry_needs_a_weight_that_has_it_too() {
    let block = surface(&cuboid([0.0; 3], [8.0, 8.0, 4.0], 1));
    let allowed = |force: Vec3| {
        let conditions = [hold(on(&block, 2, 0.0)), weight(force)];
        let found = with(|cx| symmetries(&block, &conditions, &[], cx)).unwrap();
        [found[0], found[1], found[3], found[4], found[11]]
    };
    use Allowed::{ByAll, ByPart, Reversing};
    assert_eq!(allowed([0.0, 0.0, -1.0]), [ByAll; 5]);
    assert_eq!(allowed([2.0, 0.0, 0.0]), [Reversing, ByAll, ByPart, ByPart, ByPart]);
    assert_eq!(allowed([2.0, 2.0, 0.0]), [ByPart, ByPart, ByAll, Reversing, ByPart]);
    assert_eq!(allowed([1.0, 0.0, 1.0]), [ByPart, ByAll, ByPart, ByPart, ByPart]);
}

fn table() -> (Surface, Vec<FaceCondition>) {
    let block = surface(&cuboid([0.0; 3], [16.0, 8.0, 8.0], 4));
    let conditions = vec![
        hold(where_all(&block, |p| p[2] == 0.0 && (p[0] <= 4.0 || p[0] >= 12.0))),
        FaceCondition::Zone {
            triangles: on(&block, 2, 8.0),
            depth: 1.0,
            straight: false,
            zone: Zone::Solid,
        },
        weight([0.0, 0.0, -0.5]),
    ];
    (block, conditions)
}

#[test]
fn a_quarter_and_a_start_with_larger_cubes_come_to_the_same_design() {
    let (block, conditions) = table();
    let parameters = Parameters {
        volume_fraction: 0.4,
        max_iterations: 160,
        ..PARAMETERS
    };
    let last = |chosen: &[Turn], coarse| {
        let run = run(&block, conditions.clone(), parameters, chosen, coarse, vec![]).unwrap();
        let state = run.job().state().design.len();
        (run.job().last().unwrap(), state)
    };
    let (whole, cells) = last(&[], None);
    let (quarter, fewer) = last(&[Turn::mirror(0), Turn::mirror(1)], None);
    assert_eq!(cells, 4 * fewer);
    close(quarter.compliance, whole.compliance, 1e-4);
    let (coarse, _) = last(&[], Some(15));
    close(coarse.compliance, whole.compliance, 1e-4);
    assert!(coarse.number == 160 && coarse.volume < 0.401);
}

#[test]
fn it_acts_with_every_load() {
    let (block, mut conditions) = table();
    conditions.push(push(on(&block, 0, 0.0), [30.0, 0.0, 0.0]));
    conditions.push(push(on(&block, 0, 16.0), [0.0, 20.0, -10.0]));
    let compliances = |conditions: &[FaceCondition], together| {
        let mut run = run(&block, conditions.to_vec(), PARAMETERS, &[], None, together).unwrap();
        let cells = run.job().zones().len();
        let found = with(|cx| run.job_mut().evaluate(cx, vec![1.0; cells], 1.0, Stress::Nothing)).unwrap();
        let compliances = found.compliances.iter().map(|(c, _)| *c);
        compliances.collect::<Vec<_>>()
    };
    let both = compliances(&conditions, vec![vec![3], vec![4]]);
    for (n, compliance) in both.into_iter().enumerate() {
        let mut one = conditions.clone();
        one.remove(4 - n);
        close(compliance, compliances(&one, vec![vec![3]])[0], 1e-6);
    }
}

/// A hanging column: its lower end moves by γ L² / 2E, and the stress is γ z.
#[test]
fn a_result_is_calculated_once_more_under_its_weight() {
    for unit in [1.0, 1e-3] {
        let of_length = |x: f64| x * unit;
        let column = cuboid([0.0; 3], [2.0, 2.0, 8.0].map(of_length), 4);
        // Nothing holds this one, so it weighs nothing.
        let loose = cuboid([5.0, 0.0, 0.0].map(of_length), [2.0; 3].map(of_length), 4);
        let column = surface(&[column, loose].concat());
        let conditions = vec![
            weight([0.0, 0.0, -0.5 / unit]),
            hold(where_all(&column, |p| p[2] == 8.0 * unit)),
        ];
        let made = with(|cx| {
            let grid = plan(&column, 0.5 * unit, &[], false, cx)?.grid;
            let result = column.clone();
            let mut job = Recalculation::new(result, &column, MATERIAL, conditions, 0.5 * unit, grid, cx)?;
            while job.step(cx)? == Status::Running {}
            Ok::<_, JobError>(job.take().unwrap())
        })
        .unwrap();
        for (p, (moved, stress)) in made
            .surface
            .points
            .iter()
            .zip(made.displacement.iter().zip(&made.stress))
        {
            let up = p[2] / unit;
            if p[0] > 3.0 * unit {
                assert!(*stress < 1e-6, "{stress}");
                continue;
            }
            if up < 1e-3 {
                close(moved[2], -0.5 * 8.0 * 8.0 / 2.0 / 1000.0 * unit, 1e-3);
            } else if up < 7.0 {
                close(*stress, 0.5 * up, 0.02);
            }
        }
        let [Effect::None, Effect::Holds { force, .. }] = made.values.effects[..] else {
            panic!("{:?}", made.values.effects);
        };
        close(force[2], 16.0 * unit * unit, 1e-4);
    }
}

#[test]
fn a_weight_needs_numbers_and_no_faces() {
    let (block, conditions) = table();
    let refusal = |condition: FaceCondition| {
        let all = vec![conditions[0].clone(), condition];
        run(&block, all, PARAMETERS, &[], None, vec![])
            .err()
            .unwrap()
            .to_string()
    };
    assert!(refusal(weight([0.0, f64::NAN, 1.0])).contains("condition 2 (body force): the force is not a number"));
    let within = FaceCondition::Within {
        spot: Spot::Ball {
            center: [0.0; 3],
            radius: 1.0,
        },
        condition: Box::new(weight([1.0; 3])),
    };
    assert!(refusal(within).contains("a spot needs faces"));
    assert!(refusal(weight([0.0, 0.0, -1.0])).contains("nothing to carry but its own weight"));
}
