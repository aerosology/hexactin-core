//! Forces of a part that do not all act together: each load is what it would be alone.

mod support;

use support::*;
use topo_core::job::{CancelWord, Context, JobError};
use topo_core::opt::Stress;
use topo_core::pool::NativePool;
use topo_core::problem::{Aim, Material, Parameters};
use topo_geom::place::{Allowed, Effect, FaceCondition, Per, plan, sampling_grid, symmetries};
use topo_geom::run::{PartInGrid, Stage, Start};
use topo_geom::{Part, Surface};

type Vec3 = [f64; 3];

const STEEL: Material = Material {
    young: 210_000.0,
    poisson: 0.3,
};

fn with<T>(run: impl FnOnce(&Context<'_>) -> T) -> T {
    let (pool, cancel) = (NativePool::new(4).unwrap(), CancelWord::new());
    run(&Context {
        pool: &pool,
        cancel: &cancel,
        id: 1,
    })
}

fn on(surface: &Surface, axis: usize, at: f64) -> Vec<u32> {
    where_all(surface, |p| (p[axis] - at).abs() < 1e-6)
}

fn force(triangles: Vec<u32>, force: Vec3) -> FaceCondition {
    FaceCondition::Force {
        triangles,
        force,
        per: Per::Total,
        aim: None,
    }
}

/// The effects under each load on the full part, and the compliances
fn effects(
    part: Part,
    conditions: Vec<FaceCondition>,
    together: Vec<Vec<usize>>,
) -> Result<(Vec<Vec<Effect>>, Vec<f64>), JobError> {
    with(|cx| {
        let grid = match &part.volume {
            Some(volume) => sampling_grid(&part.surface, volume)?,
            None => plan(&part.surface, 1.0, &[], false, cx)?.grid,
        };
        let part = PartInGrid {
            surface: part.surface,
            volume: part.volume,
            grid,
            material: STEEL,
            conditions,
            together,
            chosen: vec![],
            half: [None; 3],
        };
        let parameters = Parameters {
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
            conservatism: None,
            bending_modes: false,
        };
        let start = Start {
            parameters,
            from: None,
            coarse: None,
            for_evaluation: false,
        };
        let mut stage = Stage::Part(part, start);
        let mut run = loop {
            stage = match stage.next(cx)? {
                Stage::Running(run) => break run,
                next => next,
            };
        };
        let cells = run.job().zones().len();
        let found = run.job_mut().evaluate(cx, vec![1.0; cells], 1.0, Stress::Nothing)?;
        let mut all = vec![];
        for load in 0..run.job().loads() {
            let solid = run
                .job_mut()
                .solid(cx, 0.4, load)?
                .expect("a part that carries its load");
            all.push(run.effects(&solid, 0.4, load)?);
        }
        Ok((
            all,
            found.compliances.iter().map(|(compliance, _)| *compliance).collect(),
        ))
    })
}

fn near(a: Vec3, b: Vec3, scale: f64) {
    assert!(
        a.iter().zip(b).all(|(a, b)| (a - b).abs() < 1e-5 * scale),
        "{a:?} {b:?}"
    );
}

/// The same except for the force that only the first list has.
fn same(all: &[Effect], alone: &[Effect], idle: usize) {
    let [Effect::Moved { force, .. }] = all[idle..=idle] else {
        panic!("{all:?}");
    };
    assert_eq!(force, [0.0; 3]);
    let others = all.iter().enumerate().filter(|(n, _)| *n != idle);
    for ((_, one), other) in others.zip(alone) {
        match (one, other) {
            (
                Effect::Moved {
                    displacement: a,
                    force: f,
                    ..
                },
                Effect::Moved {
                    displacement: b,
                    force: g,
                    ..
                },
            ) => {
                near(*a, *b, b.iter().fold(0.0, |most: f64, x| most.max(x.abs())));
                assert_eq!(f, g);
            }
            (
                Effect::Holds {
                    force: a, moment: m, ..
                },
                Effect::Holds {
                    force: b, moment: n, ..
                },
            ) => {
                near(*a, *b, 100.0);
                near(*m, *n, 2000.0);
            }
            _ => panic!("{one:?} {other:?}"),
        }
    }
}

const DOWN: Vec3 = [0.0, 0.0, -100.0];
const ASIDE: Vec3 = [0.0, 60.0, 0.0];

#[test]
fn each_load_of_a_part_is_what_it_would_be_alone() {
    let size = [12.0, 4.0, 5.0];
    let beam = || open("", &text(&cuboid([0.0; 3], size, 2))).unwrap();
    let mesh = || {
        let at = |p: Vec3| [0, 1, 2].map(|d| p[d] * size[d]);
        open("", &bricks([12, 4, 4], Cut::Hexahedra, false, at)).unwrap()
    };
    // Loose bolts through a plate: what they hold with differs between the loads.
    let plate = || open("", &text(&tile(10.0, 4.0, 6.0))).unwrap();
    let fixed = |s: &Surface| FaceCondition::Fixed {
        triangles: on(s, 0, 0.0),
        components: [true; 3],
    };
    let bolt = |s: &Surface| FaceCondition::Bolt {
        triangles: where_all(s, |p| ((p[0] - 10.0).hypot(p[1] - 10.0) - 4.0).abs() < 0.1),
        head: Some(12.0),
        ends: [true; 2],
    };
    type Held<'a> = &'a dyn Fn(&Surface) -> FaceCondition;
    let up = [0.0, 0.0, 60.0];
    let parts: [(&dyn Fn() -> Part, f64, Held<'_>, Vec3); 3] = [
        (&beam, 12.0, &fixed, ASIDE),
        (&mesh, 12.0, &fixed, ASIDE),
        (&plate, 20.0, &bolt, up),
    ];
    for (part, end, held, other) in parts {
        let surface = part().surface;
        let pulls = [DOWN, other].map(|pull| force(on(&surface, 0, end), pull));
        let held = held(&surface);
        let all = vec![pulls[0].clone(), held.clone(), pulls[1].clone()];
        let (both, compliances) = effects(part(), all.clone(), vec![vec![0], vec![2]]).unwrap();
        let (first, a) = effects(part(), vec![pulls[0].clone(), held.clone()], vec![]).unwrap();
        let (second, b) = effects(part(), vec![held, pulls[1].clone()], vec![]).unwrap();
        same(&both[0], &first[0], 2);
        same(&both[1], &second[0], 0);
        close(compliances[0], a[0], 1e-6);
        close(compliances[1], b[0], 1e-6);
        // Both act on the same nodes.
        let (_, together) = effects(part(), all.clone(), vec![vec![0, 2]]).unwrap();
        let (_, as_usual) = effects(part(), all, vec![]).unwrap();
        close(together[0], as_usual[0], 1e-6);
    }
}

#[test]
fn loads_that_cannot_be_meant_are_named() {
    let refusal = |together: Vec<Vec<usize>>, more: Vec<FaceCondition>, aim: Option<Aim>| {
        let part = open("", &text(&cuboid([0.0; 3], [6.0, 4.0, 4.0], 2))).unwrap();
        let mut conditions = vec![
            FaceCondition::Fixed {
                triangles: on(&part.surface, 0, 0.0),
                components: [true; 3],
            },
            FaceCondition::Force {
                triangles: on(&part.surface, 0, 6.0),
                force: DOWN,
                per: Per::Total,
                aim,
            },
            force(on(&part.surface, 0, 6.0), ASIDE),
        ];
        conditions.extend(more);
        effects(part, conditions, together)
            .err()
            .map_or(String::new(), |e| e.to_string())
    };
    let says = |together: Vec<Vec<usize>>, text: &str| {
        let message = refusal(together, vec![], None);
        assert!(message.contains(text), "{message:?} does not say {text:?}");
    };
    assert_eq!(refusal(vec![vec![1], vec![1, 2]], vec![], None), "");
    says(vec![vec![1], vec![0, 2]], "load 2: condition 1 is no force");
    says(vec![vec![1], vec![7]], "load 2: condition 8 is no force");
    says(vec![vec![1, 2], vec![]], "load 2: there is no load");
    says(vec![vec![1], vec![1]], "condition 3 (force) belongs to no load");
    let two = || vec![vec![1], vec![2]];
    assert!(refusal(two(), vec![], Some(Aim::Any)).contains("uncertain direction"));
    let output = FaceCondition::Output {
        triangles: vec![0],
        direction: DOWN,
    };
    let message = refusal(two(), vec![output], None);
    assert!(message.contains("a mechanism can"), "{message}");
}

#[test]
fn a_symmetry_has_to_hold_for_every_load() {
    let surface = open("", &text(&cuboid([0.0; 3], [12.0, 4.0, 4.0], 2))).unwrap().surface;
    let spot = |y: f64, pull: Vec3| {
        let side = where_all(&surface, |p| p[1] == y);
        force(side, pull)
    };
    let conditions = [
        FaceCondition::Fixed {
            triangles: on(&surface, 0, 0.0),
            components: [true; 3],
        },
        spot(0.0, DOWN),
        spot(4.0, DOWN),
    ];
    // Across y
    let found = |together: &[Vec<usize>]| with(|cx| symmetries(&surface, &conditions, together, cx)).unwrap()[1];
    assert_eq!(found(&[]), Allowed::ByAll);
    assert_eq!(found(&[vec![1, 2], vec![2, 1]]), Allowed::ByAll);
    // One at a time they are no longer images of each other in the same load.
    assert_eq!(found(&[vec![1], vec![2]]), Allowed::ByPart);
}
