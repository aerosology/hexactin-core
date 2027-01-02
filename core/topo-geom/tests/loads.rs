//! Forces of a part that do not all act together: each load is what it would be alone.

mod support;

use support::*;
use topo_core::job::{CancelWord, Context, JobError};
use topo_core::opt::Stress;
use topo_core::pool::NativePool;
use topo_core::problem::{Aim, Material, Parameters};
use topo_core::symmetry::Turn;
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

/// Displacement and stress at each node of the grid
type Shown = (Vec<[f32; 3]>, Vec<[f32; 1]>);

/// The full part under each load
struct Outcome {
    effects: Vec<Vec<Effect>>,
    compliances: Vec<f64>,
    shown: Vec<Shown>,
    computed: usize,
}

fn effects(
    part: Part,
    conditions: Vec<FaceCondition>,
    together: Vec<Vec<usize>>,
) -> Result<(Vec<Vec<Effect>>, Vec<f64>), JobError> {
    outcome(part, conditions, together, &[], vec![]).map(|all| (all.effects, all.compliances))
}

/// On a grid that is `planned` for these symmetries
fn outcome(
    part: Part,
    conditions: Vec<FaceCondition>,
    together: Vec<Vec<usize>>,
    planned: &[Turn],
    chosen: Vec<Turn>,
) -> Result<Outcome, JobError> {
    with(|cx| {
        let grid = match &part.volume {
            Some(volume) => sampling_grid(&part.surface, volume)?,
            None => plan(&part.surface, 1.0, planned, false, cx)?.grid,
        };
        let part = PartInGrid {
            surface: part.surface,
            volume: part.volume,
            grid,
            material: STEEL,
            conditions,
            together,
            weights: vec![],
            worst: false,
            swinging: None,
            chosen,
            mirror_each: true,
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
            coarse: None,
            for_evaluation: true,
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
        let (mut all, mut shown) = (vec![], vec![]);
        for load in 0..run.job().loads() {
            let solid = run
                .job_mut()
                .solid(cx, 0.4, load)?
                .expect("a part that carries its load");
            all.push(run.effects(&solid, 0.4, load)?);
            let mut there = (vec![[0.0; 3]; run.nodes()], vec![[0.0]; run.nodes()]);
            run.read(solid.displacement.as_chunks().0, load, &mut there.0)?;
            run.read(solid.stress.as_chunks().0, load, &mut there.1)?;
            shown.push(there);
        }
        Ok(Outcome {
            effects: all,
            compliances: found.compliances.iter().map(|(compliance, _)| *compliance).collect(),
            shown,
            computed: cells,
        })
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
    others.zip(alone).for_each(|((_, one), other)| alike(one, other));
}

fn alike(one: &Effect, other: &Effect) {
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
        (Effect::None, Effect::None) => {}
        _ => panic!("{one:?} {other:?}"),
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

fn weight(force: Vec3) -> FaceCondition {
    FaceCondition::BodyForce { force }
}

/// One in no load acts with every load.
#[test]
fn a_body_force_acts_in_the_loads_that_name_it() {
    let size = [12.0, 4.0, 5.0];
    let beam = || open("", &text(&cuboid([0.0; 3], size, 2))).unwrap();
    let mesh = || {
        let at = |p: Vec3| [0, 1, 2].map(|d| p[d] * size[d]);
        open("", &bricks([12, 4, 4], Cut::Hexahedra, false, at)).unwrap()
    };
    for part in [&beam as &dyn Fn() -> Part, &mesh] {
        let surface = part().surface;
        let held = FaceCondition::Fixed {
            triangles: on(&surface, 0, 0.0),
            components: [true; 3],
        };
        let pull = force(on(&surface, 0, 12.0), DOWN);
        let [own, other, common] = [[0.0, 0.2, 0.0], [0.5, 0.0, 0.0], [0.0, 0.0, -0.1]].map(weight);
        let all = vec![pull.clone(), own.clone(), held.clone(), other.clone(), common.clone()];
        let together = vec![vec![0, 1], vec![3], vec![0]];
        let found = outcome(part(), all.clone(), together, &[], vec![]).unwrap();
        let alone = [
            vec![pull.clone(), own, held.clone(), common.clone()],
            vec![held.clone(), other, common.clone()],
            vec![pull, held, common],
        ];
        for (n, conditions) in alone.into_iter().enumerate() {
            let expected = outcome(part(), conditions, vec![], &[], vec![]).unwrap();
            close(found.compliances[n], expected.compliances[0], 1e-9);
            let displacements = [&found.shown[n], &expected.shown[0]].map(|(u, _)| u.as_flattened());
            let largest = displacements[1].iter().fold(0.0, |most: f32, u| most.max(u.abs()));
            let mut pairs = displacements[0].iter().zip(displacements[1]);
            assert!(pairs.all(|(a, b)| (a - b).abs() < 1e-5 * largest));
        }
        // All in one load act as they do without any.
        let one = outcome(part(), all.clone(), vec![vec![0, 1, 3, 4]], &[], vec![]).unwrap();
        let usual = outcome(part(), all, vec![], &[], vec![]).unwrap();
        close(one.compliances[0], usual.compliances[0], 1e-9);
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
    let with_weight = |together: Vec<Vec<usize>>, force: Vec3| refusal(together, vec![weight(force)], None);
    assert_eq!(with_weight(vec![vec![1, 2], vec![3]], DOWN), "");
    assert!(
        with_weight(vec![vec![1, 2], vec![3]], [0.0; 3]).contains("load 2: condition 4 is no force, or one of zero")
    );
    assert!(with_weight(vec![vec![1, 2, 3], vec![]], DOWN).contains("load 2: there is no load"));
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

const ALONG: Vec3 = [80.0, 0.0, 0.0];

/// Fixed at one end and pulled at the other one, with springs on the sides, and the three loads apart. If it `weighs`, each has a
/// body force along its own.
fn pulled(surface: &Surface, length: f64, weighs: bool) -> (Vec<FaceCondition>, Vec<Vec<usize>>) {
    let spring = FaceCondition::Spring {
        triangles: where_all(surface, |p| p[1] < 1e-6 || p[1] > 4.0 - 1e-6),
        stiffness: [20.0, 50.0, 30.0],
        per: Per::Total,
    };
    let fixed = FaceCondition::Fixed {
        triangles: on(surface, 0, 0.0),
        components: [true; 3],
    };
    let end = on(surface, 0, length);
    let mut conditions = vec![fixed, spring];
    conditions.extend([DOWN, ASIDE, ALONG].map(|pull| force(end.clone(), pull)));
    if !weighs {
        return (conditions, vec![vec![2], vec![3], vec![4], vec![4, 2]]);
    }
    conditions.extend([DOWN, ASIDE, ALONG].map(|pull| weight(pull.map(|f| 0.005 * f))));
    (conditions, vec![vec![2, 5], vec![3, 6], vec![4, 7], vec![4, 2, 5]])
}

#[test]
fn a_share_shows_the_same_where_each_load_has_a_mirroring_of_its_own() {
    let size = [12.0, 4.0, 5.0];
    let beam = || open("", &text(&cuboid([0.0; 3], size, 2))).unwrap();
    let mesh = || {
        let at = |p: Vec3| [0, 1, 2].map(|d| p[d] * size[d]);
        open("", &bricks([12, 4, 4], Cut::Hexahedra, false, at)).unwrap()
    };
    let (y, z) = (Turn::mirror(1), Turn::mirror(2));
    for (part, weighs) in [
        (&beam as &dyn Fn() -> Part, false),
        (&beam, true),
        (&mesh, false),
        (&mesh, true),
    ] {
        let (conditions, together) = pulled(&part().surface, 12.0, weighs);
        // The last load is reversed and kept at once across z.
        for (count, chosen) in [(4, vec![y]), (3, vec![z]), (3, vec![y, z])] {
            let together = together[..count].to_vec();
            let of = |own: Vec<Turn>| outcome(part(), conditions.clone(), together.clone(), &chosen, own).unwrap();
            let (whole, share) = (of(vec![]), of(chosen.clone()));
            assert_eq!(share.computed << chosen.len(), whole.computed);
            for load in 0..count {
                close(share.compliances[load], whole.compliances[load], 1e-6);
                let effects = share.effects[load].iter().zip(&whole.effects[load]);
                effects.for_each(|(one, other)| alike(one, other));
                let largest = |values: &[f32]| values.iter().fold(0.0, |most: f32, x| most.max(x.abs()));
                let far = |a: &[f32], b: &[f32]| largest(&a.iter().zip(b).map(|(a, b)| a - b).collect::<Vec<_>>());
                let ((u, stress), (v, other)) = (&share.shown[load], &whole.shown[load]);
                assert!(far(u.as_flattened(), v.as_flattened()) < 1e-5 * largest(v.as_flattened()));
                assert!(far(stress.as_flattened(), other.as_flattened()) < 1e-4 * largest(other.as_flattened()));
            }
        }
    }
    // Together with the others, the load that fits no mirroring leaves the whole.
    let (conditions, together) = pulled(&beam().surface, 12.0, false);
    let whole = outcome(beam(), conditions, together, &[z], vec![z]).unwrap();
    assert_eq!(whole.computed, 12 * 4 * 6);
}

#[test]
fn a_mirroring_may_differ_between_the_loads_but_not_within_one() {
    let surface = open("", &text(&cuboid([0.0; 3], [12.0, 4.0, 5.0], 2))).unwrap().surface;
    let (held, end) = (pulled(&surface, 12.0, false).0[..2].to_vec(), on(&surface, 0, 12.0));
    // Each load with its forces, and a weight
    let found = |loads: &[&[Vec3]], weight: Vec3| {
        let (mut all, mut together) = (held.clone(), vec![]);
        for pulls in loads {
            together.push((all.len()..all.len() + pulls.len()).collect());
            all.extend(pulls.iter().map(|pull| force(end.clone(), *pull)));
        }
        if weight != [0.0; 3] {
            all.push(FaceCondition::BodyForce { force: weight });
        }
        with(|cx| symmetries(&surface, &all, &together, cx)).unwrap()[..3].to_vec()
    };
    use Allowed::{ByAll, ByEach, ByPart, Reversing};
    let none = [0.0; 3];
    assert_eq!(found(&[&[DOWN], &[ASIDE], &[ALONG]], none), [ByPart, ByEach, ByEach]);
    assert_eq!(found(&[&[DOWN], &[ASIDE, ALONG]], none), [ByPart, ByPart, ByEach]);
    assert_eq!(found(&[&[DOWN], &[DOWN, ALONG]], none), [ByPart, ByAll, ByPart]);
    assert_eq!(found(&[&[DOWN]], none), [ByPart, ByAll, Reversing]);
    // It acts with every load, so each of them has to go on as it does.
    let down = [0.0, 0.0, -1.0];
    assert_eq!(found(&[&[DOWN], &[ASIDE]], down), [ByPart, ByPart, ByPart]);
    assert_eq!(found(&[&[DOWN], &[ALONG]], down), [ByPart, ByAll, ByPart]);
    assert_eq!(found(&[&[DOWN], &[ALONG]], none), [ByPart, ByAll, ByEach]);

    // Each has its own one.
    let apart = |weights: [Vec3; 3]| {
        let mut all = held.clone();
        all.extend([DOWN, ASIDE, ALONG].map(|pull| force(end.clone(), pull)));
        all.extend(weights.map(weight));
        let together = [vec![2, 5], vec![3, 6], vec![4, 7]];
        with(|cx| symmetries(&surface, &all, &together, cx)).unwrap()[..3].to_vec()
    };
    let aside = [0.0, 1.0, 0.0];
    assert_eq!(apart([down, aside, [1.0, 0.0, 0.0]]), [ByPart, ByEach, ByEach]);
    assert_eq!(apart([down, aside, down]), [ByPart, ByEach, ByPart]);
    assert_eq!(apart([aside, down, down]), [ByPart, ByPart, ByPart]);

    // What a bolt holds differs between a load and its opposite.
    let plate = open("", &text(&tile(10.0, 4.0, 6.0))).unwrap().surface;
    let bolt = FaceCondition::Bolt {
        triangles: where_all(&plate, |p| ((p[0] - 10.0).hypot(p[1] - 10.0) - 4.0).abs() < 0.1),
        head: Some(12.0),
        ends: [true; 2],
    };
    let end = on(&plate, 0, 20.0);
    let all = [bolt, force(end.clone(), DOWN), force(end, ASIDE)];
    let found = with(|cx| symmetries(&plate, &all, &[vec![1], vec![2]], cx)).unwrap();
    assert_eq!(found[1], ByPart);
}

#[test]
fn a_force_beside_its_faces_belongs_to_its_load_and_has_its_symmetry() {
    let size = [12.0, 4.0, 5.0];
    let beam = || open("", &text(&cuboid([0.0; 3], size, 2))).unwrap();
    let mesh = || {
        let at = |p: Vec3| [0, 1, 2].map(|d| p[d] * size[d]);
        open("", &bricks([12, 4, 4], Cut::Hexahedra, false, at)).unwrap()
    };
    let y = Turn::mirror(1);
    for part in [&beam as &dyn Fn() -> Part, &mesh] {
        let surface = part().surface;
        let beside = |side: f64, at: Vec3, force: Vec3| FaceCondition::ForceAt {
            triangles: where_all(&surface, |p| p[1] == side),
            force,
            at,
        };
        let fixed = FaceCondition::Fixed {
            triangles: on(&surface, 0, 0.0),
            components: [true; 3],
        };
        let found = |all: &[FaceCondition], together: &[Vec<usize>]| {
            with(|cx| symmetries(&surface, all, together, cx)).unwrap()[1]
        };
        // One on each side, then both pulled aside, where a mirroring reverses them
        let pair = |force: Vec3| [(0.0, -3.0), (4.0, 7.0)].map(|(side, y)| beside(side, [9.0, y, 8.0], force));
        let mut all = vec![fixed.clone()];
        all.extend(pair(DOWN));
        assert_eq!(found(&all, &[]), Allowed::ByAll);
        all.extend(pair(ASIDE));
        let together = vec![vec![1, 2], vec![3, 4]];
        assert_eq!(found(&all, &together), Allowed::ByEach);
        let of = |own: Vec<Turn>| outcome(part(), all.clone(), together.clone(), &[y], own).unwrap();
        let (whole, share) = (of(vec![]), of(vec![y]));
        assert_eq!(2 * share.computed, whole.computed);
        for load in 0..2 {
            close(share.compliances[load], whole.compliances[load], 1e-6);
            let all = share.effects[load].iter().zip(&whole.effects[load]);
            all.for_each(|(one, other)| alike(one, other));
            // As it would be alone
            let mut own = vec![fixed.clone()];
            own.extend(pair([DOWN, ASIDE][load]));
            let (_, alone) = effects(part(), own, vec![]).unwrap();
            close(alone[0], whole.compliances[load], 1e-6);
        }
        // The same faces and forces, but the places are no images of each other.
        let apart = [
            fixed.clone(),
            beside(0.0, [9.0, -3.0, 8.0], DOWN),
            beside(4.0, [9.0, 7.5, 8.0], DOWN),
        ];
        assert_eq!(found(&apart, &[]), Allowed::ByPart);
    }
}

/// A body that nothing holds matters only where a load has a body force in the end.
#[test]
fn body_forces_that_cancel_each_other_are_none() {
    let size = [12.0, 4.0, 4.0];
    let boxes = || {
        open(
            "",
            &text(&[cuboid([0.0; 3], size, 2), cuboid([0.0, 8.0, 0.0], size, 2)].concat()),
        )
        .unwrap()
    };
    let mesh = || {
        // The cells in the middle are left out.
        let at = |p: Vec3| [0, 1, 2].map(|d| p[d] * [12.0, 12.0, 4.0][d]);
        let whole = String::from_utf8(bricks([12, 3, 2], Cut::Hexahedra, false, at)).unwrap();
        let (points, cells) = whole.split_once("CELLS 72 648\n").unwrap();
        let own = |(n, line)| (n / 12 % 3 != 1).then_some(line);
        let cells: Vec<&str> = cells.lines().take(72).enumerate().filter_map(own).collect();
        let kinds = "12\n".repeat(48);
        let text = format!("{points}CELLS 48 432\n{}\nCELL_TYPES 48\n{kinds}", cells.join("\n"));
        open("", text.as_bytes()).unwrap()
    };
    for part in [&boxes as &dyn Fn() -> Part, &mesh] {
        let surface = part().surface;
        let first = |x: f64| where_all(&surface, |p| (p[0] - x).abs() < 1e-6 && p[1] < 5.0);
        let held = FaceCondition::Fixed {
            triangles: first(0.0),
            components: [true; 3],
        };
        let pull = force(first(12.0), DOWN);
        let bare = effects(part(), vec![held.clone(), pull.clone()], vec![]).unwrap().1;
        let all = [vec![held, pull], [0.1, -0.1].map(|f| weight([0.0, 0.0, f])).to_vec()].concat();
        close(effects(part(), all.clone(), vec![]).unwrap().1[0], bare[0], 1e-9);
        let refused = effects(part(), all, vec![vec![1, 2], vec![1, 3]])
            .err()
            .unwrap()
            .to_string();
        assert!(refused.contains("has weight, but nothing holds it"), "{refused}");
    }
}
