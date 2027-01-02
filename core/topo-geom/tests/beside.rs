//! A force that acts beside the faces that take it: its sum and moment on the nodes, and a beam it bends.

mod support;

use support::*;
use topo_core::job::{CancelWord, Context, JobError};
use topo_core::opt::Stress;
use topo_core::pool::NativePool;
use topo_core::problem::{Material, Parameters};
use topo_geom::place::{Body, Effect, FaceCondition, Spot, place, place_on_mesh, plan, sampling_grid};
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

fn cross(a: Vec3, b: Vec3) -> Vec3 {
    [0, 1, 2].map(|d| a[(d + 1) % 3] * b[(d + 2) % 3] - a[(d + 2) % 3] * b[(d + 1) % 3])
}

/// Of forces at the nodes, and their moment about a place
fn sums(load: &[f64], about: Vec3, place_of: impl Fn(usize) -> Vec3) -> (Vec3, Vec3) {
    let (mut force, mut moment) = ([0.0; 3], [0.0; 3]);
    for (node, f) in load.as_chunks::<3>().0.iter().enumerate() {
        let p = place_of(node);
        let m = cross([0, 1, 2].map(|d| p[d] - about[d]), *f);
        for d in 0..3 {
            force[d] += f[d];
            moment[d] += m[d];
        }
    }
    (force, moment)
}

fn fixed(triangles: Vec<u32>) -> FaceCondition {
    FaceCondition::Fixed {
        triangles,
        components: [true; 3],
    }
}

const FORCE: Vec3 = [30.0, -70.0, 110.0];

#[test]
fn sum_and_moment_are_those_of_the_force_at_its_place() {
    let far = |a: Vec3, b: Vec3| (0..3).map(|d| (a[d] - b[d]).abs()).fold(0.0, f64::max);
    // In millimeters and meters
    for unit in [1.0, 1e-3] {
        let at = [14.0, -6.0, 9.0].map(|x| x * unit);
        let size = [12.0, 4.0, 6.0].map(|x| x * unit);
        let end = |surface: &Surface| where_all(surface, |p| (p[0] - size[0]).abs() < 1e-6 * unit);
        // The walls of two sides at once, as a device on several holes, and a circle on one
        let sides = |surface: &Surface| where_all(surface, |p| p[1] < 1e-6 * unit || p[1] > size[1] - 1e-6 * unit);
        let circle = |surface: &Surface| FaceCondition::Within {
            spot: Spot::Ball {
                center: [12.0, 1.7, 2.9].map(|x| x * unit),
                radius: 0.9 * unit,
            },
            condition: Box::new(FaceCondition::ForceAt {
                triangles: end(surface),
                force: FORCE,
                at,
            }),
        };
        let on = |triangles| FaceCondition::ForceAt {
            triangles,
            force: FORCE,
            at,
        };
        let all = |surface: &Surface| [on(end(surface)), on(sides(surface)), circle(surface)];
        let check = |load: &[f64], place_of: &dyn Fn(usize) -> Vec3| {
            let (force, moment) = sums(load, at, place_of);
            assert!(far(force, FORCE) < 1e-9 * 110.0, "{force:?}");
            assert!(far(moment, [0.0; 3]) < 1e-9 * 110.0 * 14.0 * unit, "{moment:?}");
        };

        let block = open("", &text(&cuboid([0.0; 3], size, 2))).unwrap().surface;
        for condition in all(&block) {
            for cell in [1.0, 0.7] {
                let grid = with(|cx| plan(&block, cell * unit, &[], false, cx)).unwrap().grid;
                let conditions = [fixed(where_all(&block, |p| p[0] == 0.0)), condition.clone()];
                let load = with(|cx| place(&block, &grid, STEEL, &conditions, None, cx))
                    .unwrap()
                    .problem
                    .load;
                let nodes = grid.cells.map(|c| c + 1);
                check(&load, &|n| {
                    let steps = [n % nodes[0], n / nodes[0] % nodes[1], n / nodes[0] / nodes[1]];
                    [0, 1, 2].map(|d| grid.origin[d] + steps[d] as f64 * grid.size[d])
                });
            }
        }
        for cut in [Cut::Hexahedra, Cut::Prisms] {
            let Part { surface, volume, .. } = open(
                "",
                &bricks([6, 3, 4], cut, false, |p| [0, 1, 2].map(|d| p[d] * size[d])),
            )
            .unwrap();
            let volume = volume.unwrap();
            for condition in all(&surface) {
                let conditions = [fixed(where_all(&surface, |p| p[0] == 0.0)), condition];
                let (problem, _) =
                    with(|cx| place_on_mesh(&surface, &volume, STEEL, &conditions, None, false, cx)).unwrap();
                check(&problem.load, &|n| volume.mesh.points[n]);
            }
        }
    }
}

/// What the full part does under the conditions, its compliance first
fn effects(part: Part, cell: f64, conditions: Vec<FaceCondition>) -> Result<(f64, Vec<Effect>), JobError> {
    with(|cx| {
        let grid = match &part.volume {
            Some(volume) => sampling_grid(&part.surface, volume)?,
            None => plan(&part.surface, cell, &[], false, cx)?.grid,
        };
        let part = PartInGrid {
            surface: part.surface,
            volume: part.volume,
            grid,
            material: STEEL,
            conditions,
            together: vec![],
            weights: vec![],
            worst: false,
            swinging: None,
            chosen: vec![],
            mirror_each: false,
            half: [None; 3],
        };
        let parameters = Parameters {
            volume_fraction: 1.0,
            penalty: 3.0,
            epsilon: 1e-6,
            filter_radius: 1.5 * cell,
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
        let solid = run.job_mut().solid(cx, 0.4, 0)?.expect("a part that carries its load");
        Ok((found.compliances[0].0, run.effects(&solid, 0.4, 0)?))
    })
}

#[test]
fn a_beam_bends_as_far_as_theory_says() {
    // Clamped at one end, with a weight on an arm as long as itself at the other
    let (long, wide, pull) = (40.0, 4.0_f64, 50.0);
    for (unit, cells) in [(1.0, 4.0), (1e-3, 4.0), (1.0, 8.0)] {
        // The same strains: stiffness per area stays, lengths and forces follow the unit.
        let force = pull * unit * unit;
        let bending = STEEL.young * (wide * unit).powi(4) / 12.0;
        let arm = long;
        let [l, a] = [long * unit, arm * unit];
        // At the end of the beam by the force and by its moment, and at the force itself
        let end = force * l * l * l / 3.0 / bending + force * a * l * l / 2.0 / bending;
        let turn = force * l * l / 2.0 / bending + force * a * l / bending;
        let size = [long, wide, wide].map(|x| x * unit);
        let part = open("", &text(&cuboid([0.0; 3], size, 1))).unwrap();
        let held = fixed(where_all(&part.surface, |p| p[0] == 0.0));
        let heavy = FaceCondition::ForceAt {
            triangles: where_all(&part.surface, |p| (p[0] - size[0]).abs() < 1e-6 * unit),
            force: [0.0, 0.0, -force],
            at: [2.0 * l, 0.5 * size[1], 0.5 * size[2]],
        };
        let (compliance, effects) = effects(part, wide * unit / cells, vec![held, heavy]).unwrap();
        let [
            Effect::Holds {
                force: up,
                moment,
                center,
            },
            Effect::Moved { displacement, .. },
        ] = effects[..]
        else {
            panic!("{effects:?}");
        };
        let precision = if cells > 4.0 { 0.01 } else { 0.035 };
        close(displacement[2], -end, precision);
        close(compliance, force * (end + turn * a), precision);
        // The support holds the force and all of its moment.
        close(up[2], force, 1e-4);
        assert_eq!(center[0], 0.0);
        close(moment[1], -force * 2.0 * l, 1e-4);
    }
}

#[test]
fn a_force_right_at_the_center_of_its_faces_is_spread_evenly() {
    let size = [12.0, 4.0, 6.0];
    let part = || open("", &text(&cuboid([0.0; 3], size, 2))).unwrap();
    let end = where_all(&part().surface, |p| p[0] == 12.0);
    let held = fixed(where_all(&part().surface, |p| p[0] == 0.0));
    let force = FaceCondition::Force {
        triangles: end.clone(),
        force: FORCE,
        per: topo_geom::place::Per::Total,
        aim: None,
    };
    let at = FaceCondition::ForceAt {
        triangles: end,
        force: FORCE,
        at: [12.0, 2.0, 3.0],
    };
    let [(one, _), (other, _)] = [force, at].map(|c| effects(part(), 1.0, vec![held.clone(), c]).unwrap());
    close(one, other, 1e-9);
}

#[test]
fn what_cannot_be_meant_is_named() {
    let part = || open("", &text(&cuboid([0.0; 3], [12.0, 4.0, 6.0], 2))).unwrap();
    let surface = part().surface;
    let refusal = |at: Vec3, force: Vec3, components: [bool; 3]| {
        let end = where_all(&surface, |p| p[0] == 12.0);
        let held = |triangles: Vec<u32>, components| FaceCondition::Fixed { triangles, components };
        let all = vec![
            held(where_all(&surface, |p| p[0] == 0.0), [true; 3]),
            held(end.clone(), components),
            FaceCondition::ForceAt {
                triangles: end,
                force,
                at,
            },
        ];
        effects(part(), 1.0, all).err().map_or(String::new(), |e| e.to_string())
    };
    let up = [0.0, 0.0, 9.0];
    let all_held = [true; 3];
    assert!(refusal([f64::NAN, 0.0, 0.0], up, all_held).contains("condition 3 (force): the force or the place"));
    assert!(refusal([20.0, 0.0, 0.0], up, all_held).contains("held in their direction"));
    // The force itself does nothing here, but its moment does unless it acts right behind the faces.
    let only_z = [false, false, true];
    assert!(refusal([20.0, 2.0, 3.0], up, only_z).is_empty());
    assert!(refusal([12.0, 2.0, 20.0], up, only_z).contains("held in their direction"));
}

#[test]
fn a_void_zone_leaves_the_moment_to_the_other_faces() {
    let block = open("", &text(&cuboid([0.0; 3], [12.0, 4.0, 6.0], 2))).unwrap().surface;
    let at = [20.0, 1.0, 1.0];
    let conditions = [
        fixed(where_all(&block, |p| p[0] == 0.0)),
        FaceCondition::ForceAt {
            triangles: where_all(&block, |p| p[0] == 12.0),
            force: FORCE,
            at,
        },
        FaceCondition::ZoneIn {
            body: Body::Box {
                min: [10.0, 0.0, 3.0],
                max: [12.0, 4.0, 6.0],
            },
            zone: topo_core::problem::Zone::Void,
        },
    ];
    let grid = with(|cx| plan(&block, 1.0, &[], false, cx)).unwrap().grid;
    let load = with(|cx| place(&block, &grid, STEEL, &conditions, None, cx))
        .unwrap()
        .problem
        .load;
    let place_of = |n: usize| [n % 13, n / 13 % 5, n / 65].map(|x| x as f64);
    let (force, moment) = sums(&load, at, place_of);
    (0..3).for_each(|d| close(force[d], FORCE[d], 1e-9));
    assert!(moment.iter().all(|m| m.abs() < 1e-7), "{moment:?}");
    let highest = (0..load.len() / 3)
        .filter(|n| load[3 * n] != 0.0)
        .map(|n| place_of(n)[2])
        .fold(0.0, f64::max);
    assert_eq!(highest, 3.0);
}
