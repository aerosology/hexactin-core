//! Results calculated once more on two meshes along their surface: against exact stresses, and whether forces, units and
//! threads come out right.

mod support;

use support::*;
use topo_core::discretization::Grid;
use topo_core::job::{CancelWord, Context, Job, JobError, Status};
use topo_core::pool::NativePool;
use topo_core::problem::{Aim, Material, Zone};
use topo_geom::Surface;
use topo_geom::place::{Effect, FaceCondition, Per, Spot};
use topo_geom::recalculate::{Recalculated, Recalculation, by_load};

type Vec3 = [f64; 3];

const STEEL: Material = Material {
    young: 210_000.0,
    poisson: 0.3,
};

fn recalculate(
    threads: usize,
    result: &Surface,
    part: &Surface,
    conditions: Vec<FaceCondition>,
    size: f64,
) -> Result<Recalculated, JobError> {
    let (pool, cancel) = (NativePool::new(threads).unwrap(), CancelWord::new());
    let cx = &Context {
        pool: &pool,
        cancel: &cancel,
        id: 1,
    };
    let mut job = Recalculation::new(result.clone(), part, STEEL, conditions, size, grid_of(part), cx)?;
    let mut before = 0.0;
    while job.step(cx)? == Status::Running {
        assert!(job.fraction() >= before && job.fraction() < 1.0);
        before = job.fraction();
    }
    Ok(job.take().unwrap())
}

/// Of 16 cells along each axis
fn grid_of(part: &Surface) -> Grid {
    let ends = [0, 1, 2].map(|d| {
        let all = part.points.iter().map(|p| p[d]);
        [all.clone().fold(f64::MAX, f64::min), all.fold(f64::MIN, f64::max)]
    });
    Grid {
        cells: [16; 3],
        size: ends.map(|[low, high]| (high - low) / 16.0),
        origin: ends.map(|[low, _]| low),
    }
}

fn surface(triangles: &[Triangle]) -> Surface {
    open("", &text(triangles)).unwrap().surface
}

fn on(surface: &Surface, axis: usize, at: f64) -> Vec<u32> {
    where_all(surface, |p| (p[axis] - at).abs() < 1e-6 * at.abs().max(1e-3))
}

fn hold(triangles: Vec<u32>, components: [bool; 3]) -> FaceCondition {
    FaceCondition::Fixed { triangles, components }
}

fn force(triangles: Vec<u32>, force: Vec3) -> FaceCondition {
    FaceCondition::Force {
        triangles,
        force,
        per: Per::Total,
        aim: None,
    }
}

fn largest(stress: &[f64]) -> f64 {
    stress.iter().copied().fold(0.0, f64::max)
}

/// A cube of 8 radii around a hollow sphere, pulled along z.
fn hollow(unit: f64) -> (Surface, Vec<FaceCondition>) {
    let part = surface(
        &[
            cuboid([-4.0 * unit; 3], [8.0 * unit; 3], 4),
            turned(&sphere([0.0; 3], unit, 32)),
        ]
        .concat(),
    );
    let end = 4.0 * unit;
    let conditions = vec![
        hold(on(&part, 2, -end), [false, false, true]),
        FaceCondition::Spring {
            triangles: on(&part, 2, -end),
            stiffness: [unit, unit, 0.0],
            per: Per::Total,
        },
        force(on(&part, 2, end), [0.0, 0.0, 64.0 * unit * unit]),
    ];
    (part, conditions)
}

#[test]
fn the_stress_at_a_hollow_nears_the_exact_one_with_smaller_cells() {
    // Goodier 1933: along the equator (27 - 15 ν) / (14 - 10 ν) lengthwise and (15 ν - 3) / (14 - 10 ν) around it.
    let nu = STEEL.poisson;
    let [along, around] = [27.0 - 15.0 * nu, 15.0 * nu - 3.0].map(|s| s / (14.0 - 10.0 * nu));
    let exact = (along * along - along * around + around * around).sqrt();
    let (part, conditions) = hollow(1.0);
    let made = recalculate(4, &part, &part, conditions, 1.0 / 3.0).unwrap();
    let (before, larger) = made.larger.as_ref().unwrap();
    assert!(made.values.size < 0.75 * larger.size && made.values.cells > 2 * larger.cells);
    let (fine, coarse) = (largest(&made.stress), largest(before));
    close(fine, exact, 0.07);
    close(coarse, exact, 0.14);
    assert!((fine - exact).abs() < 0.8 * (coarse - exact).abs());

    // The mesh fills the part, and its outside is the surface with the same values.
    let mesh = &made.volume.mesh;
    assert_eq!(mesh.kinds.len(), made.values.cells);
    assert_eq!(made.stress_at_nodes.len(), mesh.points.len());
    close(
        topo_geom::place::mesh_size(mesh).unwrap().1,
        512.0 - 4.0 / 3.0 * std::f64::consts::PI,
        0.01,
    );
    let moved = made.moved_at_nodes.as_chunks::<3>().0;
    assert_eq!(moved.len(), mesh.points.len());
    for (p, n) in made.volume.node_of_point.iter().map(|n| *n as usize).enumerate() {
        assert_eq!(made.surface.points[p], mesh.points[n]);
        assert_eq!(
            (made.stress[p], made.displacement[p]),
            (made.stress_at_nodes[n], moved[n])
        );
    }
}

#[test]
fn neither_the_unit_nor_the_number_of_threads_matters() {
    let (part, conditions) = hollow(1.0);
    let one = recalculate(1, &part, &part, conditions.clone(), 0.5).unwrap();
    assert_eq!(one, recalculate(4, &part, &part, conditions, 0.5).unwrap());
    let before = largest(&one.larger.as_ref().unwrap().0);
    for unit in [1e-3, 12_345.67] {
        let (part, conditions) = hollow(unit);
        // About as far off as in a file.
        let mut result = part.clone();
        result
            .points
            .as_flattened_mut()
            .iter_mut()
            .for_each(|x| *x *= 1.0 + 1e-6);
        let other = recalculate(4, &result, &part, conditions, 0.5 * unit).unwrap();
        assert_eq!(other.values.cells, one.values.cells);
        close(largest(&other.stress), largest(&one.stress), 1e-3);
        close(largest(&other.larger.as_ref().unwrap().0), before, 1e-3);
        for (a, b) in other.in_grid.iter().zip(&one.in_grid) {
            assert!((a - b).abs() < 2e-2 * b.max(1.0), "{a} {b}");
        }
        let moved = [&one, &other].map(|of| of.moved_in_grid.as_flattened());
        let farthest = moved[0].iter().fold(0.0, |a: f32, b| a.max(b.abs()));
        assert!(farthest > 0.0);
        // In the hollow a node takes over the nearest of several points equally near, less than a cell apart: 6e-2.
        for (a, b) in moved[1].iter().zip(moved[0]) {
            assert!((a / unit as f32 - b).abs() < 4e-2 * farthest, "{a} {b}");
        }
    }
}

#[test]
fn below_a_pressed_spot_the_stress_is_higher_than_on_the_surface() {
    // Love 1929: below the middle of a circle with the pressure p on a half space.
    let nu = STEEL.poisson;
    let radius = 2.0 / std::f64::consts::PI.sqrt(); // as large as the square
    let exact = |depth: f64| {
        let t = depth / depth.hypot(radius);
        let [down, aside] = [
            t.powi(3) - 1.0,
            (2.0 * (1.0 + nu) * t - t.powi(3) - 1.0 - 2.0 * nu) / 2.0,
        ];
        (down - aside).abs()
    };
    let part = surface(&cuboid([0.0; 3], [8.0, 8.0, 6.0], 8));
    let spot = where_all(&part, |p| {
        p[2] == 6.0 && [p[0], p[1]].iter().all(|x| (3.0..=5.0).contains(x))
    });
    let conditions = vec![hold(on(&part, 2, 0.0), [true; 3]), force(spot, [0.0, 0.0, -4.0])];
    let made = recalculate(4, &part, &part, conditions, 0.5).unwrap();
    // The layers of the grid are 0.375 apart.
    let below_middle = |layer: usize| f64::from(made.in_grid[8 + 17 * (8 + 17 * (16 - layer))]);
    for layer in 1..=4 {
        close(below_middle(layer), exact(0.375 * layer as f64), 0.1);
    }
    assert!(below_middle(2) > 1.05 * largest(&made.stress));
}

/// The part is a block of 12 × 4 × 6; the result has lost its upper half beyond the middle.
#[test]
fn conditions_act_on_what_the_result_has_of_their_faces() {
    let part = surface(&cuboid([0.0; 3], [12.0, 4.0, 6.0], 4));
    let outline = [
        [0.0, 0.0],
        [6.0, 0.0],
        [12.0, 0.0],
        [12.0, 3.0],
        [6.0, 3.0],
        [6.0, 6.0],
        [0.0, 6.0],
        [0.0, 3.0],
    ];
    let mut step: Vec<Triangle> = vec![];
    for (n, [x, z]) in outline.into_iter().enumerate() {
        let [u, w] = outline[(n + 1) % 8];
        step.extend(turned(&patch(1, 1, |s, t| [x + s * (u - x), 4.0 * t, z + s * (w - z)])));
    }
    for (y, out) in [(0.0, false), (4.0, true)] {
        for (x, z, long, high) in [(0.0, 0.0, 6.0, 3.0), (6.0, 0.0, 6.0, 3.0), (0.0, 3.0, 6.0, 3.0)] {
            let sides = patch(1, 1, |s, t| [x + s * long, y, z + t * high]);
            step.extend(if out { turned(&sides) } else { sides });
        }
    }
    let result = surface(&step);
    let down = [0.0, 0.0, -100.0];
    let conditions = vec![
        FaceCondition::Zone {
            triangles: on(&part, 0, 12.0),
            depth: 1.0,
            straight: false,
            zone: Zone::Solid,
        },
        hold(on(&part, 0, 0.0), [true; 3]),
        force(on(&part, 0, 12.0), down),
    ];
    let uncertain = FaceCondition::Force {
        triangles: on(&part, 1, 4.0),
        force: [0.0, 1.0, 0.0],
        per: Per::Area,
        aim: Some(Aim::Any),
    };
    let output = FaceCondition::Output {
        triangles: on(&part, 0, 12.0),
        direction: down,
    };
    for more in [uncertain, output] {
        let conditions = [conditions.clone(), vec![more]].concat();
        let made = recalculate(4, &result, &part, conditions, 1.0).unwrap();
        let effects = &made.values.effects;
        assert_eq!((effects.len(), &effects[0]), (4, &Effect::None));
        let Effect::Moved {
            center,
            displacement,
            force: pulls,
        } = effects[2]
        else {
            panic!("{effects:?}");
        };
        close(center[2], 1.5, 0.01);
        assert_eq!(pulls, down);
        assert!(displacement[2] < 0.0);
        let Effect::Holds { force, .. } = effects[1] else {
            panic!("{effects:?}");
        };
        close(force[2], 100.0, 1e-3);
        assert!(largest(&made.stress).is_finite() && made.displacement.len() == made.surface.points.len());
    }

    // Nothing of the upper side beyond the middle is left to pull at.
    let gone = part.triangles.iter().zip(0..).filter(|(t, _)| {
        let corners = t.map(|p| part.points[p as usize]);
        corners.iter().all(|p| p[2] == 6.0 && p[0] >= 6.0)
    });
    let gone: Vec<u32> = gone.map(|(_, t)| t).collect();
    let mut conditions = vec![
        conditions[1].clone(),
        conditions[2].clone(),
        hold(gone.clone(), [true; 3]),
    ];
    let made = recalculate(4, &result, &part, conditions.clone(), 1.0).unwrap();
    assert_eq!(made.values.effects[2], Effect::None);
    conditions[1] = self::force(gone, down);
    let refused = recalculate(4, &result, &part, conditions, 1.0).unwrap_err();
    assert!(
        refused
            .to_string()
            .contains("nothing left of the faces that condition 2"),
        "{refused}"
    );
}

#[test]
fn a_loose_bolt_holds_the_result() {
    let part = surface(&tile(10.0, 4.0, 6.0));
    let wall = where_all(&part, |p| ((p[0] - 10.0).hypot(p[1] - 10.0) - 4.0).abs() < 0.1);
    let conditions = vec![
        FaceCondition::Bolt {
            triangles: wall,
            head: Some(12.0),
            ends: [true; 2],
        },
        force(on(&part, 0, 20.0), [0.0, 0.0, -50.0]),
    ];
    let made = recalculate(4, &part, &part, conditions, 1.5).unwrap();
    let Effect::Holds { force, .. } = made.values.effects[0] else {
        panic!("{:?}", made.values);
    };
    close(force[2], 50.0, 1e-3);
}

#[test]
fn a_wall_with_the_same_cells_at_the_next_size_gets_even_smaller_ones() {
    let part = surface(&cuboid([0.0; 3], [10.0, 10.0, 1.0], 1));
    let conditions = vec![
        hold(on(&part, 0, 0.0), [true; 3]),
        force(on(&part, 0, 10.0), [1.0, 0.0, 0.0]),
    ];
    let made = recalculate(4, &part, &part, conditions, 3.0).unwrap();
    assert!(
        made.larger
            .is_none_or(|(_, larger)| made.values.cells >= 2 * larger.cells)
    );
}

/// A block with a spike that a mesh of its size may lack: too little of the volume and the surface to tell otherwise.
#[test]
fn nothing_that_stands_out_is_left_out() {
    let [low, high] = [4.5, 6.0];
    let on_top = |p: &[f64; 3]| p[2] == 6.0 && [p[0], p[1]].iter().all(|x| (low..=high).contains(x));
    let mut block = cuboid([0.0; 3], [12.0, 12.0, 6.0], 8);
    block.retain(|t| !t.iter().all(on_top));
    let tip = [5.25, 5.25, 9.0];
    let base = [[low, low], [high, low], [high, high], [low, high]].map(|[x, y]| [x, y, 6.0]);
    block.extend([0, 1, 2, 3].map(|n| [base[n], base[(n + 1) % 4], tip]));
    let part = surface(&block);
    let conditions = vec![
        hold(on(&part, 2, 0.0), [true; 3]),
        force(on(&part, 0, 12.0), [1.0, 0.0, 0.0]),
    ];
    let made = recalculate(4, &part, &part, conditions, 1.5).unwrap();
    let top = made.surface.points.iter().map(|p| p[2]).fold(0.0, f64::max);
    // A tip may be blunt by less than a cell, and the first sizes would lack the spike.
    assert!(top > tip[2] - 0.9 * made.values.size, "{top}");
    assert!(made.larger.is_some_and(|(_, larger)| larger.size < 1.5));
}

/// Whether what moves on one side of the middle along the axis moves the same way on the other, bit for bit: only so where
/// one side was computed and the other is its image.
fn is_unfolded(made: &Recalculated, axis: usize, middle: f64) -> bool {
    let nodes = made.volume.mesh.points.iter();
    let moved = made.moved_at_nodes.as_chunks::<3>().0;
    let all: Vec<_> = nodes
        .zip(moved)
        .filter(|(p, _)| (p[axis] - middle).abs() > 1e-6)
        .collect();
    let side = |low: bool| {
        let own = all.iter().filter(|(p, _)| (p[axis] < middle) == low);
        let mut own: Vec<_> = own.map(|(_, u)| u.map(|x| x.abs().to_bits())).collect();
        own.sort_unstable();
        own
    };
    side(true) == side(false)
}

/// The same twice: once with the conditions as they are, once with the one that is `held` in two unequal pieces. That
/// holds the same but is no longer mirrored, so all of the mesh is computed. `mirrored` is across the planes normal to y and z.
fn compare_with_whole(
    part: &Surface,
    conditions: &[FaceCondition],
    held: usize,
    mirrored: [bool; 2],
    [at_nodes, of_effects]: [f64; 2],
) {
    let share = recalculate(4, part, part, conditions.to_vec(), 1.5).unwrap();
    let mut all = conditions.to_vec();
    let FaceCondition::Fixed { triangles, .. } = &mut all[held] else {
        panic!("not held");
    };
    let rest = triangles.split_off(1);
    all.push(hold(rest, [true; 3]));
    let whole = recalculate(4, part, part, all, 1.5).unwrap();
    for (axis, mirrored) in [1, 2].into_iter().zip(mirrored) {
        let ends = part.points.iter().map(|p| p[axis]);
        let middle = 0.5 * (ends.clone().fold(f64::MAX, f64::min) + ends.fold(f64::MIN, f64::max));
        assert_eq!(is_unfolded(&share, axis, middle), mirrored, "axis {axis}");
        assert!(!is_unfolded(&whole, axis, middle));
    }

    assert_eq!(share.volume, whole.volume);
    let near = |a: &[f64], b: &[f64], within: f64| {
        let most = b.iter().fold(0.0, |most: f64, x| most.max(x.abs()));
        assert!(most > 0.0 && a.len() == b.len());
        for (a, b) in a.iter().zip(b) {
            assert!((a - b).abs() < within * most, "{a} {b}, at most {most}");
        }
    };
    let same = |a: &[f64], b: &[f64]| near(a, b, of_effects);
    near(&share.stress_at_nodes, &whole.stress_at_nodes, at_nodes);
    near(&share.moved_at_nodes, &whole.moved_at_nodes, at_nodes);
    near(&share.larger.unwrap().0, &whole.larger.unwrap().0, at_nodes);
    for (n, one) in share.values.effects.iter().enumerate() {
        match (one, &whole.values.effects[n]) {
            (Effect::Moved { displacement: a, .. }, Effect::Moved { displacement: b, .. }) => same(a, b),
            (Effect::Holds { force: a, .. }, Effect::Holds { force: b, .. }) if n != held => same(a, b),
            (Effect::Holds { force: a, .. }, Effect::Holds { force: b, .. }) => {
                let Some(Effect::Holds { force: other, .. }) = whole.values.effects.last() else {
                    panic!("{:?}", whole.values);
                };
                same(a, &[0, 1, 2].map(|c| b[c] + other[c]));
            }
            other => panic!("{other:?}"),
        }
    }
}

#[test]
fn a_share_of_a_symmetric_result_gives_the_values_of_the_whole() {
    let part = surface(&tile(10.0, 4.0, 6.0));
    let held = hold(on(&part, 0, 0.0), [true; 3]);
    let pulled = |f| force(on(&part, 0, 20.0), f);
    // Along x both planes keep the force, along z one of them reverses it, and across both none does.
    for (f, mirrored) in [
        ([100.0, 0.0, 0.0], [true, true]),
        ([0.0, 0.0, 100.0], [true, true]),
        ([50.0, 0.0, 100.0], [true, false]),
    ] {
        compare_with_whole(&part, &[held.clone(), pulled(f)], 0, mirrored, [1e-5; 2]);
    }
    // A loose bolt, whose contacts are searched on the share as well. The triangles that it holds are not mirrored, which
    // counts beside the hole: 3.4 % of the largest displacement here, 1.7 % and 0.5 % with cells of 1 and 0.7.
    let wall = where_all(&part, |p| ((p[0] - 10.0).hypot(p[1] - 10.0) - 4.0).abs() < 0.1);
    let bolt = FaceCondition::Bolt {
        triangles: wall,
        head: Some(12.0),
        ends: [true; 2],
    };
    let conditions = [bolt, held, pulled([20.0, 0.0, -50.0])];
    compare_with_whole(&part, &conditions, 1, [true, false], [0.05, 5e-3]);
}

/// The surface of a result is never exactly mirrored, and its free sides turn the directions that the mesh follows.
#[test]
fn a_rough_result_is_still_computed_by_its_share() {
    let part = surface(&cuboid([0.0; 3], [24.0, 12.0, 8.0], 1));
    let conditions = vec![
        hold(on(&part, 0, 0.0), [true; 3]),
        force(on(&part, 0, 24.0), [0.0, 0.0, 1.0]),
    ];
    // Its long sides are a little inside of the part, one of them `off` a little more.
    let rough = |off: f64| {
        let mut random = Random(7);
        let mut result = surface(&cuboid([0.0, 0.5, 0.5], [24.0, 11.0 - off, 7.0], 12));
        for x in result.points.iter_mut().flat_map(|p| &mut p[1..]) {
            *x += 0.05 * (random.below(2001) as f64 / 1000.0 - 1.0);
        }
        recalculate(4, &result, &part, conditions.clone(), 1.5).unwrap()
    };
    let made = rough(0.0);
    assert!(is_unfolded(&made, 1, 6.0) && is_unfolded(&made, 2, 4.0));
    // Two sides that differ by a third of a cell are not the same.
    let made = rough(0.5);
    assert!(!is_unfolded(&made, 1, 6.0) && is_unfolded(&made, 2, 4.0));
}

/// Mirrored for itself, but not across the plane of the part and its loads: the support on one side is gone.
#[test]
fn a_result_beside_the_plane_of_its_part_is_computed_as_a_whole() {
    let part = surface(&cuboid([0.0; 3], [12.0, 16.0, 6.0], 4));
    let result = surface(&cuboid([0.0; 3], [12.0, 8.0, 6.0], 4));
    let conditions = vec![
        hold(on(&part, 1, 0.0), [true; 3]),
        hold(on(&part, 1, 16.0), [true; 3]),
        force(on(&part, 2, 6.0), [0.0, 0.0, -10.0]),
    ];
    let made = recalculate(4, &result, &part, conditions, 1.0).unwrap();
    let Effect::Holds { force, .. } = made.values.effects[0] else {
        panic!("{:?}", made.values);
    };
    close(force[2], 10.0, 1e-3);
    assert_eq!(made.values.effects[1], Effect::None);
    assert!(is_unfolded(&made, 0, 6.0) && !is_unfolded(&made, 1, 4.0));
}

fn holds(effect: &Effect) -> Vec3 {
    let Effect::Holds { force, .. } = effect else {
        panic!("{effect:?}");
    };
    *force
}

/// The result leaves the held face along a rough line, so other sides of cells are held on both sides of the middle.
#[test]
fn supports_that_end_roughly_hold_all_of_the_load() {
    let part = surface(&cuboid([0.0; 3], [24.0, 12.0, 8.0], 1));
    let conditions = vec![
        hold(on(&part, 2, 0.0), [true; 3]),
        force(on(&part, 2, 8.0), [0.0, 0.0, -100.0]),
    ];
    let mut unfolded = 0;
    for seed in 1..=4 {
        let mut random = Random(seed);
        let mut result = surface(&cuboid([0.0; 3], [24.0, 12.0, 8.0], 24));
        for p in result.points.iter_mut().filter(|p| p[2] == 0.0) {
            let noise = 0.05 * (random.below(2001) as f64 / 1000.0 - 1.0);
            p[2] = (((p[0] - 12.0).abs() - 5.0 + noise) * 0.1).max(0.0);
        }
        let made = recalculate(4, &result, &part, conditions.clone(), 1.5).unwrap();
        close(holds(&made.values.effects[0])[2], 100.0, 1e-3);
        unfolded += usize::from(is_unfolded(&made, 0, 12.0));
    }
    assert!(unfolded < 4, "none of these lines is rough enough");
}

/// The sides are the same but for a twentieth of a cell, by which one end misses its support.
#[test]
fn a_support_on_one_side_only_is_not_mirrored() {
    let part = surface(&cuboid([0.0; 3], [24.0, 12.0, 8.0], 4));
    let conditions = vec![
        hold(on(&part, 0, 0.0), [true; 3]),
        hold(on(&part, 0, 24.0), [true; 3]),
        force(on(&part, 2, 8.0), [0.0, 0.0, -100.0]),
    ];
    let whole = recalculate(4, &part, &part, conditions.clone(), 1.5).unwrap();
    assert!(is_unfolded(&whole, 0, 12.0));
    for (low, high, held) in [(0.0, 23.925, 0), (0.075, 24.0, 1)] {
        let result = surface(&cuboid([low, 0.0, 0.0], [high - low, 12.0, 8.0], 4));
        let made = recalculate(4, &result, &part, conditions.clone(), 1.5).unwrap();
        close(holds(&made.values.effects[held])[2], 100.0, 1e-3);
        assert_eq!(made.values.effects[1 - held], Effect::None);
    }
}

#[test]
fn two_springs_that_are_images_hold_a_half_each() {
    let part = surface(&cuboid([0.0; 3], [20.0, 20.0, 6.0], 4));
    let below = on(&part, 2, 0.0);
    let spot = |y: f64| FaceCondition::Within {
        spot: Spot::Ball {
            center: [5.0, y, 0.0],
            radius: 3.0,
        },
        condition: Box::new(hold(below.clone(), [true; 3])),
    };
    let conditions = vec![spot(4.0), spot(16.0), force(on(&part, 0, 20.0), [0.0, 0.0, -50.0])];
    // A place far from both may have left the face that they are on.
    let mut rough = part.clone();
    let place = rough.points.iter_mut().find(|p| **p == [15.0, 5.0, 0.0]);
    place.unwrap()[2] = 0.05;
    for result in [&part, &rough] {
        let made = recalculate(4, result, &part, conditions.clone(), 1.5).unwrap();
        assert!(is_unfolded(&made, 1, 10.0));
        let [one, other] = [0, 1].map(|n| holds(&made.values.effects[n]));
        close(one[2], 25.0, 1e-3);
        close(other[2], 25.0, 1e-3);
        assert!(one[1].abs() > 0.1);
        close(one[1], -other[1], 1e-6);
    }
}

#[test]
fn of_several_loads_the_highest_stress_counts_everywhere() {
    let part = surface(&cuboid([0.0; 3], [10.0, 8.0, 30.0], 2));
    let top = on(&part, 2, 30.0);
    let corner = FaceCondition::Within {
        spot: Spot::Ball {
            center: [10.0, 8.0, 30.0],
            radius: 4.0,
        },
        condition: Box::new(force(top.clone(), [0.0, 0.0, -60.0])),
    };
    let conditions = vec![
        hold(on(&part, 2, 0.0), [true; 3]),
        // The strongest comes first, and only the corner has no plane of symmetry.
        force(top.clone(), [50.0, 0.0, 0.0]),
        corner,
        force(top, [0.0, 20.0, 0.0]),
    ];
    let (pool, cancel) = (NativePool::new(2).unwrap(), CancelWord::new());
    let cx = &Context {
        pool: &pool,
        cancel: &cancel,
        id: 1,
    };
    let stress = |result: &Surface, conditions: &[FaceCondition], together: &[Vec<usize>]| {
        let loads = by_load(conditions, together);
        let job = Recalculation::of_loads(result.clone(), &part, STEEL, loads, 2.0, grid_of(&part), cx)?;
        let mut job = job.once();
        let mut before = 0.0;
        while job.step(cx)? == Status::Running {
            assert!(job.fraction() >= before && job.fraction() < 1.0);
            before = job.fraction();
        }
        Ok::<_, JobError>(job.take().unwrap().stress)
    };
    let all = stress(&part, &conditions, &[vec![1], vec![2], vec![3]]).unwrap();
    let alone = [1, 2, 3].map(|n| stress(&part, &[conditions[0].clone(), conditions[n].clone()], &[]).unwrap());
    let mut highest_of = [0; 3];
    for (n, found) in all.iter().enumerate() {
        let each = [0, 1, 2].map(|load| alone[load][n]);
        let highest = (0..3).fold(0, |a, b| if each[b] > each[a] { b } else { a });
        highest_of[highest] += 1;
        assert!(
            (found - each[highest]).abs() < 1e-3 * largest(&all),
            "{found}: {each:?}"
        );
    }
    assert!(highest_of.iter().all(|count| *count > 0), "{highest_of:?}");

    // Without the upper half the last two loads have nothing to pull at. Conditions keep their own numbers.
    let half = surface(&cuboid([0.0; 3], [10.0, 8.0, 15.0], 2));
    let lower = on(&part, 1, 0.0);
    let with_lower = [conditions, vec![force(lower, [0.0, 1.0, 0.0])]].concat();
    let refused = stress(&half, &with_lower, &[vec![4], vec![3], vec![1, 2]]).unwrap_err();
    assert!(refused.to_string().contains("condition 4 "), "{refused}");
}
