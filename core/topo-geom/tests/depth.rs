//! What acts on a stretch of the depth of a hole only, and bolts whose head sits inside of theirs.

mod support;

use std::f64::consts::PI;
use support::*;
use topo_core::discretization::Grid;
use topo_core::job::{CancelWord, Context, Job, JobError, Status};
use topo_core::opt::{Optimization, State};
use topo_core::pool::NativePool;
use topo_core::problem::{Contact, FaceSpring, Material, Parameters, Problem, Zone};
use topo_core::symmetry::{Symmetry, Turn};
use topo_geom::place::{
    Allowed, Effect, FaceCondition, Hole, Per, Placed, Spot, holes, place, place_on_mesh, plan, symmetries,
};
use topo_geom::recalculate::{Recalculated, Recalculation};
use topo_geom::{Part, Surface};

const STEEL: Material = Material {
    young: 210_000.0,
    poisson: 0.3,
};

fn with<T>(run: impl FnOnce(&Context<'_>) -> T) -> T {
    let (pool, cancel) = (NativePool::new(3).unwrap(), CancelWord::new());
    run(&Context {
        pool: &pool,
        cancel: &cancel,
        id: 1,
    })
}

#[track_caller]
fn refused<T>(result: Result<T, JobError>) -> String {
    match result {
        Err(JobError::BadInput(what)) => what,
        Err(other) => panic!("{other}"),
        Ok(_) => panic!("should be refused"),
    }
}

/// A round plate with a hole of radius 3 through its middle, both ends with an outline: radius and height, outward.
const THICK: f64 = 6.0;
const RADIUS: f64 = 3.0;
const WIDE: f64 = 10.0;
const SIDES: usize = 96;

type Outline = &'static [[f64; 2]];
const PLAIN: Outline = &[[3.0, 6.0]];
const CHAMFER: Outline = &[[3.0, 5.4], [3.6, 6.0]];
/// What is left where a head of radius 6 sits at half depth.
const BORE: Outline = &[[3.0, 3.0], [6.0, 3.0], [6.0, 6.0]];
/// The hole gets narrower above.
const NECK: Outline = &[[3.0, 5.0], [1.0, 5.0], [1.0, 6.0]];

/// `axis`: that of the hole.
fn plate(outline: Outline, axis: usize, unit: f64) -> Surface {
    let around = |[r, z]: [f64; 2], u: f64| {
        let angle = 2.0 * PI * u.fract();
        turn([unit * r * angle.cos(), unit * r * angle.sin(), unit * z], axis)
    };
    let mut path = vec![[WIDE, 0.0], [RADIUS, 0.0]];
    path.extend(outline);
    path.extend([[WIDE, THICK], [WIDE, 0.0]]);
    let all = path.windows(2).map(|p| {
        let between = |v: f64| {
            [0, 1].map(|d| {
                if v == 1.0 {
                    p[1][d]
                } else {
                    p[0][d] + v * (p[1][d] - p[0][d])
                }
            })
        };
        patch(SIDES, 2, |u, v| around(between(v), 1.0 - u))
    });
    open("", &text(&all.collect::<Vec<_>>().concat())).unwrap().surface
}

/// From along z to along `axis`; in a circle, which keeps the triangles facing outward.
fn turn(p: [f64; 3], axis: usize) -> [f64; 3] {
    std::array::from_fn(|d| p[(d + 2 - axis) % 3])
}

fn wall(surface: &Surface, outline: Outline, axis: usize, unit: f64) -> Vec<u32> {
    where_all(surface, |p| {
        let [x, y, z]: [f64; 3] = std::array::from_fn(|d| p[(d + 1 + axis) % 3] / unit);
        (x.hypot(y) - RADIUS).abs() < 1e-3 && z < outline[0][1] + 1e-3
    })
}

/// Beside the axis on purpose: only the planes count.
fn depth(low: f64, high: f64, axis: usize, unit: f64) -> Spot {
    let at = |z: f64| turn([1.0, 2.0, z].map(|x| x * unit), axis);
    Spot::Stretch {
        from: at(low),
        to: at(high),
    }
}

fn within(spot: Spot, condition: FaceCondition) -> FaceCondition {
    let condition = Box::new(condition);
    FaceCondition::Within { spot, condition }
}

fn bolt(triangles: Vec<u32>, head: Option<f64>, ends: [bool; 2]) -> FaceCondition {
    FaceCondition::Bolt { triangles, head, ends }
}

fn total(triangles: Vec<u32>, force: [f64; 3]) -> FaceCondition {
    FaceCondition::Force {
        triangles,
        force,
        per: Per::Total,
        aim: None,
    }
}

fn on_grid(surface: &Surface, cell: f64, conditions: &[FaceCondition]) -> Result<(Grid, Placed), JobError> {
    with(|cx| {
        let grid = plan(surface, cell, &[], false, cx)?.grid;
        Ok((grid, place(surface, &grid, STEEL, conditions, None, cx)?))
    })
}

fn on_mesh(part: &Part, conditions: &[FaceCondition]) -> Result<Problem, JobError> {
    let volume = part.volume.as_ref().unwrap();
    with(|cx| place_on_mesh(&part.surface, volume, STEEL, conditions, None, false, cx).map(|(problem, _)| problem))
}

/// The plain plate with 24 n × 4 n × 4 n bricks.
fn meshed(cut: Cut, n: usize, unit: f64) -> Part {
    let file = bricks([24 * n, 4 * n, 4 * n], cut, true, |[u, r, z]| {
        let angle = 2.0 * PI * u;
        let r = unit * (RADIUS + r * (WIDE - RADIUS));
        [r * angle.cos(), r * angle.sin(), unit * z * THICK]
    });
    open("a.vtk", &file).unwrap()
}

/// The outer side held
fn edge(surface: &Surface, axis: usize, unit: f64) -> FaceCondition {
    let on = |p: [f64; 3]| (p[(axis + 1) % 3].hypot(p[(axis + 2) % 3]) / unit - WIDE).abs() < 0.2;
    FaceCondition::Fixed {
        triangles: where_all(surface, on),
        components: [true; 3],
    }
}

fn at_node(grid: &Grid, n: usize) -> [f64; 3] {
    let count = grid.cells.map(|c| c + 1);
    let i = [n % count[0], n / count[0] % count[1], n / count[0] / count[1]];
    [0, 1, 2].map(|d| grid.origin[d] + i[d] as f64 * grid.size[d])
}

fn center(grid: &Grid, cell: usize) -> [f64; 3] {
    let i = [
        cell % grid.cells[0],
        cell / grid.cells[0] % grid.cells[1],
        cell / grid.cells[0] / grid.cells[1],
    ];
    [0, 1, 2].map(|d| grid.origin[d] + (i[d] as f64 + 0.5) * grid.size[d])
}

fn area(spring: &FaceSpring) -> f64 {
    spring.matrix().as_flattened().iter().sum()
}

fn seat(contacts: &[Contact], push: [f64; 3]) -> f64 {
    let on = contacts.iter().filter(|c| c.push == push);
    on.map(|c| area(&c.spring)).sum()
}

fn around() -> f64 {
    2.0 * SIDES as f64 * RADIUS * (PI / SIDES as f64).sin()
}

#[test]
fn a_force_on_a_stretch_acts_there_only() {
    for (axis, unit) in [(0, 1.0), (1, 1.0), (2, 1.0), (2, 25.4), (2, 1e-3)] {
        let surface = plate(PLAIN, axis, unit);
        let triangles = wall(&surface, PLAIN, axis, unit);
        for (low, high) in [(0.0, 1.0), (1.3, 1.5), (4.1, 9.0)] {
            let per_area = FaceCondition::Force {
                triangles: triangles.clone(),
                force: [3.0, -5.0, 7.0],
                per: Per::Area,
                aim: None,
            };
            let top: f64 = f64::min(high, THICK);
            for cell in [0.5, 1.1] {
                let load = within(depth(low, high, axis, unit), per_area.clone());
                let (grid, placed) = on_grid(&surface, cell * unit, &[load, edge(&surface, axis, unit)]).unwrap();
                let loads = placed.problem.load.as_chunks::<3>().0;
                let sum: f64 = loads.iter().map(|f| f[1]).sum();
                close(sum, -5.0 * around() * (top - low) * unit * unit, 1e-9);
                let moment: f64 = loads
                    .iter()
                    .enumerate()
                    .map(|(n, f)| f[1] * at_node(&grid, n)[axis])
                    .sum();
                close(moment / sum, 0.5 * (low + top) * unit, 1e-9);
            }
        }
    }
    for cut in CUTS {
        let part = meshed(cut, 2, 1.0);
        let load = |force| total(wall(&part.surface, PLAIN, 2, 1.0), force);
        let spot = depth(1.3, 2.0, 2, 1.0);
        let problem = on_mesh(
            &part,
            &[within(spot, load([0.0, 0.0, 8.0])), edge(&part.surface, 2, 1.0)],
        )
        .unwrap();
        let points = &part.volume.as_ref().unwrap().mesh.points;
        let loads = || points.iter().zip(problem.load.as_chunks::<3>().0);
        close(loads().map(|(_, f)| f[2]).sum(), 8.0, 1e-9);
        close(loads().map(|(p, f)| p[2] * f[2]).sum::<f64>() / 8.0, 1.65, 1e-9);
    }
}

#[test]
fn a_stretch_of_a_flat_face_is_a_strip() {
    let surface = open("", &text(&cuboid([0.0; 3], [20.0, 12.0, 4.0], 3)))
        .unwrap()
        .surface;
    let top = where_all(&surface, |p| p[2] == 4.0);
    // Along (3, 4) from the corner: x · 0.6 + y · 0.8 between 6 and 7
    let spot = Spot::Stretch {
        from: [3.6, 4.8, 0.0],
        to: [4.2, 5.6, 0.0],
    };
    let hold = FaceCondition::Fixed {
        triangles: top,
        components: [true; 3],
    };
    let (_, placed) = on_grid(&surface, 0.8, &[within(spot, hold)]).unwrap();
    let corner = |x: f64| 0.5 * (x / 0.6) * (x / 0.8);
    close(
        placed.problem.face_springs.iter().map(area).sum(),
        corner(7.0) - corner(6.0),
        1e-9,
    );
}

#[test]
fn a_bolt_with_the_whole_wall_as_its_stretch_is_the_same_bolt() {
    for outline in [PLAIN, CHAMFER, BORE] {
        let surface = plate(outline, 2, 1.0);
        let whole = bolt(wall(&surface, outline, 2, 1.0), None, [true; 2]);
        let plain = on_grid(&surface, 0.7, std::slice::from_ref(&whole)).unwrap().1.problem;
        for (low, high) in [(0.0, outline[0][1]), (-4.0, 9.0)] {
            let there = on_grid(&surface, 0.7, &[within(depth(low, high, 2, 1.0), whole.clone())]);
            let there = there.unwrap().1.problem;
            assert!(there.contacts == plain.contacts && there.face_springs == plain.face_springs);
            assert!(there.zones == plain.zones);
        }
    }
}

#[test]
fn a_head_inside_a_hole_sits_on_its_whole_ring_below_an_empty_pocket() {
    for axis in 0..3 {
        let surface = plate(PLAIN, axis, 1.0);
        let triangles = wall(&surface, PLAIN, axis, 1.0);
        let push = turn([0.0, 0.0, 1.0], axis);
        for (up, head) in [(true, None), (false, None), (true, Some(9.0))] {
            let radius = head.unwrap_or(4.0 * RADIUS) / 2.0;
            let place = if up { 2.9 } else { 3.1 };
            let spot = if up {
                depth(-1.0, place, axis, 1.0)
            } else {
                depth(place, 7.0, axis, 1.0)
            };
            for cell in [0.4, 1.0, 1.7, 2.6] {
                let one = within(spot, bolt(triangles.clone(), head, [!up, up]));
                let (grid, placed) = on_grid(&surface, cell, &[one]).unwrap();
                let Placed { problem, inside, .. } = placed;
                let has = |cell: usize| inside[cell].iter().any(|x| *x > 0.0);
                let push = if up { push } else { push.map(|x| 0.0 - x) };
                let ring = PI * (radius * radius - RADIUS * RADIUS);
                close(seat(&problem.contacts, push), ring, 1e-9);
                assert!(problem.contacts.iter().all(|c| c.push == push));
                // The band lies in the middle of what is left.
                close(problem.face_springs.iter().map(area).sum(), 0.2 * 2.9 * around(), 1e-9);
                for contact in &problem.contacts {
                    assert!(problem.zones[contact.spring.cell] != Zone::Void && has(contact.spring.cell));
                }
                for (n, zone) in problem.zones.iter().enumerate() {
                    let p = center(&grid, n);
                    let across = p[(axis + 1) % 3].hypot(p[(axis + 2) % 3]);
                    let above = if up { p[axis] > place } else { p[axis] < place };
                    if has(n) && (across - radius).abs() > 1e-9 {
                        assert_eq!(*zone == Zone::Void, across < radius && above, "{p:?}");
                    }
                }
            }
        }
    }
}

#[test]
fn a_stretch_without_a_head_at_its_end_leaves_the_part_alone() {
    let surface = plate(PLAIN, 2, 1.0);
    let spot = depth(0.0, 3.0, 2, 1.0);
    let one = within(spot, bolt(wall(&surface, PLAIN, 2, 1.0), None, [true, false]));
    let problem = on_grid(&surface, 1.0, &[one]).unwrap().1.problem;
    assert!(problem.zones.iter().all(|z| *z != Zone::Void));
    close(seat(&problem.contacts, [0.0, 0.0, -1.0]), 27.0 * PI, 1e-3);
    assert_eq!(seat(&problem.contacts, [0.0, 0.0, 1.0]), 0.0);
}

const SOLID: Parameters = Parameters {
    volume_fraction: 1.0,
    penalty: 3.0,
    epsilon: 1e-6,
    filter_radius: 0.5,
    move_limit: 0.05,
    beta_interval: 10,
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

/// Bolted, and pulled down at one side.
fn tilted(surface: &Surface, bolt: FaceCondition, unit: f64) -> [FaceCondition; 2] {
    let side = where_all(surface, |[x, y, _]| {
        x + 1e-6 * unit > y.abs() && (x.hypot(y) / unit - WIDE).abs() < 0.2
    });
    [bolt, total(side, [0.0, 0.0, -100.0 * unit * unit])]
}

fn sunk(surface: &Surface, unit: f64) -> [FaceCondition; 2] {
    let one = bolt(wall(surface, PLAIN, 2, unit), None, [true; 2]);
    tilted(surface, within(depth(0.0, 3.0, 2, unit), one), unit)
}

fn full(cells: usize) -> State {
    State {
        design: vec![1.0; cells],
        iterations: 0,
        beta: 1.0,
        contact: vec![],
        asymptotes: vec![],
        finished: vec![],
    }
}

fn compliance(mut run: Optimization) -> f64 {
    with(|cx| {
        while run.last().is_none() {
            run.step(cx).unwrap();
        }
    });
    run.last().unwrap().compliance
}

fn in_cubes(surface: &Surface, cell: f64, conditions: &[FaceCondition]) -> f64 {
    let (grid, placed) = on_grid(surface, cell, conditions).unwrap();
    let start = Some(full(grid.cell_count()));
    let run = Optimization::on_cut_grid(&grid, &placed.inside, placed.problem, SOLID, start);
    compliance(run.unwrap())
}

/// Against a part whose hole has the bore for the head.
#[test]
fn the_part_is_as_stiff_as_one_with_the_bore() {
    let bored = plate(BORE, 2, 1.0);
    let conditions = tilted(&bored, bolt(wall(&bored, BORE, 2, 1.0), None, [true; 2]), 1.0);
    let whole = plate(PLAIN, 2, 1.0);
    let off = [1.0, 0.5, 0.25].map(|cell| {
        let [there, here] = [
            in_cubes(&bored, cell, &conditions),
            in_cubes(&whole, cell, &sunk(&whole, 1.0)),
        ];
        println!("{cell}: {here} {there}");
        (here / there - 1.0).abs()
    });
    assert!(off[2] < 0.03 && off[2] < off[0], "{off:?}");
    for unit in [1e-3, 25.4] {
        let there = plate(PLAIN, 2, unit);
        let [one, other] = [
            in_cubes(&whole, 1.0, &sunk(&whole, 1.0)),
            in_cubes(&there, unit, &sunk(&there, unit)),
        ];
        // force² / (stiffness · length)
        close(other, one * unit.powi(3), 1e-6);
    }
}

#[test]
fn a_head_inside_a_hole_sits_on_an_own_mesh_too() {
    let whole = plate(PLAIN, 2, 1.0);
    let cubes = in_cubes(&whole, 0.4, &sunk(&whole, 1.0));
    for cut in CUTS {
        let off = [2, 4].map(|n| {
            let part = meshed(cut, n, 1.0);
            let conditions = sunk(&part.surface, 1.0);
            let problem = on_mesh(&part, &conditions).unwrap();
            let mesh = &part.volume.as_ref().unwrap().mesh;
            for contact in &problem.contacts {
                assert!(problem.zones[contact.spring.cell] != Zone::Void);
            }
            // Whole cells, so by at most one of them too wide or too narrow
            let cell = (WIDE - RADIUS) / (4 * n) as f64;
            let [least, most] = [6.0 - cell, 6.0 + cell].map(|r| PI * (r * r - 9.0) * 0.95);
            let found = seat(&problem.contacts, [0.0, 0.0, 1.0]);
            assert!(found > least && found < most / 0.9, "{cut:?} {n}: {found}");
            close(seat(&problem.contacts, [0.0, 0.0, -1.0]), 27.0 * PI, 0.05);
            let start = Some(full(mesh.kinds.len()));
            compliance(Optimization::on_mesh(mesh, problem, SOLID, start).unwrap()) / cubes - 1.0
        });
        println!("{cut:?} {off:?}");
        let most = if cut == Cut::Tetrahedra { 0.2 } else { 0.12 };
        assert!(off[1].abs() < most, "{cut:?}: {off:?}");
    }
    // Not even one cell beside the hole is deep enough.
    let part = meshed(Cut::Hexahedra, 1, 1.0);
    let one = bolt(wall(&part.surface, PLAIN, 2, 1.0), None, [false, true]);
    let tiny = within(depth(-1.0, 0.1, 2, 1.0), one);
    assert!(refused(on_mesh(&part, &[tiny])).contains("nothing under the head"));
}

fn found(surface: &Surface, triangles: &[u32], spot: Spot) -> Result<Vec<Hole>, JobError> {
    with(|cx| holes(surface, triangles, Some(&spot), cx))
}

#[test]
fn a_hole_knows_its_stretch() {
    let surface = plate(CHAMFER, 2, 1.0);
    let triangles = wall(&surface, CHAMFER, 2, 1.0);
    let [hole] = found(&surface, &triangles, depth(1.0, 4.0, 2, 1.0)).unwrap()[..] else {
        panic!("one hole")
    };
    assert_eq!((hole.sunk, hole.flat, hole.cones), ([true; 2], [true; 2], [false; 2]));
    for (found, exact) in [(hole.ends[0], 1.0), (hole.ends[1], 4.0), (hole.center[2], 2.5)] {
        close(found, exact, 1e-9);
    }
    close(hole.radius, RADIUS, 1e-6);
    // The pocket reaches through the chamfer.
    assert_eq!(hole.wall[0], 0.0);
    close(hole.wall[1], 6.0, 1e-9);

    // The triangles of a mesher lean a little: that closes no hole.
    let surface = open("", &fixture("geometry/bracket.stl")).unwrap().surface;
    let triangles = where_all(&surface, |p| ((p[0] - 50.0).hypot(p[1] - 13.0) - 5.0).abs() < 0.02);
    let [hole] = found(&surface, &triangles, depth(0.0, 6.0, 2, 1.0)).unwrap()[..] else {
        panic!("one hole")
    };
    assert_eq!((hole.sunk, hole.flat), ([false, true], [true; 2]));

    // No head gets in where the hole becomes narrower.
    let surface = plate(NECK, 2, 1.0);
    let triangles = wall(&surface, NECK, 2, 1.0);
    let [hole] = found(&surface, &triangles, depth(0.0, 4.0, 2, 1.0)).unwrap()[..] else {
        panic!("one hole")
    };
    assert_eq!((hole.sunk, hole.flat), ([false, true], [true, false]));
    let one = |ends| within(depth(0.0, 4.0, 2, 1.0), bolt(triangles.clone(), None, ends));
    assert!(refused(on_grid(&surface, 1.0, &[one([false, true])])).contains("condition 1 (bolt)"));
    assert!(on_grid(&surface, 1.0, &[one([true, true])]).is_ok());
}

#[test]
fn what_is_no_stretch_of_a_hole_is_refused() {
    let surface = plate(PLAIN, 2, 1.0);
    let triangles = wall(&surface, PLAIN, 2, 1.0);
    let refused = |spot| {
        refused(on_grid(
            &surface,
            1.0,
            &[within(spot, bolt(triangles.clone(), None, [true; 2]))],
        ))
    };
    assert!(refused(depth(7.0, 9.0, 2, 1.0)).contains("does not reach its faces"));
    let beyond = found(&surface, &triangles, depth(7.0, 9.0, 2, 1.0));
    assert!(self::refused(beyond).contains("nothing of the hole"));
    assert!(refused(depth(1.0, 1.0, 2, 1.0)).contains("two different ends"));
    assert!(refused(depth(1.0, f64::NAN, 2, 1.0)).contains("two different ends"));
    let across = Spot::Stretch {
        from: [0.0; 3],
        to: [1.0, 0.0, 3.0],
    };
    assert!(refused(across).contains("along the hole"));
}

#[test]
fn stretches_have_to_be_images_of_each_other_for_a_symmetry() {
    let surface = plate(PLAIN, 2, 1.0);
    let triangles = wall(&surface, PLAIN, 2, 1.0);
    let by_all = |conditions: &[FaceCondition]| {
        let found = with(|cx| symmetries(&surface, conditions, &[], cx)).unwrap();
        [0, 1, 2].map(|n| found[n] == Allowed::ByAll)
    };
    let hold = |low, high| {
        let triangles = triangles.clone();
        let components = [true; 3];
        within(depth(low, high, 2, 1.0), FaceCondition::Fixed { triangles, components })
    };
    assert_eq!(by_all(&[hold(0.0, 2.0)]), [true, true, false]);
    assert_eq!(by_all(&[hold(2.0, 4.0)]), [true, true, true]);
    assert_eq!(by_all(&[hold(4.0, 2.0)]), [true, true, true]);
    assert_eq!(by_all(&[hold(-1.0, 6.0)]), [true, true, true]);
    assert_eq!(by_all(&[hold(0.0, 2.0), hold(4.0, 6.0)]), [true, true, true]);
    assert_eq!(by_all(&[hold(0.0, 2.0), hold(4.1, 6.0)]), [true, true, false]);
    let one = |low, high, ends| within(depth(low, high, 2, 1.0), bolt(triangles.clone(), None, ends));
    assert_eq!(by_all(&[one(2.0, 4.0, [true; 2])]), [true, true, true]);
    assert_eq!(by_all(&[one(0.0, 3.0, [true; 2])]), [true, true, false]);

    let conditions = sunk(&surface, 1.0);
    let found = with(|cx| {
        [vec![], vec![Turn::mirror(1)]].map(|chosen| {
            let grid = plan(&surface, 0.5, &[Turn::mirror(1)], false, cx).unwrap().grid;
            let of = if chosen.is_empty() {
                Symmetry::new(&[], [false; 3])
            } else {
                topo_geom::place::symmetry(&surface, &conditions, &[], &chosen, false, cx).unwrap()
            };
            let placed = place(&surface, &grid, STEEL, &conditions, Some(&of), cx).unwrap();
            let parameters = Parameters {
                volume_fraction: 0.5,
                ..SOLID
            };
            let inside = Some(placed.inside);
            compliance(Optimization::on_symmetric_grid(&grid, inside, placed.problem, &of, parameters, None).unwrap())
        })
    });
    close(found[1], found[0], 1e-6);
}

/// Two heads whose pockets together leave no cell between them
#[test]
fn a_head_does_not_rest_on_what_another_pocket_empties() {
    let surface = plate(PLAIN, 2, 1.0);
    let one = bolt(wall(&surface, PLAIN, 2, 1.0), None, [true; 2]);
    let between = |low, high| within(depth(low, high, 2, 1.0), one.clone());
    for (low, high) in [(2.6, 3.4), (2.9, 3.3)] {
        assert!(refused(on_grid(&surface, 1.0, &[between(low, high)])).contains("nothing under the head"));
    }
    let on_solid = |problem: &Problem| {
        let contacts = problem.contacts.iter();
        assert!(contacts.clone().count() > 0);
        assert!(
            contacts
                .map(|c| c.spring.cell)
                .all(|cell| problem.zones[cell] != Zone::Void)
        );
    };
    on_solid(&on_grid(&surface, 1.0, &[between(2.4, 3.6)]).unwrap().1.problem);
    for cut in CUTS {
        let part = meshed(cut, 1, 1.0);
        let one = bolt(wall(&part.surface, PLAIN, 2, 1.0), None, [true; 2]);
        match on_mesh(&part, &[within(depth(2.6, 3.4, 2, 1.0), one)]) {
            Ok(problem) => on_solid(&problem),
            Err(JobError::BadInput(what)) => assert!(what.contains("nothing under the head"), "{what}"),
            Err(other) => panic!("{other}"),
        }
    }
}

/// A hole drilled into the plate: its tip is a cone.
#[test]
fn a_tip_closes_a_hole_and_its_pieces_beyond_the_stretch_do_not_count() {
    const TIP: Outline = &[[3.0, 4.5], [0.001, 5.5], [0.001, 6.0]];
    let surface = plate(TIP, 2, 1.0);
    let triangles = wall(&surface, TIP, 2, 1.0);
    let [hole] = found(&surface, &triangles, depth(0.0, 2.5, 2, 1.0)).unwrap()[..] else {
        panic!("one hole")
    };
    assert_eq!((hole.sunk, hole.flat), ([false, true], [true, false]));

    // A groove divides the wall.
    const GROOVE: Outline = &[[3.0, 2.5], [4.0, 2.5], [4.0, 4.0], [3.0, 4.0], [3.0, 6.0]];
    let surface = plate(GROOVE, 2, 1.0);
    let both = wall(&surface, PLAIN, 2, 1.0);
    let holes = found(&surface, &both, depth(0.0, 2.0, 2, 1.0)).unwrap();
    assert_eq!(holes.len(), 1);
    close(holes[0].ends[1], 2.0, 1e-9);
    let one = within(depth(0.0, 2.0, 2, 1.0), bolt(both, None, [true, false]));
    assert!(on_grid(&surface, 1.0, &[one]).is_ok());
}

/// The plate as a square whose sides lean, with the hole beside its middle: none of the parts with a mesh in even rows.
fn block(outline: Outline, unit: f64) -> Surface {
    let mut surface = plate(outline, 2, unit);
    for p in &mut surface.points {
        let r = p[0].hypot(p[1]);
        if (r / unit - WIDE).abs() < 1e-3 {
            let far = (WIDE + 0.25 * p[2] / unit) * unit / p[0].abs().max(p[1].abs());
            *p = [far * p[0] + 2.0 * unit, far * p[1], p[2]];
        }
    }
    surface
}

/// With the outer side pushed along the axis. The mesh does not follow the edges of the bore exactly.
fn once_more(result: &Surface, part: &Surface, spot: Option<Spot>, unit: f64, size: f64) -> Recalculated {
    let result = result.clone();
    let hole = where_all(part, |p| (p[0].hypot(p[1]) / unit - RADIUS).abs() < 1e-3);
    let mut held = bolt(hole, Some(12.0 * unit), [true; 2]);
    if let Some(spot) = spot {
        held = within(spot, held);
    }
    let outer = where_all(part, |p| p[0].hypot(p[1]) / unit > 7.9);
    let outer = outer
        .into_iter()
        .filter(|t| {
            let z = part.triangles[*t as usize].map(|p| part.points[p as usize][2]);
            z != [z[0]; 3]
        })
        .collect();
    let conditions = vec![held, total(outer, [0.0, 0.0, 50.0 * unit * unit])];
    with(|cx| {
        let grid = plan(part, unit, &[], false, cx)?.grid;
        let mut job = Recalculation::new(result, part, STEEL, conditions, size * unit, grid, cx)?;
        while job.step(cx)? == Status::Running {}
        Ok::<_, JobError>(job.take().unwrap())
    })
    .unwrap()
}

/// As if the part had the bore from the start. The first size is too large for the hole.
#[test]
fn a_result_with_a_sunk_head_can_be_calculated_once_more() {
    let values = |made: &Recalculated, unit: f64| match &made.values.effects[..] {
        [Effect::Holds { force, .. }, Effect::Moved { displacement, .. }] => {
            [force[2] / (unit * unit), displacement[2] / unit]
        }
        other => panic!("{other:?}"),
    };
    let mut moved = vec![];
    for (size, unit) in [(2.7, 1.0), (1.3, 1.0), (1.3, 25.4)] {
        let result = block(BORE, unit);
        let made = once_more(&result, &block(PLAIN, unit), Some(depth(0.0, 3.0, 2, unit)), unit, size);
        let bored = once_more(&result, &result, None, unit, size);
        let [[force, by], other] = [&made, &bored].map(|r| values(r, unit));
        close(force, -50.0, 1e-6);
        close(by, other[1], 1e-9);
        let first = made.larger.unwrap().1.size / unit;
        assert!(if size > 2.0 {
            first < size
        } else {
            (first - size).abs() < 1e-9
        });
        moved.push(by);
    }
    close(moved[0], moved[1], 0.1);
    // The mesh of a mirrored part depends on rounding.
    close(moved[2], moved[1], 1e-2);
}

/// A pad lower than what a node may be moved, and a chamfer that a mesh may leave out in one place and not in another.
#[test]
fn what_lies_close_to_a_seat_stays_apart_from_it() {
    const PAD: Outline = &[[3.0, 6.1], [4.0, 6.1], [4.0, 6.0]];
    let part = plate(PAD, 2, 1.0);
    assert!(once_more(&part, &part, None, 1.0, 1.3).larger.is_some());
    let part = block(CHAMFER, 1.0);
    let made = once_more(&part, &part, None, 1.0, 1.3);
    let first = made.larger.unwrap().1;
    let [a, b] = [&made.values, &first].map(|v| match v.effects[1] {
        Effect::Moved { displacement, .. } => displacement[2],
        _ => 0.0,
    });
    // The force pulls the plate against the head on the chamfer.
    close(a, b, 0.05);
}
