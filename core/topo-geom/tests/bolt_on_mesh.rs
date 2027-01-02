//! Bolts through a part on its own mesh, against the same part in cubes; and holes that widen at their ends.

mod support;

use std::f64::consts::PI;
use support::*;
use topo_core::discretization::Grid;
use topo_core::job::{CancelWord, Context, Job, JobError};
use topo_core::opt::{Optimization, State};
use topo_core::pool::NativePool;
use topo_core::problem::{Contact, FaceSpring, Material, Parameters, Problem};
use topo_geom::place::{FaceCondition, Hole, Per, Placed, holes, place, place_on_mesh, plan};
use topo_geom::{Part, Surface};

const STEEL: Material = Material {
    young: 210_000.0,
    poisson: 0.3,
};
const SOLID: Parameters = Parameters {
    volume_fraction: 1.0,
    penalty: 3.0,
    epsilon: 1e-6,
    filter_radius: 1.0,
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

fn with<T>(threads: usize, run: impl FnOnce(&Context<'_>) -> T) -> T {
    let (pool, cancel) = (NativePool::new(threads).unwrap(), CancelWord::new());
    run(&Context {
        pool: &pool,
        cancel: &cancel,
        id: 1,
    })
}

/// A round plate, 6 thick, with a hole of radius 3 along z that widens at its upper end.
const THICK: f64 = 6.0;
const RADIUS: f64 = 3.0;
const WIDE: f64 = 10.0;

/// The outline of the upper end of the hole: radius and height, from the wall outward.
type Outline = &'static [[f64; 2]];
const PLAIN: Outline = &[[3.0, 6.0]];
const CHAMFER: Outline = &[[3.0, 5.4], [3.6, 6.0]];
const SUNK: Outline = &[[3.0, 3.0], [6.0, 6.0]];
/// A countersink below a wide bore: no flat face at its rim.
const DEEP: Outline = &[[3.0, 2.0], [5.0, 4.0], [5.0, 6.0]];
/// A wide bore with a flat shoulder.
const BORE: Outline = &[[3.0, 3.0], [6.0, 3.0], [6.0, 6.0]];
/// Around a boss, 1 high and 5 in radius, and as deep as it is high.
const BOSS: Outline = &[[3.0, 5.0], [4.0, 6.0], [5.0, 6.0], [5.0, 5.0], [WIDE, 5.0]];

/// An edge rounded with this radius, in so many steps.
fn rounded(radius: f64, steps: usize) -> Outline {
    let at = |i: usize| {
        let angle = 0.5 * PI * i as f64 / steps as f64;
        [
            RADIUS + radius * (1.0 - angle.cos()),
            THICK - radius * (1.0 - angle.sin()),
        ]
    };
    Vec::leak((0..=steps).map(at).collect())
}

/// `sides` around, and with more than one of `fine` finer along z and the radius.
fn plate(outline: Outline, sides: usize, length: f64) -> Surface {
    surface(&triangles(outline, sides, length))
}

fn surface(triangles: &[Triangle]) -> Surface {
    open("", &text(triangles)).unwrap().surface
}

fn triangles(outline: Outline, sides: usize, length: f64) -> Vec<Triangle> {
    let around = |[r, z]: [f64; 2], u: f64| {
        let angle = 2.0 * PI * u.fract();
        [length * r * angle.cos(), length * r * angle.sin(), length * z]
    };
    let mut path = vec![[WIDE, 0.0], [RADIUS, 0.0]];
    path.extend(outline);
    if outline.last().unwrap()[0] < WIDE {
        path.push([WIDE, THICK]);
    }
    path.push([WIDE, 0.0]);
    let between = |a: [f64; 2], b: [f64; 2], v: f64| {
        if v == 1.0 {
            b
        } else {
            [a[0] + v * (b[0] - a[0]), a[1] + v * (b[1] - a[1])]
        }
    };
    let all = path
        .windows(2)
        .map(|p| patch(sides, 2, |u, v| around(between(p[0], p[1], v), 1.0 - u)));
    all.collect::<Vec<_>>().concat()
}

fn wall(surface: &Surface, outline: Outline, length: f64) -> Vec<u32> {
    where_all(surface, |[x, y, z]| {
        (x.hypot(y) / length - RADIUS).abs() < 1e-3 && z / length < outline[0][1] + 1e-3
    })
}

fn bolt(triangles: Vec<u32>, head: Option<f64>, ends: [bool; 2]) -> FaceCondition {
    FaceCondition::Bolt { triangles, head, ends }
}

fn area(spring: &FaceSpring) -> f64 {
    let diagonal: f64 = [0, 8, 15, 21, 26, 30, 33, 35].iter().map(|i| spring.shape[*i]).sum();
    2.0 * spring.shape.iter().sum::<f64>() - diagonal
}

/// The area on which the upper head pushes, and the least and greatest height of it in cells.
fn seat(contacts: &[Contact]) -> f64 {
    contacts
        .iter()
        .filter(|c| c.push[2] > 0.0)
        .map(|c| area(&c.spring))
        .sum()
}

fn in_cubes(surface: &Surface, cell: f64, conditions: &[FaceCondition]) -> Result<(Grid, Placed), JobError> {
    with(2, |cx| {
        let grid = plan(surface, cell, &[], false, cx)?.grid;
        Ok((grid, place(surface, &grid, STEEL, conditions, None, cx)?))
    })
}

/// Against the areas of rings and cones.
#[test]
fn a_head_lies_around_a_chamfer_or_in_a_countersink() {
    let flat = |from: f64, to: f64| PI * (to * to - from * from);
    let cone = |from: f64, to: f64| flat(from, to) * 2f64.sqrt();
    for (outline, head, expected) in [
        (PLAIN, None, flat(3.0, 6.0)),
        (CHAMFER, None, flat(3.6, 6.0)),
        (CHAMFER, Some(16.0), flat(3.6, 8.0)),
        (CHAMFER, Some(7.0), cone(3.0, 3.5)),
        (rounded(1.0, 4), None, flat(4.0, 6.0)),
        (rounded(1.0, 30), None, flat(4.0, 6.0)),
        (rounded(0.3, 30), None, flat(3.3, 6.0)),
        (rounded(2.0, 30), None, flat(5.0, 6.25)),
        (rounded(2.0, 90), Some(16.0), flat(5.0, 8.0)),
        (BOSS, None, flat(4.0, 5.0)),
        (SUNK, None, cone(3.0, 6.0)),
        (SUNK, Some(9.0), cone(3.0, 4.5)),
        (SUNK, Some(16.0), flat(6.0, 8.0)),
        (DEEP, None, cone(3.0, 5.0)),
        (DEEP, Some(16.0), cone(3.0, 5.0)),
        (BORE, None, flat(3.0, 6.0)),
        (BORE, Some(16.0), flat(3.0, 6.0)),
    ] {
        for length in [1.0, 1e-3] {
            let part = plate(outline, 96, length);
            let head = head.map(|d| d * length);
            let condition = bolt(wall(&part, outline, length), head, [true; 2]);
            let (_, placed) = in_cubes(&part, 0.7 * length, &[condition]).unwrap();
            close(seat(&placed.problem.contacts), expected * length * length, 3e-3);
        }
    }
}

#[test]
fn a_hole_knows_how_wide_it_gets() {
    let found = |outline: Outline| -> Hole {
        let part = plate(outline, 64, 1.0);
        with(2, |cx| holes(&part, &wall(&part, outline, 1.0), None, cx)).unwrap()[0]
    };
    for (outline, rim, flat) in [
        (PLAIN, [3.0, 6.0], true),
        (CHAMFER, [3.6, 6.0], true),
        (rounded(1.0, 30), [4.0, 6.0], true),
        (BOSS, [4.0, 6.0], true),
        (SUNK, [6.0, 6.0], true),
        (DEEP, [5.0, 4.0], false),
        (BORE, [3.0, 3.0], true),
    ] {
        let hole = found(outline);
        assert_eq!(hole.flat, [true, flat], "{outline:?}");
        for (found, expected) in hole.rims.as_flattened().iter().zip([3.0, 0.0, rim[0], rim[1]]) {
            assert!((found - expected).abs() < 1e-5, "{outline:?}: {found} {expected}");
        }
    }
}

/// Whether a widening is a chamfer or a countersink must not turn with the rounding of a unit; neither may a coarse
/// circle hide it.
#[test]
fn units_and_coarse_circles_do_not_move_the_head() {
    const LIMIT: Outline = &[[3.0, 4.5], [4.5, 6.0]];
    for length in [1.0, 0.1, 1e-3, 1.0 / 25.4, 1e6] {
        let part = plate(LIMIT, 48, length);
        let condition = bolt(wall(&part, LIMIT, length), None, [true; 2]);
        let (_, placed) = in_cubes(&part, 0.7 * length, &[condition]).unwrap();
        let expected = PI * (36.0 - 4.5 * 4.5);
        close(seat(&placed.problem.contacts), expected * length * length, 5e-3);
    }
    const WIDE_ANGLE: Outline = &[[3.0, 4.9], [6.0, 6.0]];
    for outline in [SUNK, WIDE_ANGLE] {
        for sides in [8, 9, 12] {
            let part = plate(outline, sides, 1.0);
            let hole = with(2, |cx| holes(&part, &wall(&part, outline, 1.0), None, cx)).unwrap()[0];
            assert_eq!((hole.cones, hole.flat), ([false, true], [true; 2]), "{sides}");
        }
    }
}

fn in_four(triangles: &[Triangle]) -> Vec<Triangle> {
    let four = |[a, b, c]: &Triangle| {
        let [x, y, z] = [(a, b), (b, c), (c, a)].map(|(p, q)| std::array::from_fn(|d| 0.5 * (p[d] + q[d])));
        [[*a, x, z], [x, *b, y], [z, y, *c], [x, y, z]]
    };
    triangles.iter().flat_map(four).collect()
}

/// The area under an upper head on a part whose wall reaches up to `top`.
fn seat_on(all: &[Triangle], top: f64, head: f64) -> f64 {
    let part = surface(all);
    let wall = where_all(&part, |[x, y, z]| x.hypot(y) < RADIUS + 1e-3 && z < top + 1e-3);
    let (_, placed) = in_cubes(&part, 0.7, &[bolt(wall, Some(head), [true; 2])]).unwrap();
    seat(&placed.problem.contacts)
}

#[test]
fn finer_triangles_and_one_without_an_area_do_not_move_the_head() {
    for (outline, sides) in [(CHAMFER, 16), (CHAMFER, 48), (SUNK, 16), (SUNK, 48)] {
        let coarse = triangles(outline, sides, 1.0);
        let top = outline[0][1];
        close(seat_on(&in_four(&coarse), top, 12.0), seat_on(&coarse, top, 12.0), 1e-6);
    }

    // The side a, b of a triangle in the countersink gets a point; one without an area closes the gap to its neighbor.
    let mut all = triangles(SUNK, 48, 1.0);
    let whole = seat_on(&all, SUNK[0][1], 12.0);
    let middle = |[a, b, _]: &Triangle| -> [f64; 3] { std::array::from_fn(|d| 0.5 * (a[d] + b[d])) };
    let inside = |t: &Triangle| (middle(t)[2] - 5.25).abs() < 0.1 && t[0][2] != t[1][2];
    let at = all.iter().position(inside).unwrap();
    let ([a, b, c], m) = (all[at], middle(&all[at]));
    all[at] = [a, m, c];
    all.extend([[m, b, c], [a, b, m]]);
    close(seat_on(&all, SUNK[0][1], 12.0), whole, 1e-6);

    // Within the rounding under the head, but not at the far corners of the plate.
    let leaning: Vec<Triangle> = triangles(PLAIN, 48, 1.0)
        .iter()
        .map(|t| t.map(|[x, y, z]| [x, y, if z == THICK { z + 2.9e-4 * x } else { z }]))
        .collect();
    let whole = seat_on(&in_four(&in_four(&leaning)), THICK, 14.0);
    close(whole, PI * 40.0, 5e-3);
    close(seat_on(&leaning, THICK, 14.0), whole, 1e-3);
}

/// A flat head has no hold in a rounded edge.
#[test]
fn a_head_must_be_wider_than_a_rounded_edge() {
    let outline = rounded(1.0, 30);
    let part = plate(outline, 64, 1.0);
    let result = in_cubes(&part, 0.7, &[bolt(wall(&part, outline, 1.0), Some(7.5), [true; 2])]);
    let Err(JobError::BadInput(what)) = result else {
        panic!("should be refused")
    };
    assert!(what.contains("where its edge is rounded"), "{what}");
}

fn meshed(outline: Outline, cut: Cut, n: usize, length: f64) -> Part {
    let file = bricks([24 * n, 4 * n, 4 * n], cut, true, |[u, r, z]| {
        let angle = 2.0 * PI * u;
        // The upper half of the layers follows the outline.
        let end = *outline.last().unwrap();
        let start = if outline == PLAIN {
            [RADIUS, 0.5 * THICK]
        } else {
            outline[0]
        };
        let inner = if z <= 0.5 {
            [RADIUS, 2.0 * z * start[1]]
        } else {
            let v = 2.0 * z - 1.0;
            [start[0] + v * (end[0] - start[0]), start[1] + v * (end[1] - start[1])]
        };
        let outer = [WIDE, z * THICK];
        let [r, z] = [0, 1].map(|d| length * (inner[d] + r * (outer[d] - inner[d])));
        [r * angle.cos(), r * angle.sin(), z]
    });
    open("a.vtk", &file).unwrap()
}

/// The wall of the hole bolted, and a force that pulls one side of the plate down.
fn tilted(surface: &Surface, outline: Outline, ends: [bool; 2], length: f64) -> [FaceCondition; 2] {
    let side = where_all(surface, |[x, y, _]| {
        x + 1e-6 * length > y.abs() && (x.hypot(y) / length - WIDE).abs() < 0.2
    });
    [
        bolt(wall(surface, outline, length), None, ends),
        FaceCondition::Force {
            triangles: side,
            force: [0.0, 0.0, -100.0],
            per: Per::Total,
            aim: None,
        },
    ]
}

fn on_mesh(part: &Part, conditions: &[FaceCondition]) -> Result<Problem, JobError> {
    let volume = part.volume.as_ref().unwrap();
    with(2, |cx| {
        place_on_mesh(&part.surface, volume, STEEL, conditions, None, false, cx).map(|(problem, _)| problem)
    })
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
    with(4, |cx| {
        while run.last().is_none() {
            run.step(cx).unwrap();
        }
    });
    run.last().unwrap().compliance
}

/// With 28 hexahedra through the plate and cubes of 0.13 mm they are within 2 %.
#[test]
fn a_solid_plate_is_as_stiff_on_its_mesh_as_in_cubes() {
    for outline in [PLAIN, CHAMFER, SUNK] {
        let surface = plate(outline, 96, 1.0);
        let conditions = tilted(&surface, outline, [true; 2], 1.0);
        let (grid, placed) = in_cubes(&surface, 0.4, &conditions).unwrap();
        let start = Some(full(grid.cell_count()));
        let cubes = compliance(Optimization::on_cut_grid(&grid, &placed.inside, placed.problem, SOLID, start).unwrap());
        for cut in CUTS {
            let off = [1, 3].map(|n| {
                let part = meshed(outline, cut, n, 1.0);
                let problem = on_mesh(&part, &tilted(&part.surface, outline, [true; 2], 1.0)).unwrap();
                let mesh = &part.volume.as_ref().unwrap().mesh;
                let start = Some(full(mesh.kinds.len()));
                (compliance(Optimization::on_mesh(mesh, problem, SOLID, start).unwrap()) / cubes - 1.0).abs()
            });
            // Tetrahedra with a node at each corner are known to be too stiff.
            let most = if cut == Cut::Tetrahedra { 0.13 } else { 0.1 };
            assert!(off[1] < most && off[1] < 0.5 * off[0], "{outline:?} {cut:?}: {off:?}");
        }
    }
}

/// The pieces of the surface under head and nut and in the middle of the wall belong to whole triangles or parts of them.
#[test]
fn the_pieces_on_a_mesh_add_up_to_the_area() {
    for (outline, top) in [(PLAIN, 27.0), (CHAMFER, 36.0 - 3.6 * 3.6), (SUNK, 27.0 * 2f64.sqrt())] {
        for cut in CUTS {
            let part = meshed(outline, cut, 3, 1.0);
            let problem = on_mesh(&part, &tilted(&part.surface, outline, [true; 2], 1.0)).unwrap();
            close(seat(&problem.contacts), PI * top, 5e-3);
            let below = problem.contacts.iter().filter(|c| c.push[2] < 0.0);
            close(below.map(|c| area(&c.spring)).sum(), PI * 27.0, 5e-3);
            let band: f64 = problem.face_springs.iter().map(area).sum();
            close(band, 0.2 * outline[0][1] * 2.0 * PI * RADIUS, 5e-3);
        }
    }
}

/// So many iterations on this mesh: compliance and state.
fn run(cut: Cut, length: f64, threads: usize, start: Option<State>, until: usize) -> (f64, State) {
    let part = meshed(CHAMFER, cut, 2, length);
    let mut conditions = tilted(&part.surface, CHAMFER, [true; 2], length);
    if let FaceCondition::Force { force, .. } = &mut conditions[1] {
        *force = force.map(|f| f * length * length);
    }
    let problem = on_mesh(&part, &conditions).unwrap();
    let parameters = Parameters {
        volume_fraction: 0.4,
        filter_radius: 1.5 * length,
        max_iterations: 20,
        ..SOLID
    };
    let mut run = Optimization::on_mesh(&part.volume.as_ref().unwrap().mesh, problem, parameters, start).unwrap();
    with(threads, |cx| {
        while run.state().iterations < until {
            run.step(cx).unwrap();
        }
    });
    (run.last().unwrap().compliance, run.state().clone())
}

#[test]
fn threads_units_and_a_pause_change_nothing_on_a_mesh() {
    for cut in [Cut::Prisms, Cut::Mixed] {
        let (compliance, state) = run(cut, 1.0, 4, None, 20);
        assert!(state.contact.contains(&true) && state.contact.contains(&false));
        let (one, same) = run(cut, 1.0, 1, None, 20);
        assert_eq!(
            (one, &same.design, &same.contact),
            (compliance, &state.design, &state.contact)
        );
        let half = run(cut, 1.0, 4, None, 9).1;
        let (resumed, same) = run(cut, 1.0, 4, Some(half), 20);
        close(resumed, compliance, 1e-3);
        assert_eq!(same.contact.len(), state.contact.len());
        // Force per area is the same, so the work goes with the volume.
        let (in_meters, _) = run(cut, 1e-3, 4, None, 20);
        close(in_meters, compliance * 1e-9, 1e-3);
    }
}

/// Only the side that the part tilts onto holds: the side with the force lies on the lower end, the other one hangs on
/// the upper end.
#[test]
fn a_part_on_a_mesh_pushes_where_it_tilts_to() {
    let part = meshed(SUNK, Cut::Hexahedra, 2, 1.0);
    let problem = on_mesh(&part, &tilted(&part.surface, SUNK, [true; 2], 1.0)).unwrap();
    let mesh = &part.volume.as_ref().unwrap().mesh;
    let places: Vec<(f64, bool)> = problem
        .contacts
        .iter()
        .map(|c| {
            let nodes = &mesh.nodes[8 * c.spring.cell..][..8];
            let mean = |d: usize| nodes.iter().map(|p| mesh.points[*p as usize][d]).sum::<f64>() / nodes.len() as f64;
            (mean(0), mean(2) > 0.5 * THICK)
        })
        .collect();
    let start = Some(full(mesh.kinds.len()));
    let mut run = Optimization::on_mesh(mesh, problem, SOLID, start).unwrap();
    with(2, |cx| {
        while run.last().is_none() {
            run.step(cx).unwrap();
        }
    });
    let mean = |upper: bool| {
        let held = || {
            places
                .iter()
                .zip(&run.state().contact)
                .filter(|((_, up), holds)| *up == upper && **holds)
        };
        assert!(held().count() > 0);
        held().map(|((x, _), _)| x).sum::<f64>() / held().count() as f64
    };
    assert!(mean(false) > 0.5 && mean(true) < -0.5, "{} {}", mean(false), mean(true));
}
