//! Bolts through holes: which walls are holes, the rings under head and nut, and what holds a part between them.

mod support;

use std::f64::consts::PI;
use support::*;
use topo_core::discretization::Grid;
use topo_core::job::{CancelWord, Context, Job, JobError};
use topo_core::opt::Optimization;
use topo_core::pool::NativePool;
use topo_core::problem::{Contact, FaceSpring, Material, Parameters, Zone};
use topo_geom::Surface;
use topo_geom::place::{FaceCondition, Hole, Per, Placed, holes, place, plan};

const STEEL: Material = Material {
    young: 210_000.0,
    poisson: 0.3,
};

fn with<T>(run: impl FnOnce(&Context<'_>) -> T) -> T {
    let (pool, cancel) = (NativePool::new(2).unwrap(), CancelWord::new());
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

fn surface(triangles: &[Triangle]) -> Surface {
    open("", &text(triangles)).unwrap().surface
}

/// Of the plates.
const HALF: f64 = 10.0;
const THICK: f64 = 6.0;
const RADIUS: f64 = 3.0;
const SIDES: usize = 64;

/// A square plate around the origin with a round hole along z, from z = 0 to `THICK`. `bend` moves its points; `floor`
/// closes the lower end of the hole.
fn plate(bend: impl Fn([f64; 3]) -> [f64; 3], floor: bool) -> Vec<Triangle> {
    plate_with(SIDES, bend, floor)
}

fn plate_with(sides: usize, bend: impl Fn([f64; 3]) -> [f64; 3], floor: bool) -> Vec<Triangle> {
    let on_hole = |u: f64, z: f64| {
        let angle = 2.0 * PI * u.fract();
        [RADIUS * angle.cos(), RADIUS * angle.sin(), z]
    };
    let on_edge = |u: f64, z: f64| {
        let [x, y, _] = on_hole(u, z);
        let far = x.abs().max(y.abs());
        [HALF * x / far, HALF * y / far, z]
    };
    let between = |u: f64, v: f64, z: f64| {
        let (a, b) = (on_hole(u, z), on_edge(u, z));
        std::array::from_fn(|d| if v == 1.0 { b[d] } else { a[d] + v * (b[d] - a[d]) })
    };
    let low = if floor { -2.0 } else { 0.0 };
    let mut all = vec![
        patch(sides, 3, |u, v| between(u, 1.0 - v, THICK)),
        patch(sides, 3, |u, v| on_hole(u, THICK * (1.0 - v))),
        patch(sides, 1, |u, v| on_edge(u, low + (THICK - low) * v)),
    ];
    if floor {
        all.push(patch(sides, 1, |u, v| on_hole(u, 0.0).map(|x| x * v)));
        all.push(turned(&patch(sides, 1, |u, v| {
            let [x, y, _] = on_edge(u, 0.0);
            [x * v, y * v, low]
        })));
        // Seen from above the floor turns the other way than the bottom.
        let last = all.len() - 2;
        all[last] = turned(&all[last]);
        all[last + 1] = turned(&all[last + 1]);
    } else {
        all.push(patch(sides, 3, |u, v| between(u, v, 0.0)));
    }
    all.concat().into_iter().map(|t| t.map(&bend)).collect()
}

/// The triangles with all corners on the wall of the hole of a plate; `straight` undoes what bent it.
fn wall(surface: &Surface, straight: impl Fn([f64; 3]) -> [f64; 3]) -> Vec<u32> {
    let on_wall = |p: &u32| {
        let [x, y, _] = straight(surface.points[*p as usize]);
        (x.hypot(y) - RADIUS).abs() < 1e-3
    };
    let flat = |t: &[u32; 3]| {
        let z = t.map(|p| straight(surface.points[p as usize])[2]);
        (z[0] - z[1]).abs() < 1e-6 && (z[0] - z[2]).abs() < 1e-6
    };
    let triangles = (0..).zip(&surface.triangles);
    triangles
        .filter(|(_, t)| t.iter().all(on_wall) && !flat(t))
        .map(|(i, _)| i)
        .collect()
}

fn same(p: [f64; 3]) -> [f64; 3] {
    p
}

fn found(surface: &Surface, triangles: &[u32]) -> Result<Vec<Hole>, JobError> {
    with(|cx| holes(surface, triangles, None, cx))
}

fn grid(surface: &Surface, cell: f64, by: f64) -> Grid {
    let grid = with(|cx| plan(surface, cell, &[], false, cx)).unwrap().grid;
    Grid {
        cells: grid.cells.map(|c| c + 1),
        size: grid.size,
        origin: grid.origin.map(|x| x - by * cell),
    }
}

fn bolted(surface: &Surface, grid: &Grid, bolt: FaceCondition) -> Result<Placed, JobError> {
    with(|cx| place(surface, grid, STEEL, &[bolt], None, cx))
}

fn bolt(triangles: &[u32], head: Option<f64>) -> FaceCondition {
    FaceCondition::Bolt {
        triangles: triangles.to_vec(),
        head,
        ends: [true; 2],
    }
}

fn area(spring: &FaceSpring) -> f64 {
    let diagonal: f64 = [0, 8, 15, 21, 26, 30, 33, 35].iter().map(|i| spring.shape[*i]).sum();
    2.0 * spring.shape.iter().sum::<f64>() - diagonal
}

fn close(found: f64, expected: f64, within: f64) {
    assert!((found / expected - 1.0).abs() < within, "{found} instead of {expected}");
}

#[test]
fn a_hole_is_recognized_along_every_axis() {
    // Turning the axes in a circle keeps the triangles facing outward.
    for axis in 0..3 {
        let turn = |p: [f64; 3]| std::array::from_fn(|d| p[(d + 2 - axis) % 3] + [5.0, 7.0, 9.0][d]);
        let back = |p: [f64; 3]| {
            let p: [f64; 3] = std::array::from_fn(|d| p[d] - [5.0, 7.0, 9.0][d]);
            std::array::from_fn(|d| p[(d + 1 + axis) % 3])
        };
        let part = surface(&plate(turn, false));
        let [hole] = found(&part, &wall(&part, back)).unwrap()[..] else {
            panic!("one hole")
        };
        assert_eq!((hole.axis, hole.flat), (axis, [true; 2]));
        close(hole.radius, RADIUS, 1e-6);
        let mut center = turn([0.0; 3]);
        center[axis] += THICK / 2.0;
        (0..3).for_each(|d| close(hole.center[d], center[d], 1e-6));
        close(hole.ends[1] - hole.ends[0], THICK, 1e-6);
    }
}

#[test]
fn each_wall_of_the_bracket_is_a_hole_of_its_own() {
    let part = open("bracket.stl", &fixture("geometry/bracket.stl")).unwrap().surface;
    let found = found(&part, &walls_of_bracket(&part, same)).unwrap();
    let mut across: Vec<f64> = found.iter().map(|h| h.center[1]).collect();
    across.sort_by(f64::total_cmp);
    assert_eq!(found.len(), 2);
    close(across[0], 13.0, 1e-5);
    close(across[1], 37.0, 1e-5);
    assert!(found.iter().all(|h| h.axis == 2 && h.flat == [true; 2]));
}

#[test]
fn a_blind_hole_has_one_ring() {
    let part = surface(&plate(same, true));
    let triangles = wall(&part, same);
    let [hole] = found(&part, &triangles).unwrap()[..] else {
        panic!("one hole")
    };
    assert_eq!(hole.flat, [false, true]);
    let placed = bolted(&part, &grid(&part, 1.0, 0.0), bolt(&triangles, None)).unwrap();
    assert!(!placed.problem.contacts.is_empty() && placed.problem.contacts.iter().all(|c| c.push == [0.0, 0.0, 1.0]));
    let only_below = FaceCondition::Bolt {
        triangles,
        head: None,
        ends: [true, false],
    };
    assert!(refused(bolted(&part, &grid(&part, 1.0, 0.0), only_below)).contains("flat face"));
}

#[test]
fn what_is_no_hole_for_a_bolt_is_refused() {
    let no_hole = "round hole along x, y or z";
    let slanted = |[x, y, z]: [f64; 3]| [x + 0.05 * z, y, z];
    let part = surface(&plate(slanted, false));
    let leaning = wall(&part, |[x, y, z]| [x - 0.05 * z, y, z]);
    assert!(!leaning.is_empty());
    assert!(refused(found(&part, &leaning)).contains(no_hole));

    let oval = |[x, y, z]: [f64; 3]| [1.05 * x, y, z];
    let part = surface(&plate(oval, false));
    assert!(refused(found(&part, &wall(&part, |[x, y, z]| [x / 1.05, y, z]))).contains(no_hole));

    let part = surface(&plate(same, false));
    let triangles = wall(&part, same);
    assert!(refused(found(&part, &triangles[..triangles.len() / 2])).contains(no_hole));
    let all: Vec<u32> = (0..part.triangles.len() as u32).collect();
    assert!(refused(found(&part, &all)).contains(no_hole));

    let six = surface(&plate_with(6, same, false));
    assert!(refused(found(&six, &wall(&six, same))).contains(no_hole));
    let eight = surface(&plate_with(8, same, false));
    assert_eq!(found(&eight, &wall(&eight, same)).unwrap().len(), 1);

    // Around a peg the wall faces outward.
    let peg = surface(&cylinder(RADIUS, THICK, SIDES));
    assert!(refused(found(&peg, &wall(&peg, same))).contains(no_hole));

    // Both ends open into a cone.
    let cone = |[x, y, z]: [f64; 3]| {
        [
            x,
            y,
            if z == 0.0 {
                0.2 * (x.hypot(y) - RADIUS)
            } else {
                z - 0.2 * (x.hypot(y) - RADIUS)
            },
        ]
    };
    let part = surface(&plate(
        |p| if p[2] == 0.0 || p[2] == THICK { cone(p) } else { p },
        false,
    ));
    assert!(refused(found(&part, &wall(&part, same))).contains("the hole along z there is neither a flat face"));

    // A shaft: its top is flat only in a strip across the hole.
    for strip in [0.3, 1.0, 2.0] {
        let round = |[x, y, z]: [f64; 3]| [x, y, z - z / THICK * 0.1 * (y.abs() - strip).max(0.0)];
        let part = surface(&plate(round, false));
        let [hole] = found(&part, &wall(&part, same)).unwrap()[..] else {
            panic!("one hole")
        };
        assert_eq!(hole.flat, [true, false], "{strip}");
    }

    let part = surface(&plate(same, false));
    let grid = grid(&part, 1.0, 0.0);
    let small = refused(bolted(&part, &grid, bolt(&triangles, Some(5.0))));
    assert!(
        small.starts_with("condition 1 (bolt)") && small.contains("wider than the hole"),
        "{small}"
    );
}

#[test]
fn the_pieces_of_a_ring_add_up_to_its_area() {
    let part = surface(&plate(same, false));
    let triangles = wall(&part, same);
    let hole = SIDES as f64 / 2.0 * RADIUS * RADIUS * (2.0 * PI / SIDES as f64).sin();
    // Beyond the edge of the plate nothing is left of a head this wide.
    let beyond = |r: f64| {
        if r > HALF {
            r * r * (HALF / r).acos() - HALF * (r * r - HALF * HALF).sqrt()
        } else {
            0.0
        }
    };
    for head in [None, Some(8.0), Some(23.0)] {
        let r = head.unwrap_or(4.0 * RADIUS) / 2.0;
        let ring = PI * r * r - 4.0 * beyond(r) - hole;
        for (cell, by) in [(1.0, 0.0), (1.0, 0.37), (0.7, 0.5), (2.3, 0.013), (0.5, 1e-5)] {
            let placed = bolted(&part, &grid(&part, cell, by), bolt(&triangles, head)).unwrap();
            for push in [-1.0, 1.0] {
                let on = |c: &&Contact| c.push == [0.0, 0.0, push];
                let sum: f64 = placed.problem.contacts.iter().filter(on).map(|c| area(&c.spring)).sum();
                close(sum, ring, 1e-3);
            }
            // The bolt itself holds a fifth of the wall, across its axis only.
            let band: f64 = placed.problem.face_springs.iter().map(area).sum();
            close(
                band,
                0.2 * THICK * 2.0 * SIDES as f64 * RADIUS * (PI / SIDES as f64).sin(),
                1e-6,
            );
            let (across, along) = ([f64::INFINITY, f64::INFINITY, 0.0], [0.0, 0.0, f64::INFINITY]);
            assert!(placed.problem.face_springs.iter().all(|s| s.stiffness == across));
            assert!(placed.problem.contacts.iter().all(|c| c.spring.stiffness == along));
            // It lies around half depth.
            let grid = grid(&part, cell, by);
            for spring in &placed.problem.face_springs {
                let layer = spring.cell / (grid.cells[0] * grid.cells[1]);
                let low = grid.origin[2] + layer as f64 * grid.size[2];
                assert!(low < 0.6 * THICK && low + grid.size[2] > 0.4 * THICK, "{low}");
            }
        }
    }
}

fn walls_of_bracket(part: &Surface, straight: impl Fn([f64; 3]) -> [f64; 3]) -> Vec<u32> {
    on(part, |p| {
        let [x, y, _] = straight(p);
        [13.0, 37.0]
            .iter()
            .any(|h| ((x - 50.0).hypot(y - h) - 5.0).abs() < 0.02)
    })
}

fn on(part: &Surface, place: impl Fn([f64; 3]) -> bool) -> Vec<u32> {
    let all = |t: &[u32; 3]| t.iter().all(|p| place(part.points[*p as usize]));
    (0..)
        .zip(&part.triangles)
        .filter(|(_, t)| all(t))
        .map(|(i, _)| i)
        .collect()
}

/// The cells whose contacts hold after some iterations, with the direction they push in. `mirrored` along y.
fn holding(mirrored: bool) -> Vec<([usize; 3], bool)> {
    let mirror = |[x, y, z]: [f64; 3]| [x, if mirrored { 50.0 - y } else { y }, z];
    let mut part = open("bracket.stl", &fixture("geometry/bracket.stl")).unwrap().surface;
    part.points.iter_mut().for_each(|p| *p = mirror(*p));
    if mirrored {
        part.triangles.iter_mut().for_each(|t| t.swap(1, 2));
    }
    let bore = on(&part, |p| {
        p[2] > 15.0 && ((p[1] - 25.0).hypot(p[2] - 42.0) - 7.0).abs() < 0.02
    });
    let conditions = [
        bolt(&walls_of_bracket(&part, mirror), None),
        FaceCondition::Force {
            triangles: bore,
            force: [0.0, if mirrored { -60.0 } else { 60.0 }, -100.0],
            per: Per::Total,
            aim: None,
        },
    ];
    let parameters = Parameters {
        volume_fraction: 0.3,
        penalty: 3.0,
        epsilon: 1e-6,
        filter_radius: 5.0,
        move_limit: 0.02,
        beta_interval: 50,
        beta_max: 128.0,
        max_iterations: 5,
        tolerance: 1e-5,
        max_compliance: None,
        max_displacement: None,
        max_stress: None,
        least_frequency: None,
        conservatism: None,
        bending_modes: false,
        solver_tolerance: None,
    };
    with(|cx| {
        let grid = plan(&part, 2.5, &[], false, cx)?.grid;
        let Placed { inside, problem, .. } = place(&part, &grid, STEEL, &conditions, None, cx)?;
        let contacts = problem.contacts.clone();
        let mut run = Optimization::on_cut_grid(&grid, &inside, problem, parameters, None)?;
        while run.state().iterations < parameters.max_iterations {
            run.step(cx)?;
        }
        let [nx, ny, _] = grid.cells;
        let place = |c: usize| {
            let y = c / nx % ny;
            [c % nx, if mirrored { ny - 1 - y } else { y }, c / nx / ny]
        };
        let held = contacts.iter().zip(&run.state().contact).filter(|(_, holds)| **holds);
        let mut held: Vec<_> = held.map(|(c, _)| (place(c.spring.cell), c.push[2] > 0.0)).collect();
        held.sort_unstable();
        Ok::<_, JobError>(held)
    })
    .unwrap()
}

#[test]
fn a_mirrored_part_is_held_at_the_mirrored_places() {
    let held = holding(false);
    assert!(held.iter().any(|h| h.1) && held.iter().any(|h| !h.1));
    assert_eq!(held, holding(true));
}

fn pair(thick: f64) -> Surface {
    let mut all = vec![];
    for by in [-HALF, HALF] {
        all.extend(plate(|[x, y, z]| [x + by, y, z * thick / THICK], false));
    }
    all.retain(|t| !t.iter().all(|p| p[0].abs() < 1e-9));
    surface(&all)
}

/// The contacts that hold the full part are the first; the finished part is held by those of the design.
#[test]
fn a_part_on_bolts_becomes_light() {
    let part = pair(5.0);
    let force = [0.0, 0.0, -100.0];
    let light = |most| two_bolts(&part, 1.5, force, Some(most));
    let most = 0.008;
    let run = light(most).unwrap();
    let last = run.last().unwrap();
    assert!(!run.state().contact.is_empty() && last.volume < 0.9);
    assert!((0.8..1.1).contains(&(last.displacement.unwrap() / most)), "{last:?}");
    let refused = light(1e-9).err().unwrap().to_string();
    assert!(refused.contains("times as far as allowed"), "{refused}");
}

/// Two bolts, and this force on one end of the plate, for the stiffest part or one that moves at most this far. The wall of the holes and the end stay solid.
fn two_bolts(part: &Surface, cell: f64, force: [f64; 3], most: Option<f64>) -> Result<Optimization, JobError> {
    let walls = [-HALF, HALF].map(|h| wall(part, |[x, y, z]| [x - h, y, z])).concat();
    let end = on(part, |p| (p[0] - 2.0 * HALF).abs() < 1e-6);
    let zone = |triangles: &[u32]| FaceCondition::Zone {
        triangles: triangles.to_vec(),
        depth: 0.87 * cell,
        straight: false,
        zone: Zone::Solid,
    };
    let conditions = [
        zone(&walls),
        zone(&end),
        bolt(&walls, None),
        FaceCondition::Force {
            triangles: end,
            force,
            per: Per::Total,
            aim: None,
        },
    ];
    let parameters = Parameters {
        volume_fraction: if most.is_some() { 1.0 } else { 0.3 },
        penalty: 3.0,
        epsilon: 1e-6,
        filter_radius: 1.5 * cell,
        move_limit: 0.02,
        beta_interval: if most.is_some() { 8 } else { 50 },
        beta_max: 128.0,
        max_iterations: if most.is_some() { 40 } else { 3 },
        tolerance: 1e-5,
        max_compliance: None,
        max_displacement: most,
        max_stress: None,
        least_frequency: None,
        conservatism: None,
        bending_modes: false,
        solver_tolerance: None,
    };
    with(|cx| {
        let grid = plan(part, cell, &[], false, cx)?.grid;
        let Placed { inside, problem, .. } = place(part, &grid, STEEL, &conditions, None, cx)?;
        let mut run = Optimization::on_cut_grid(&grid, &inside, problem, parameters, None)?;
        while run.state().iterations < parameters.max_iterations {
            run.step(cx)?;
        }
        Ok(run)
    })
}

/// Under tension the plate gets thinner, so head and nut hold it in a few places or in none. How many depends on the
/// cells; whether it can be computed must not.
#[test]
fn a_plate_can_be_pulled_across_its_bolts() {
    for thick in [3.0, 5.0] {
        let part = pair(thick);
        for cell in [1.0, 1.5, 2.0] {
            let run = |force| two_bolts(&part, cell, force, None).unwrap().last().unwrap().compliance;
            let straight = run([100.0, 0.0, 0.0]);
            // Next to nothing of the force along the bolts changes next to nothing.
            close(run([100.0, 0.0, 0.01]), straight, 1e-3);
        }
    }
}
