//! Conditions on a round spot of a face: exact sums whatever triangles and cells, on a grid and on an own mesh.

mod support;

use std::f64::consts::PI;
use support::*;
use topo_core::discretization::Grid;
use topo_core::job::{CancelWord, Context, Job, JobError};
use topo_core::opt::Optimization;
use topo_core::pool::NativePool;
use topo_core::problem::{Aim, FaceSpring, Material, Parameters, Problem, Zone};
use topo_core::symmetry::{Symmetry, Turn};
use topo_geom::place::{Allowed, FaceCondition, Per, Placed, Spot, place, place_on_mesh, plan, symmetries, symmetry};
use topo_geom::{Part, Surface};

const STEEL: Material = Material {
    young: 210_000.0,
    poisson: 0.3,
};

const SIZE: [f64; 3] = [20.0, 12.0, 4.0];

fn with<T>(run: impl FnOnce(&Context<'_>) -> T) -> T {
    let (pool, cancel) = (NativePool::new(2).unwrap(), CancelWord::new());
    run(&Context {
        pool: &pool,
        cancel: &cancel,
        id: 1,
    })
}

/// A plate whose sides have 2 n² triangles each.
fn plate(n: usize, unit: f64) -> Surface {
    let triangles = cuboid([0.0; 3], SIZE.map(|x| x * unit), n);
    open("", &text(&triangles)).unwrap().surface
}

fn own_mesh(cut: Cut, cells: [usize; 3]) -> Part {
    let file = bricks(cells, cut, false, |p| [0, 1, 2].map(|d| SIZE[d] * p[d]));
    open("a.vtk", &file).unwrap()
}

fn top(surface: &Surface) -> Vec<u32> {
    let height = surface.points.iter().map(|p| p[2]).fold(0.0, f64::max);
    where_all(surface, |p| p[2] > height * (1.0 - 1e-9))
}

fn bottom(surface: &Surface) -> Vec<u32> {
    where_all(surface, |p| p[2] == 0.0)
}

fn within(center: [f64; 3], radius: f64, condition: FaceCondition) -> FaceCondition {
    FaceCondition::Within {
        spot: Spot::Ball { center, radius },
        condition: Box::new(condition),
    }
}

fn force(triangles: Vec<u32>, force: [f64; 3], per: Per) -> FaceCondition {
    FaceCondition::Force {
        triangles,
        force,
        per,
        aim: None,
    }
}

fn fixed(triangles: Vec<u32>) -> FaceCondition {
    FaceCondition::Fixed {
        triangles,
        components: [true; 3],
    }
}

fn spring(triangles: Vec<u32>, per: Per) -> FaceCondition {
    FaceCondition::Spring {
        triangles,
        stiffness: [2.0, 0.0, 9.0],
        per,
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

fn nodes(grid: &Grid) -> Vec<[f64; 3]> {
    let count = grid.cells.map(|c| c + 1);
    let at = |n: usize| [n % count[0], n / count[0] % count[1], n / count[0] / count[1]];
    let place = |i: [usize; 3]| [0, 1, 2].map(|d| grid.origin[d] + i[d] as f64 * grid.size[d]);
    (0..grid.node_count()).map(|n| place(at(n))).collect()
}

/// Sum of the loads and the point they act at.
fn resultant(points: &[[f64; 3]], load: &[f64], c: usize) -> (f64, [f64; 3]) {
    let loads = || points.iter().zip(load.as_chunks::<3>().0.iter().map(|f| f[c]));
    let sum: f64 = loads().map(|(_, f)| f).sum();
    let at = |d: usize| loads().map(|(p, f)| p[d] * f).sum::<f64>() / sum;
    (sum, [at(0), at(1), at(2)])
}

fn stiffness(springs: &[FaceSpring], c: usize) -> f64 {
    let of = |s: &FaceSpring| s.stiffness[c] * s.matrix().as_flattened().iter().sum::<f64>();
    springs.iter().map(of).sum()
}

const FORCE: [f64; 3] = [3.0, -5.0, 7.0];

/// Loads and springs in the whole circle, checked against its area and center.
fn check(
    center: [f64; 3],
    radius: f64,
    points: &[[f64; 3]],
    placed: impl Fn(&[FaceCondition]) -> Problem,
    face: &[u32],
) {
    let area = PI * radius * radius;
    for (per, total) in [(Per::Total, 1.0), (Per::Area, area)] {
        let on = |condition| within(center, radius, condition);
        let mut turning = force(face.to_vec(), FORCE, per);
        if let FaceCondition::Force { aim, .. } = &mut turning {
            *aim = Some(Aim::Any);
        }
        let output = FaceCondition::Output {
            triangles: face.to_vec(),
            direction: FORCE,
        };
        let problem = placed(&[on(force(face.to_vec(), FORCE, per)), on(turning), on(output)]);
        for (c, force) in FORCE.into_iter().enumerate() {
            let (sum, at) = resultant(points, &problem.load, c);
            close(sum, force * total, 1e-9);
            (0..3).for_each(|d| assert!((at[d] - center[d]).abs() < 1e-9, "{at:?} {center:?}"));
        }
        for (spread, load) in problem.turning[0].spread.iter().zip(problem.load.as_chunks::<3>().0) {
            (0..3).for_each(|c| assert!((spread * FORCE[c] - load[c]).abs() < 1e-12 * total));
        }
        if per == Per::Total {
            assert!(problem.output == problem.load);
        }
        let problem = placed(&[on(spring(face.to_vec(), per))]);
        assert!(problem.springs.is_empty());
        for (c, k) in [2.0, 0.0, 9.0].into_iter().enumerate() {
            let found = stiffness(&problem.face_springs, c);
            assert!((found - k * total).abs() <= 1e-9 * k * total, "{found}");
        }
    }
}

/// With the base held, so that the forces have something to rest on
fn held(surface: &Surface, conditions: &[FaceCondition]) -> Vec<FaceCondition> {
    [conditions, &[fixed(bottom(surface))]].concat()
}

#[test]
fn a_circle_has_its_sum_and_center_whatever_triangles_and_cells() {
    // Smaller than a cell, across many, and with its middle in a corner of triangles
    for (center, radius) in [([6.3, 5.1, 4.0], 0.2), ([6.3, 5.1, 4.0], 3.7), ([10.0, 6.0, 4.0], 2.0)] {
        for n in [1, 2, 7] {
            let surface = plate(n, 1.0);
            for cell in [2.0, 0.9] {
                let (grid, _) = on_grid(&surface, cell, &[]).unwrap();
                let placed = |conditions: &[FaceCondition]| {
                    let mut problem = on_grid(&surface, cell, &held(&surface, conditions)).unwrap().1.problem;
                    problem.face_springs.retain(|s| s.stiffness[0].is_finite());
                    problem
                };
                check(center, radius, &nodes(&grid), placed, &top(&surface));
            }
        }
        for cut in CUTS {
            let part = own_mesh(cut, [7, 4, 2]);
            let points = &part.volume.as_ref().unwrap().mesh.points;
            let placed = |conditions: &[FaceCondition]| {
                let mut problem = on_mesh(&part, &held(&part.surface, conditions)).unwrap();
                if problem.springs.iter().all(|k| *k == 0.0) {
                    problem.springs = vec![];
                }
                problem
            };
            check(center, radius, points, placed, &top(&part.surface));
        }
    }
}

#[test]
fn a_circle_over_the_border_has_what_lies_on_the_face() {
    let surface = plate(3, 1.0);
    let cases = [([0.0, 0.0, 4.0], 0.25), ([20.0, 6.0, 4.0], 0.5)];
    for (center, share) in cases {
        let load = within(center, 3.0, force(top(&surface), [0.0, 0.0, 1.0], Per::Area));
        let (grid, placed) = on_grid(&surface, 1.0, &held(&surface, &[load])).unwrap();
        close(
            resultant(&nodes(&grid), &placed.problem.load, 2).0,
            share * PI * 9.0,
            1e-9,
        );
    }
}

#[test]
fn a_held_circle_holds_only_itself() {
    let center = [5.0, 6.0, 0.0];
    let hold = |surface: &Surface| within(center, 2.0, fixed(bottom(surface)));
    let check = |problem: &Problem, reaches: &dyn Fn(usize) -> bool| {
        assert!(!problem.fixed.contains(&true));
        let area: f64 = problem
            .face_springs
            .iter()
            .map(|s| s.matrix().as_flattened().iter().sum::<f64>())
            .sum();
        close(area, 4.0 * PI, 1e-9);
        for spring in &problem.face_springs {
            assert!(spring.stiffness == [f64::INFINITY; 3] && reaches(spring.cell));
        }
    };
    let surface = plate(2, 1.0);
    let (grid, placed) = on_grid(&surface, 1.0, &[hold(&surface)]).unwrap();
    check(&placed.problem, &|cell| {
        let [i, j] = [cell % grid.cells[0], cell / grid.cells[0] % grid.cells[1]];
        cell < grid.cells[0] * grid.cells[1] && (3..7).contains(&i) && (4..8).contains(&j)
    });
    let part = own_mesh(CUTS[0], [20, 12, 4]);
    check(&on_mesh(&part, &[hold(&part.surface)]).unwrap(), &|_| true);
}

#[test]
fn a_zone_lies_around_the_circle_only() {
    let (center, radius, depth) = ([8.0, 5.0, 4.0], 2.0, 1.3);
    // The distance of a point below the face from the disk
    let far = |p: [f64; 3]| {
        let beside = ((p[0] - center[0]).hypot(p[1] - center[1]) - radius).max(0.0);
        beside.hypot(center[2] - p[2])
    };
    let zone = |surface: &Surface| {
        let triangles = top(surface);
        within(
            center,
            radius,
            FaceCondition::Zone {
                triangles,
                depth,
                straight: false,
                zone: Zone::Solid,
            },
        )
    };
    let surface = plate(2, 1.0);
    let (grid, placed) = on_grid(&surface, 0.5, &[zone(&surface)]).unwrap();
    let mut solid = 0;
    for (cell, found) in placed.problem.zones.iter().enumerate() {
        let at = [
            cell % grid.cells[0],
            cell / grid.cells[0] % grid.cells[1],
            cell / grid.cells[0] / grid.cells[1],
        ];
        let far = far([0, 1, 2].map(|d| grid.origin[d] + (at[d] as f64 + 0.5) * grid.size[d]));
        // The disk is a polygon, so close to its edge either is right.
        if (far - depth).abs() > 0.01 {
            assert_eq!(*found == Zone::Solid, far < depth, "{at:?}");
        }
        solid += usize::from(*found == Zone::Solid);
    }
    assert!(solid > 100);

    let part = own_mesh(CUTS[0], [20, 12, 4]);
    let zones = on_mesh(&part, &[zone(&part.surface)]).unwrap().zones;
    let solid = zones.iter().filter(|z| **z == Zone::Solid).count();
    // Two layers at most below a disk with an area of 12.6 and its surroundings
    assert!((12..=60).contains(&solid), "{solid}");
}

#[test]
fn units_change_nothing_but_the_unit() {
    let conditions = |surface: &Surface, unit: f64| {
        let at = |x: f64, y: f64, z: f64| [x, y, z].map(|x| x * unit);
        [
            within(at(3.0, 6.0, 0.0), 2.0 * unit, fixed(bottom(surface))),
            within(at(15.0, 4.0, 4.0), 1.5 * unit, force(top(surface), FORCE, Per::Total)),
            within(at(15.0, 9.0, 4.0), 1.5 * unit, spring(top(surface), Per::Total)),
        ]
    };
    let of = |unit: f64| {
        let surface = plate(3, unit);
        on_grid(&surface, 0.9 * unit, &conditions(&surface, unit))
            .unwrap()
            .1
            .problem
    };
    let one = of(1.0);
    for unit in [1e-3, 25.4] {
        let there = of(unit);
        for (a, b) in one.load.iter().zip(&there.load) {
            assert!((a - b).abs() < 1e-9, "{a} {b}");
        }
        assert_eq!(one.face_springs.len(), there.face_springs.len());
        for (a, b) in one.face_springs.iter().zip(&there.face_springs) {
            assert_eq!(a.cell, b.cell);
            for (a, b) in a.shape.iter().zip(b.shape) {
                assert!((a - b / unit / unit).abs() < 1e-9);
            }
        }
    }
}

const PARAMETERS: Parameters = Parameters {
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

/// Held and pushed at one circle each
fn bending(surface: &Surface) -> [FaceCondition; 2] {
    [
        within([4.0, 6.0, 0.0], 2.5, fixed(bottom(surface))),
        within(
            [16.0, 6.0, 4.0],
            2.5,
            force(top(surface), [0.0, 0.0, -100.0], Per::Total),
        ),
    ]
}

/// The compliance of the solid plate, of which the `chosen` turns halve what is computed.
fn on_cubes(cell: f64, chosen: &[Turn]) -> f64 {
    let surface = plate(1, 1.0);
    with(|cx| {
        let grid = plan(&surface, cell, &[Turn::mirror(1)], false, cx).unwrap().grid;
        let Placed { inside, problem, .. } = place(&surface, &grid, STEEL, &bending(&surface), None, cx).unwrap();
        let of = if chosen.is_empty() {
            Symmetry::new(&[], [false; 3])
        } else {
            symmetry(&surface, &bending(&surface), &[], chosen, false, cx).unwrap()
        };
        let mut run = Optimization::on_symmetric_grid(&grid, Some(inside), problem, &of, PARAMETERS, None).unwrap();
        run.step(cx).unwrap();
        run.last().unwrap().compliance
    })
}

#[test]
fn the_compliance_settles_as_the_cells_get_finer() {
    let [coarse, middle, fine] = [1.0, 0.5, 0.25].map(|cell| on_cubes(cell, &[]));
    close(middle, fine, 0.03);
    assert!((middle - fine).abs() < 0.6 * (coarse - middle).abs());
    // An own mesh of the same cubes
    let part = own_mesh(CUTS[0], [40, 24, 8]);
    let problem = on_mesh(&part, &bending(&part.surface)).unwrap();
    let mesh = &part.volume.as_ref().unwrap().mesh;
    let found = with(|cx| {
        let mut run = Optimization::on_mesh(mesh, problem, PARAMETERS, None).unwrap();
        run.step(cx).unwrap();
        run.last().unwrap().compliance
    });
    close(found, middle, 0.01);
}

#[test]
fn spots_have_to_be_images_of_each_other_for_a_symmetry() {
    let surface = plate(1, 1.0);
    let shared = |conditions: &[FaceCondition]| {
        let found = with(|cx| symmetries(&surface, conditions, &[], cx)).unwrap();
        [0, 1].map(|n| found[n] == Allowed::ByAll)
    };
    let push =
        |x: f64, y: f64, radius: f64| within([x, y, 4.0], radius, force(top(&surface), [0.0, 0.0, -1.0], Per::Total));
    let whole = fixed(bottom(&surface));
    assert_eq!(shared(&[push(10.0, 6.0, 2.0)]), [true, true]);
    assert_eq!(shared(&[push(5.0, 6.0, 2.0)]), [false, true]);
    assert_eq!(
        shared(&[push(5.0, 6.0, 2.0), push(15.0, 6.0, 2.0), whole.clone()]),
        [true, true]
    );
    assert_eq!(shared(&[push(5.0, 6.0, 2.0), push(15.0, 6.0, 2.1)]), [false, true]);
    assert_eq!(shared(&[push(5.0, 6.0, 2.0), push(15.0, 6.02, 2.0)]), [false, false]);
    let unspotted = force(top(&surface), [0.0, 0.0, -1.0], Per::Total);
    assert_eq!(shared(&[push(5.0, 6.0, 2.0), unspotted]), [false, true]);
    close(on_cubes(0.5, &[Turn::mirror(1)]), on_cubes(0.5, &[]), 1e-6);
}

#[test]
fn what_makes_no_sense_is_refused() {
    let surface = plate(2, 1.0);
    let refused = |conditions: &[FaceCondition]| match on_grid(&surface, 1.0, conditions) {
        Err(JobError::BadInput(what)) => what,
        Err(other) => panic!("{other}"),
        Ok(_) => panic!("should be refused"),
    };
    let push = || force(top(&surface), [0.0, 0.0, -1.0], Per::Total);
    let at = [6.0, 6.0, 4.0];
    assert!(refused(&[within([6.0, 6.0, 9.0], 2.0, push())]).contains("does not reach its faces"));
    for (center, radius) in [(at, 0.0), (at, -1.0), (at, f64::NAN), ([f64::NAN, 0.0, 0.0], 1.0)] {
        assert!(refused(&[within(center, radius, push())]).contains("a positive radius"));
    }
    assert!(refused(&[within(at, 1.0, within(at, 1.0, push()))]).contains("a spot in a spot"));
    let bolt = FaceCondition::Bolt {
        triangles: top(&surface),
        head: None,
        ends: [true; 2],
    };
    assert!(refused(&[within(at, 1.0, bolt)]).contains("the wall of its hole all around"));
    let hold = |center, radius| within(center, radius, fixed(top(&surface)));
    assert!(refused(&[hold(at, 2.0), within(at, 1.0, push())]).contains("where they do nothing"));
    assert!(refused(&[fixed(top(&surface)), within(at, 1.0, push())]).contains("where they do nothing"));
    // Beside or partly beyond the held circle a force does something.
    for (center, radius) in [([14.0, 6.0, 4.0], 1.0), (at, 3.0)] {
        assert!(on_grid(&surface, 1.0, &[hold(at, 2.0), within(center, radius, push())]).is_ok());
    }
}
