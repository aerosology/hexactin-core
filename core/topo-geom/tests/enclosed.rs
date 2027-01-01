//! Zones in cones and in what a surface encloses.

mod support;

use std::f64::consts::PI;
use std::sync::Arc;
use support::*;
use topo_core::discretization::Grid;
use topo_core::job::{CancelWord, Context, JobError};
use topo_core::pool::Pool;
use topo_core::problem::{Material, Zone};
use topo_geom::place::{Body, FaceCondition, place, place_on_mesh, plan};
use topo_geom::{Part, Surface};

type Vec3 = [f64; 3];

const STEEL: Material = Material {
    young: 210_000.0,
    poisson: 0.3,
};

fn with<T>(run: impl FnOnce(&Context<'_>) -> T) -> T {
    let (pool, cancel) = (Pool::new(), CancelWord::new());
    run(&Context {
        pool: &pool,
        cancel: &cancel,
        id: 1,
    })
}

fn surface(triangles: &[Triangle]) -> Surface {
    open("", &text(triangles)).unwrap().surface
}

fn inside(triangles: &[Triangle]) -> FaceCondition {
    FaceCondition::ZoneInside {
        surface: Arc::new(surface(triangles)),
        zone: Zone::Void,
    }
}

fn within(body: Body) -> FaceCondition {
    FaceCondition::ZoneIn { body, zone: Zone::Void }
}

fn zones_on(part: &Surface, grid: &Grid, condition: FaceCondition) -> Result<Vec<Zone>, JobError> {
    with(|cx| place(part, grid, STEEL, &[condition], None, cx)).map(|placed| placed.problem.zones)
}

/// Of a block with cells of this edge, which are void
fn emptied(block: &Surface, cell: f64, condition: FaceCondition) -> (Grid, Vec<bool>) {
    let grid = with(|cx| plan(block, cell, &[], false, cx)).unwrap().grid;
    let zones = zones_on(block, &grid, condition).unwrap();
    (grid, zones.iter().map(|zone| *zone == Zone::Void).collect())
}

fn volume(block: &Surface, cell: f64, condition: FaceCondition) -> f64 {
    let (_, empty) = emptied(block, cell, condition);
    empty.iter().filter(|e| **e).count() as f64 * cell.powi(3)
}

#[test]
fn bodies_empty_their_own_volume() {
    // The same in millimeters, meters and inches, and closer to the volume of the body on finer cells.
    for length in [1.0, 1e-3, 1.0 / 25.4] {
        let at = |p: Vec3| p.map(|x| x * length);
        let scaled = |all: Vec<Triangle>| all.into_iter().map(|t| t.map(at)).collect::<Vec<_>>();
        let block = surface(&cuboid([0.0; 3], at([12.0, 8.0, 6.0]), 1));
        let cone = |from: Vec3, to: Vec3, radii: [f64; 2]| {
            within(Body::Cone {
                from: at(from),
                to: at(to),
                radii: radii.map(|r| r * length),
            })
        };
        // A ball with a hollow in it, and two boxes that overlap in one file
        let hollow = [
            sphere([6.0, 4.0, 3.0], 2.5, 48),
            turned(&sphere([6.0, 4.0, 3.0], 1.5, 48)),
        ]
        .concat();
        let two = [
            cuboid([1.13, 1.0, 1.0], [4.0, 2.0, 2.0], 3),
            cuboid([3.13, 1.0, 1.0], [4.0, 2.0, 9.0], 3),
        ]
        .concat();
        let ball = |r: f64| 4.0 / 3.0 * PI * r.powi(3);
        let cases = [
            (
                cone([6.0, 4.0, 1.0], [6.0, 4.0, 5.0], [3.0, 1.0]),
                PI * 4.0 / 3.0 * (9.0 + 3.0 + 1.0),
            ),
            (
                cone([2.0, 2.0, 3.0], [10.0, 5.0, 3.0], [0.0, 2.0]),
                PI * 73f64.sqrt() / 3.0 * 4.0,
            ),
            (inside(&scaled(hollow)), ball(2.5) - ball(1.5)),
            (inside(&scaled(two)), 2.0 * 2.0 * 2.0 + 4.0 * 2.0 * 5.0),
        ];
        for (condition, exact) in cases {
            for (cell, precision) in [(0.5, 0.08), (0.125, 0.012)] {
                close(
                    volume(&block, cell * length, condition.clone()) / length.powi(3),
                    exact,
                    precision,
                );
            }
        }
    }
}

#[test]
fn a_surface_through_the_centers_of_cells_takes_them_on_every_side() {
    // As a box does, also with the rounding of a file in single precision
    let block = surface(&cuboid([0.0; 3], [12.0, 8.0, 6.0], 1));
    for (from, size) in [([2.5, 1.5, 0.5], [4.0, 3.0, 5.0]), ([2.1, 1.3, 1.1], [4.0, 3.2, 2.2])] {
        for (cell, n) in [(1.0, 1), (1.0, 4), (0.2, 1), (0.2, 3)] {
            let max = [0, 1, 2].map(|d| from[d] + size[d]);
            let (_, as_box) = emptied(&block, cell, within(Body::Box { min: from, max }));
            let triangles = cuboid(from, size, n);
            let file = open("", &binary(&triangles)).unwrap().surface;
            assert!(file.points != surface(&triangles).points || from[0] == 2.5);
            for surface in [surface(&triangles), file] {
                let condition = FaceCondition::ZoneInside {
                    surface: Arc::new(surface),
                    zone: Zone::Void,
                };
                assert_eq!(emptied(&block, cell, condition).1, as_box, "{from:?} {cell} {n}");
            }
        }
    }
}

#[test]
fn a_mesh_empties_the_cells_with_their_center_inside() {
    let size = [12.0, 8.0, 6.0];
    let Part {
        surface: part, volume, ..
    } = open(
        "",
        &bricks([12, 8, 6], Cut::Hexahedra, false, |p| [0, 1, 2].map(|d| p[d] * size[d])),
    )
    .unwrap();
    let volume = volume.unwrap();
    let count = |condition: FaceCondition| {
        let (problem, _) = with(|cx| place_on_mesh(&part, &volume, STEEL, &[condition], None, false, cx)).unwrap();
        problem.zones.iter().filter(|zone| **zone == Zone::Void).count()
    };
    // Its sides run through centers.
    assert_eq!(count(inside(&cuboid([2.5, 1.5, -3.0], [4.0, 3.0, 5.0], 2))), 5 * 4 * 2);
    let cone = Body::Cone {
        from: [6.0, 4.0, 0.0],
        to: [6.0, 4.0, 6.0],
        radii: [3.0, 0.0],
    };
    let block = surface(&cuboid([0.0; 3], size, 1));
    let in_cubes = emptied(&block, 1.0, within(cone)).1.iter().filter(|e| **e).count();
    assert_eq!(count(within(cone)), in_cubes);
}

#[test]
fn what_cannot_be_meant_is_named() {
    let block = surface(&cuboid([0.0; 3], [4.0; 3], 1));
    let refusal = |condition: FaceCondition| {
        let grid = with(|cx| plan(&block, 1.0, &[], false, cx)).unwrap().grid;
        match zones_on(&block, &grid, condition) {
            Err(JobError::BadInput(what)) => what,
            other => panic!("{other:?}"),
        }
    };
    let mut open_one = surface(&cuboid([0.0; 3], [2.0; 3], 1));
    open_one.triangles.pop();
    let of = |surface: Surface| FaceCondition::ZoneInside {
        surface: Arc::new(surface),
        zone: Zone::Void,
    };
    assert!(refusal(of(open_one)).contains("the surface of condition 1 (zone) is not closed"));
    assert!(refusal(of(Surface::default())).contains("condition 1 (zone) has no triangles"));
    assert!(refusal(inside(&cuboid([9.0; 3], [2.0; 3], 1))).contains("reaches nothing"));
    for radii in [[0.0, 0.0], [-1.0, 2.0], [1.0, f64::NAN]] {
        let (from, to) = ([0.0; 3], [0.0, 0.0, 4.0]);
        assert!(refusal(within(Body::Cone { from, to, radii })).contains("needs a place and a size"));
    }
}

/// Lines along z through the centers run along the edges between the triangles of the plates, which are not the same ones above and below.
#[test]
fn a_gap_between_plates_stays_whatever_way_their_edges_run() {
    let plate = |low: f64, [long, wide]: [f64; 2]| {
        let corner = |x: f64, y: f64, z: f64| [0.5 + x * long, 0.5 + y * wide, z];
        let mut all = cuboid([0.5, 0.5, low], [long, wide, 5.0], 1);
        all.retain(|t| t.iter().any(|p| p[2] != t[0][2]));
        let [a, b, c, d] = [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]];
        let level = |z: f64, corners: [[f64; 2]; 3]| corners.map(|[x, y]| corner(x, y, z));
        all.extend([level(low + 5.0, [a, b, c]), level(low + 5.0, [a, c, d])]);
        all.extend([level(low, [b, a, d]), level(low, [b, d, c])]);
        all
    };
    for (sides, cell) in [
        ([100.0, 35.0], 1.0),
        ([60.0, 21.0], 1.0),
        ([35.0, 100.0], 1.0),
        ([40.0, 40.0], 1.0),
        ([100.0, 35.0], 0.5),
    ] {
        let block = surface(&cuboid([0.0; 3], [sides[0] + 1.0, sides[1] + 1.0, 20.0], 1));
        let both = [plate(0.0, sides), plate(15.0, sides)].concat();
        let (grid, empty) = emptied(&block, cell, inside(&both));
        let [nx, ny, nz] = grid.cells;
        for (n, is_empty) in empty.iter().enumerate() {
            let center = [n % nx, n / nx % ny, n / nx / ny].map(|i| (i as f64 + 0.5) * cell);
            let is_level = center[2] < 5.0 || center[2] > 15.0;
            let is_within = (0..2).all(|d| center[d] > 0.5 - 1e-9 && center[d] < 0.5 + sides[d] + 1e-9);
            assert_eq!(*is_empty, is_level && is_within, "{sides:?}, {cell}: {center:?}");
        }
        assert_eq!(empty.len(), nx * ny * nz);
    }
}
