//! Zones that reach only what lies straight behind their faces.

mod support;

use std::f64::consts::PI;
use support::*;
use topo_core::discretization::{CellKind, Grid};
use topo_core::job::{CancelWord, Context};
use topo_core::pool::NativePool;
use topo_core::problem::{Material, Zone};
use topo_geom::Surface;
use topo_geom::place::{FaceCondition, Spot, place, place_on_mesh, plan};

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

fn zone(triangles: Vec<u32>, depth: f64, spot: Option<Spot>, straight: bool) -> FaceCondition {
    let condition = FaceCondition::Zone {
        triangles,
        depth,
        straight,
        zone: Zone::Solid,
    };
    match spot {
        Some(spot) => FaceCondition::Within {
            spot,
            condition: Box::new(condition),
        },
        None => condition,
    }
}

/// The centers of the solid cells, and the grid.
fn solid(surface: &Surface, cell: f64, condition: FaceCondition) -> (Vec<[f64; 3]>, Grid) {
    with(|cx| {
        let grid = plan(surface, cell, &[], false, cx).unwrap().grid;
        let zones = place(surface, &grid, STEEL, &[condition], None, cx)
            .unwrap()
            .problem
            .zones;
        let center = |n: usize| {
            let [x, y, _] = grid.cells;
            let at = [n % x, n / x % y, n / x / y];
            [0, 1, 2].map(|d| grid.origin[d] + (at[d] as f64 + 0.5) * grid.size[d])
        };
        let all = zones.iter().enumerate().filter(|(_, zone)| **zone == Zone::Solid);
        (all.map(|(n, _)| center(n)).collect(), grid)
    })
}

const INNER: f64 = 3.0;
const OUTER: f64 = 12.0;
const HEIGHT: f64 = 16.0;

/// A round block with a hole of radius 3 along z.
fn block(unit: f64, sides: usize) -> Surface {
    let path = [
        [OUTER, 0.0],
        [INNER, 0.0],
        [INNER, HEIGHT],
        [OUTER, HEIGHT],
        [OUTER, 0.0],
    ];
    let all = path.windows(2).map(|p| {
        patch(sides, 2, |u, v| {
            let [r, z] = [0, 1].map(|d| {
                if v == 1.0 {
                    p[1][d]
                } else {
                    p[0][d] + v * (p[1][d] - p[0][d])
                }
            });
            let angle = 2.0 * PI * (1.0 - u).fract();
            [unit * r * angle.cos(), unit * r * angle.sin(), unit * z]
        })
    });
    open("a.stl", &binary(&all.flatten().collect::<Vec<_>>()))
        .unwrap()
        .surface
}

fn wall(surface: &Surface, unit: f64) -> Vec<u32> {
    where_all(surface, |[x, y, _]| x.hypot(y) < (INNER + 1.0) * unit)
}

fn stretch(from: f64, to: f64) -> Option<Spot> {
    Some(Spot::Stretch {
        from: [0.0, 0.0, from],
        to: [0.0, 0.0, to],
    })
}

/// The stretch ends inside of cells. Few flats stand for the hole of a coarse file.
#[test]
fn around_some_depth_of_a_hole_a_zone_reaches_along_the_radius_only() {
    for (unit, sides) in [(1.0, 96), (1e-3, 96), (25.4, 96), (1.0, 12)] {
        let surface = block(unit, sides);
        for cell in [1.0, 0.5] {
            let condition = |straight| {
                let spot = stretch(4.2 * unit, 10.2 * unit);
                zone(wall(&surface, unit), 3.0 * unit, spot, straight)
            };
            let (centers, grid) = solid(&surface, cell * unit, condition(true));
            let half = 0.5 * grid.size[2] / unit;
            for [x, y, z] in &centers {
                let (r, z) = (x.hypot(*y) / unit, z / unit);
                // A cell that the end of the held wall passes counts as well.
                let at_wall = r < INNER + 2.0 * half;
                let slack = if at_wall { half } else { 1e-3 * 3.0 };
                assert!(
                    r <= 6.0 + 1e-3 && z > 4.2 - slack && z < 10.2 + slack,
                    "{unit} {sides} {cell}: {r} {z}"
                );
            }
            let volume = centers.len() as f64 * grid.size.iter().product::<f64>() / unit.powi(3);
            let exact = PI * (6.0f64.powi(2) - INNER.powi(2)) * 6.0;
            assert!(
                (volume / exact - 1.0).abs() < 0.2 * cell,
                "{unit} {sides} {cell}: {volume} {exact}"
            );
            // Without it the zone goes around both ends.
            let (round, _) = solid(&surface, cell * unit, condition(false));
            assert!(round.len() as f64 > 1.4 * centers.len() as f64);
            assert!(centers.iter().all(|p| round.contains(p)));
        }
    }
}

/// Between the flats as well, even those of a square hole.
#[test]
fn a_whole_wall_has_the_same_cells_either_way() {
    for sides in [96, 4] {
        let surface = block(1.0, sides);
        let wall = where_all(&surface, |[x, y, _]| x.hypot(y) < INNER + 0.01);
        let of = |straight| solid(&surface, 0.5, zone(wall.clone(), 2.0, None, straight)).0;
        assert_eq!(of(true), of(false), "{sides}");
    }
}

/// Between the triangles around a corner as well.
#[test]
fn around_a_round_hollow_nothing_is_missing() {
    let hollow = (0..=6)
        .map(|i| (PI / 12.0 * i as f64).sin_cos())
        .map(|(s, c)| [6.0 * c, 12.0 - 6.0 * s]);
    let outline: Vec<_> = [[0.0, 0.0], [14.0, 0.0], [14.0, 12.0]]
        .into_iter()
        .chain(hollow)
        .collect();
    let surface = turned(13, &outline);
    let wall = where_all(&surface, |[x, y, z]| z > 5.9 && x.hypot(y) < 6.01);
    let of = |straight| solid(&surface, 0.25, zone(wall.clone(), 4.0, None, straight)).0;
    let [straight, round] = [of(true), of(false)];
    // The last ring of flats is not quite upright, so beside the rim there is a little that lies behind none.
    let missing: Vec<_> = round.iter().filter(|p| !straight.contains(p) && p[2] < 11.4).collect();
    assert!(missing.is_empty() && straight.len() < round.len(), "{missing:?}");
}

#[test]
fn under_a_circle_on_a_flat_face_a_zone_is_a_cylinder() {
    for cell in [1.0, 0.5] {
        let surface = open("a.stl", &binary(&cuboid([0.0; 3], [20.0, 20.0, 10.0], 5)))
            .unwrap()
            .surface;
        let top = where_all(&surface, |p| p[2] == 10.0);
        let spot = Spot::Ball {
            center: [10.0, 10.0, 10.0],
            radius: 5.0,
        };
        let (centers, grid) = solid(&surface, cell, zone(top, 4.0, Some(spot), true));
        let volume = centers.len() as f64 * grid.size.iter().product::<f64>();
        assert!(
            (volume / (PI * 25.0 * 4.0) - 1.0).abs() < 0.12 * cell,
            "{cell}: {volume}"
        );
        for [x, y, z] in centers {
            let r = (x - 10.0).hypot(y - 10.0);
            let is_at_face = z > 10.0 - cell;
            assert!(
                z > 6.0 && r < if is_at_face { 5.0 + cell } else { 5.0 + 1e-3 * 4.0 },
                "{cell}: {r} {z}"
            );
        }
    }
}

/// Faces often lie on borders of cells, and a small circle may hold no center below it.
#[test]
fn every_cell_that_a_face_passes_counts() {
    for unit in [1.0, 25.4] {
        let size = [20.0, 20.0, 10.0].map(|x| x * unit);
        let surface = open("a.stl", &binary(&cuboid([0.0; 3], size, 1))).unwrap().surface;
        let top = where_all(&surface, |p| p[2] > 9.99 * unit);
        for (x, radius, count) in [(10.0, 0.6, 4), (10.5, 0.2, 1), (10.0, 0.05, 4), (10.5, 0.6, 5)] {
            let spot = Spot::Ball {
                center: [x * unit, x * unit, 10.0 * unit],
                radius: radius * unit,
            };
            let (centers, _) = solid(&surface, unit, zone(top.clone(), 0.87 * unit, Some(spot), true));
            assert_eq!(centers.len(), count, "{unit} {x} {radius}");
        }
    }
}

/// The surface of a round part, from its outline as places of radius and z, seen with z up and the inside to the left.
fn turned(sides: usize, outline: &[[f64; 2]]) -> Surface {
    let mut path = outline.to_vec();
    path.push(outline[0]);
    let all = path.windows(2).map(|p| {
        patch(sides, 1, |u, v| {
            let [r, z] = if v == 1.0 { p[1] } else { p[0] };
            let angle = 2.0 * PI * u.fract();
            [r * angle.cos(), r * angle.sin(), z]
        })
    });
    open("a.stl", &binary(&all.flatten().collect::<Vec<_>>()))
        .unwrap()
        .surface
}

/// What lies behind each of two faces also lies behind both, however close the rim of the other is.
#[test]
fn faces_at_different_depths_do_not_take_from_each_other() {
    // A hole of radius 4 up to z = 10, and then of radius 6.
    let bore = [
        [4.0, 0.0],
        [16.0, 0.0],
        [16.0, 20.0],
        [6.0, 20.0],
        [6.0, 10.0],
        [4.0, 10.0],
    ];
    let surface = turned(96, &bore);
    let on = |r: f64| where_all(&surface, move |[x, y, _]| (x.hypot(y) - r).abs() < 0.05);
    let (inner, outer) = (on(4.0), on(6.0));
    assert!(!inner.is_empty() && !outer.is_empty());
    for depth in [2.0, 5.0] {
        let of = |triangles: &[u32]| solid(&surface, 0.5, zone(triangles.to_vec(), depth, None, true)).0;
        let (a, b, both) = (of(&inner), of(&outer), of(&[inner.clone(), outer.clone()].concat()));
        assert!(a.iter().chain(&b).all(|p| both.contains(p)), "{depth}");
        assert!(both.iter().all(|p| a.contains(p) || b.contains(p)), "{depth}");
        // The wall of the narrow hole reaches below the seat only.
        assert!(a.iter().all(|p| p[2] < 10.0));
    }
}

/// The edge between two faces, sharp or not, neither takes anything away nor adds to it.
#[test]
fn a_face_loses_nothing_to_the_face_beside_it() {
    let quarter = |r: f64, z: f64| {
        (0..=8)
            .map(move |i| (0.0625 * PI * i as f64).sin_cos())
            .map(move |(s, c)| [r + c, z + s])
    };
    let ends = [[0.0, 0.0], [20.0, 0.0]];
    let step = [&ends[..], &[[20.0, 7.0], [10.0, 7.0], [10.0, 10.0], [0.0, 10.0]]].concat();
    let chamfer = [&ends[..], &[[20.0, 9.0], [19.0, 10.0], [0.0, 10.0]]].concat();
    let round = [&ends[..], &quarter(19.0, 9.0).collect::<Vec<_>>(), &[[0.0, 10.0]]].concat();
    // A hole with a chamfered mouth.
    let mouth = vec![[3.0, 0.0], [20.0, 0.0], [20.0, 10.0], [4.0, 10.0], [3.0, 9.0]];
    // A seat and the wall above it, with a hollow edge between them.
    let seat = vec![
        [4.0, 0.0],
        [20.0, 0.0],
        [20.0, 18.0],
        [8.0, 18.0],
        [8.0, 10.0],
        [4.0, 10.0],
    ];
    let on_axis = |p: [f64; 2]| p[1] == 10.0 && p[0] < 19.5;
    for (outline, first) in [
        (step, &on_axis as &dyn Fn([f64; 2]) -> bool),
        (chamfer, &on_axis),
        (round, &on_axis),
        (mouth, &|p| p[0] < 3.01),
        (seat.clone(), &on_axis),
    ] {
        let surface = turned(96, &outline);
        let all = where_all(&surface, |_| true);
        let of = |triangles: &[u32]| solid(&surface, 0.5, zone(triangles.to_vec(), 5.0, None, true)).0;
        let is_first = |[x, y, z]: [f64; 3]| first([(1e4 * x.hypot(y)).round() / 1e4, z]);
        let a = where_all(&surface, is_first);
        // The faces beside the first one: all others but bottom and rim.
        let near = where_all(&surface, |[x, y, z]| {
            z >= 6.99 && (x.hypot(y) < 8.01 || outline != seat)
        });
        let b: Vec<u32> = all.into_iter().filter(|t| near.contains(t) && !a.contains(t)).collect();
        let (one, other, both) = (of(&a), of(&b), of(&[a.clone(), b.clone()].concat()));
        assert!(!a.is_empty() && !b.is_empty());
        assert!(one.iter().chain(&other).all(|p| both.contains(p)), "{outline:?}");
        // Only a hollow edge adds what lies between the normals of the two.
        let more = both.iter().filter(|p| !one.contains(p) && !other.contains(p)).count();
        assert_eq!(more > 0, outline == seat, "{outline:?} {more}");
    }
}

#[test]
fn across_a_gap_there_is_no_zone() {
    // A deep groove between the radii 8 and 9, whose outer wall is chosen.
    let outline = [
        [0.0, 0.0],
        [16.0, 0.0],
        [16.0, 30.0],
        [9.0, 30.0],
        [9.0, 5.0],
        [8.0, 5.0],
        [8.0, 30.0],
        [0.0, 30.0],
    ];
    let surface = turned(96, &outline);
    let wall = where_all(&surface, |[x, y, _]| (x.hypot(y) - 9.0).abs() < 0.05);
    let (centers, _) = solid(&surface, 0.5, zone(wall, 3.0, None, true));
    assert!(!centers.is_empty() && centers.iter().all(|[x, y, _]| x.hypot(*y) > 8.6));
}

/// Single precision puts such a center on either side of the border.
#[test]
fn a_center_straight_below_the_rim_belongs_to_the_zone_in_every_unit() {
    for unit in [1.0, 0.7, 25.4, 1e-3] {
        let surface = open("a.stl", &binary(&cuboid([0.0; 3], [20.0 * unit; 3], 5)))
            .unwrap()
            .surface;
        let top = where_all(&surface, |p| p[2] > 19.9 * unit);
        let spot = Spot::Stretch {
            from: [2.5 * unit, 0.0, 0.0],
            to: [10.5 * unit, 0.0, 0.0],
        };
        let (centers, _) = solid(&surface, unit, zone(top, 4.0 * unit, Some(spot), true));
        assert_eq!(centers.len(), 9 * 20 * 4, "{unit}");
    }
}

#[test]
fn under_a_boss_the_zone_is_as_wide_as_the_boss() {
    let surface = turned(
        96,
        &[
            [0.0, 0.0],
            [30.0, 0.0],
            [30.0, 10.0],
            [6.0, 10.0],
            [6.0, 12.0],
            [0.0, 12.0],
        ],
    );
    let top = where_all(&surface, |p| p[2] == 12.0);
    let (centers, _) = solid(&surface, 0.5, zone(top, 5.0, None, true));
    let volume = 0.125 * centers.len() as f64;
    assert!((volume / (PI * 36.0 * 5.0) - 1.0).abs() < 0.03, "{volume}");
    // At the top the cells count that the rim passes.
    assert!(
        centers
            .iter()
            .all(|[x, y, z]| x.hypot(*y) < if *z > 11.5 { 6.36 } else { 6.01 })
    );
}

/// A stretch that ends a hair beside a ring of the file leaves triangles without a height, and so do some files.
#[test]
fn thin_triangles_at_the_rim_change_nothing() {
    let surface = block(1.0, 96);
    let cells = |to: f64| solid(&surface, 0.5, zone(wall(&surface, 1.0), 3.0, stretch(3.3, to), true)).0;
    let expected = cells(8.0);
    assert!(expected.iter().all(|p| p[2] < 8.0));
    for beside in [-1e-5, -1e-7, 1e-12, 1e-9, 1e-7, 1e-6, 1e-5, 2.5e-5, 3e-5, 1e-4, 1e-3] {
        let all = cells(8.0 + beside);
        assert!(expected.iter().all(|p| all.contains(p)), "{beside}");
        // Further up only the cells that the wall just passes.
        let above = all.iter().filter(|p| p[2] > 8.0);
        assert!(above.clone().all(|[x, y, z]| *z < 8.5 && x.hypot(*y) < 3.4), "{beside}");
        assert!(beside > 5e-6 || above.count() == 0, "{beside}");
    }
}

/// Single precision turns the normals of thin triangles, and more so far from the origin.
#[test]
fn below_a_circle_on_a_tilted_face_a_zone_is_a_cylinder() {
    let (sin, cos) = 0.7f64.sin_cos();
    let (s, c) = 0.5f64.sin_cos();
    let turn = |[x, y, z]: [f64; 3]| {
        let (x, y) = (cos * x - sin * y, sin * x + cos * y);
        [x, c * y - s * z, s * y + c * z]
    };
    // The top has rows of very different heights, some of them almost none.
    let rows = [
        0.0,
        5.0,
        5.0 + 1e-6,
        7.3,
        7.3 + 3e-6,
        7.3 + 5e-5,
        9.0,
        9.001,
        13.0,
        20.0,
    ];
    let mut all = vec![];
    for row in rows.windows(2) {
        let (from, to) = (row[0], row[1]);
        let columns: Vec<f64> = (0..=7).map(|i| 20.0 / 7.0 * i as f64).collect();
        for x in columns.windows(2) {
            let [a, b, c, d] = [[x[0], from], [x[1], from], [x[1], to], [x[0], to]];
            all.extend([[a, b, c], [a, c, d]].map(|t| t.map(|[x, y]| [x, y, 10.0])));
            all.extend([[a, c, b], [a, d, c]].map(|t| t.map(|[x, y]| [x, y, 0.0])));
            for (x, is_there) in [(0.0, x[0] == 0.0), (20.0, x[1] == 20.0)] {
                if is_there {
                    let [a, b, c, d] = [[x, from, 0.0], [x, to, 0.0], [x, to, 10.0], [x, from, 10.0]];
                    let side = [[a, b, c], [a, c, d]];
                    all.extend(if x == 0.0 {
                        side.map(|[a, b, c]| [a, c, b])
                    } else {
                        side
                    });
                }
            }
            for (y, is_there) in [(0.0, from == 0.0), (20.0, to == 20.0)] {
                if is_there {
                    let [a, b, c, d] = [[x[0], y, 0.0], [x[1], y, 0.0], [x[1], y, 10.0], [x[0], y, 10.0]];
                    let side = [[a, b, c], [a, c, d]];
                    all.extend(if y == 0.0 {
                        side
                    } else {
                        side.map(|[a, b, c]| [a, c, b])
                    });
                }
            }
        }
    }
    for (unit, away) in [(1.0, 0.0), (25.4, 0.0), (1.0, 300.0)] {
        let placed = |p: [f64; 3]| turn(p).map(|x| unit * (x + away));
        let part: Vec<_> = all.iter().map(|t| t.map(placed)).collect();
        let surface = open("a.stl", &binary(&part)).unwrap().surface;
        // Its places as they were before the turn.
        let back = |p: [f64; 3]| {
            let [x, y, z] = p.map(|x| x / unit - away);
            let (y, z) = (c * y + s * z, c * z - s * y);
            [cos * x + sin * y, cos * y - sin * x, z]
        };
        let top = where_all(&surface, |p| back(p)[2] > 9.99);
        for [x, y, radius] in [[8.0, 6.0, 4.0], [10.0, 8.0, 2.0], [6.0, 12.0, 5.0], [10.0, 9.0, 2.0]] {
            let spot = Spot::Ball {
                center: placed([x, y, 10.0]),
                radius: radius * unit,
            };
            let (centers, grid) = solid(&surface, 0.5 * unit, zone(top.clone(), 4.0 * unit, Some(spot), true));
            // Further up are the cells that the rim passes.
            let count = centers.iter().filter(|p| back(**p)[2] < 9.0).count();
            let volume = count as f64 * grid.size.iter().product::<f64>() / unit.powi(3);
            assert!(
                (volume / (PI * radius * radius * 3.0) - 1.0).abs() < 0.08,
                "{unit} {away} {radius}: {volume}"
            );
            for p in centers.iter().map(|p| back(*p)) {
                let r = (p[0] - x).hypot(p[1] - y);
                let slack = if p[2] > 10.0 - 0.5 { 0.5 } else { 0.01 };
                assert!(
                    r < radius + slack && p[2] > 5.99,
                    "{unit} {away} {radius}: {r} {}",
                    p[2]
                );
            }
        }
    }
}

/// Single precision moves the corners of a part far from the origin by more, and its flats can be as narrow as that.
#[test]
fn far_from_the_origin_a_zone_loses_nothing() {
    for (sides, away) in [(500, 1000.0), (360, 3000.0), (360, 10_000.0), (96, 100_000.0)] {
        let hole = patch(sides, 100, |u, v| {
            let angle = 2.0 * PI * (1.0 - u).fract();
            [INNER * angle.cos() + away, INNER * angle.sin(), HEIGHT * v]
        });
        let block = block(1.0, sides);
        let moved = |t: &[u32; 3]| {
            t.map(|k| {
                let [x, y, z] = block.points[k as usize];
                [x + away, y, z]
            })
        };
        let is_wall = |t: &[[f64; 3]; 3]| t.iter().all(|p| (p[0] - away).hypot(p[1]) < INNER + 1.0);
        let others = block.triangles.iter().map(moved).filter(|t| !is_wall(t));
        let surface = open("a.stl", &binary(&hole.into_iter().chain(others).collect::<Vec<_>>()))
            .unwrap()
            .surface;
        let wall = where_all(&surface, |[x, y, _]| (x - away).hypot(y) < INNER + 1.0);
        let [round, straight] =
            [false, true].map(|is| solid(&surface, 0.35, zone(wall.clone(), 3.0, None, is)).0.len());
        assert!(
            round.abs_diff(straight) < round / 100,
            "{sides} {away}: {straight} of {round}"
        );
    }
}

/// Deeper than the radius of a rounding its normals have crossed and part again.
#[test]
fn behind_a_rounding_nothing_is_missing_beyond_its_center() {
    let count = |flats: usize, cell: f64| {
        let arc = (0..=flats).map(|i| (0.5 * PI * i as f64 / flats as f64).sin_cos());
        let arc = arc.map(|(s, c)| [9.0 + c, 9.0 + s]);
        let outline: Vec<_> = [[0.0, 0.0], [10.0, 0.0]]
            .into_iter()
            .chain(arc)
            .chain([[0.0, 10.0]])
            .collect();
        let surface = turned(96, &outline);
        let inside = |[x, y, z]: [f64; 3]| (x.hypot(y) - 9.0).hypot(z - 9.0);
        let edge = where_all(&surface, |p| (inside(p) - 1.0).abs() < 1e-3 && p[2] > 8.99);
        let (centers, _) = solid(&surface, cell, zone(edge, 5.0, None, true));
        centers
    };
    let [few, many] = [count(8, 0.5), count(11, 0.5)];
    let differ = few.iter().filter(|p| !many.contains(p)).count() + many.iter().filter(|p| !few.contains(p)).count();
    assert!(differ < few.len() / 25, "{differ} of {}", few.len());
}

/// Two faces that meet at an outer edge: all along both of them.
#[test]
fn faces_side_by_side_have_no_rim_between_them() {
    let surface = open("a.stl", &binary(&cuboid([0.0; 3], [8.0; 3], 2))).unwrap().surface;
    let both = where_all(&surface, |p| p[2] == 8.0 || p[0] == 8.0);
    let both = both
        .into_iter()
        .chain(where_all(&surface, |p| p[2] == 8.0))
        .chain(where_all(&surface, |p| p[0] == 8.0));
    let mut both: Vec<u32> = both.collect();
    both.sort_unstable();
    both.dedup();
    let (centers, _) = solid(&surface, 1.0, zone(both, 2.0, None, true));
    assert_eq!(centers.len(), 8 * (64 - 36));
}

#[test]
fn on_a_mesh_a_zone_has_the_cells_behind_its_faces_only() {
    for unit in [1.0, 1e-3] {
        for count in [8, 16] {
            let at = |p: [f64; 3]| p.map(|x| 8.0 * unit * x);
            let part = open("a.vtk", &bricks([count; 3], Cut::Hexahedra, false, at)).unwrap();
            let top = where_all(&part.surface, |p| p[2] > 7.99 * unit);
            let left: Vec<u32> = {
                let within = where_all(&part.surface, |p| p[0] < 4.01 * unit);
                top.into_iter().filter(|t| within.contains(t)).collect()
            };
            let volume = part.volume.as_ref().unwrap();
            let solid = |straight| {
                let all = [zone(left.clone(), 2.0 * unit, None, straight)];
                let placed = with(|cx| place_on_mesh(&part.surface, volume, STEEL, &all, None, false, cx))
                    .unwrap()
                    .0;
                placed.zones.iter().filter(|zone| **zone == Zone::Solid).count()
            };
            assert!(volume.mesh.kinds.iter().all(|kind| *kind == CellKind::Hexahedron));
            // Half of the top, a quarter of the height.
            assert_eq!(solid(true), count.pow(3) / 8, "{unit} {count}");
            assert!(solid(false) > solid(true));
        }
    }
}
