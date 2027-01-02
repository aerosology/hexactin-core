//! Curved faces for a result whose shape is known exactly.

use std::collections::BTreeMap;
use topo_core::discretization::Grid;
use topo_core::job::{CancelWord, Context, JobError};
use topo_core::pool::NativePool;
use topo_geom::shift::Shape;
use topo_geom::smooth::{Skin, smooth};
use topo_geom::{Surface, iso_surface};

type Vec3 = [f64; 3];

fn with_threads<T>(threads: usize, work: impl FnOnce(&Context<'_>) -> T) -> T {
    let (pool, cancel) = (NativePool::new(threads).unwrap(), CancelWord::new());
    work(&Context {
        pool: &pool,
        cancel: &cancel,
        id: 1,
    })
}

/// A box around `cells` cells of size `cell`
fn sides(cells: [usize; 3], cell: f64) -> Surface {
    let points = (0..8usize).map(|c| [0, 1, 2].map(|d| if c >> d & 1 == 1 { cells[d] as f64 * cell } else { 0.0 }));
    let squares = [
        [0, 4, 6, 2],
        [1, 3, 7, 5],
        [0, 1, 5, 4],
        [2, 6, 7, 3],
        [0, 2, 3, 1],
        [4, 5, 7, 6],
    ];
    Surface {
        points: points.collect(),
        triangles: squares
            .iter()
            .flat_map(|[a, b, c, d]| [[*a, *b, *c], [*a, *c, *d]])
            .collect(),
    }
}

/// `outside`: how far a place is outside of the result, in cells
fn uncut(cells: [usize; 3], cell: f64, outside: &dyn Fn(Vec3) -> f64, cx: &Context<'_>) -> Surface {
    let grid = Grid {
        cells,
        size: [cell; 3],
        origin: [0.0; 3],
    };
    let nodes = cells.map(|c| c + 1);
    let density = (0..nodes.iter().product()).map(|n| {
        let p = [n % nodes[0], n / nodes[0] % nodes[1], n / nodes[0] / nodes[1]].map(|n| n as f64);
        (0.5 - 0.25 * outside(p)).clamp(0.0, 1.0) as f32
    });
    iso_surface(&grid, &density.collect::<Vec<_>>(), 0.5, cx).unwrap()
}

fn faces(
    cells: [usize; 3],
    cell: f64,
    outside: &dyn Fn(Vec3) -> f64,
    deviation: f64,
    cx: &Context<'_>,
) -> Result<Skin, JobError> {
    let uncut = uncut(cells, cell, outside, cx);
    // What reaches through a side of the box straight is cut off by moving it there.
    let mut surface = uncut.clone();
    for p in &mut surface.points {
        *p = [0, 1, 2].map(|d| p[d].clamp(0.0, cells[d] as f64 * cell));
    }
    let shape = Shape {
        surface: &surface,
        part: &sides(cells, cell),
        conditions: &[],
        together: &[],
        pockets: &[],
        cell,
    };
    smooth(&shape, &uncut, deviation * cell, cx)
}

fn share(t: f64) -> [f64; 4] {
    let s = 1.0 - t;
    [s * s * s, 3.0 * t * s * s, 3.0 * t * t * s, t * t * t]
}

/// Places on a face, and the normals there
fn places(poles: &[Vec3], steps: usize) -> Vec<(Vec3, Vec3)> {
    let at = |u: f64, v: f64| {
        let (a, b) = (share(u), share(v));
        [0, 1, 2].map(|d| (0..16).map(|n| poles[n][d] * a[n / 4] * b[n % 4]).sum::<f64>())
    };
    let step = 1e-4;
    let way = |a: Vec3, b: Vec3| [0, 1, 2].map(|d| b[d] - a[d]);
    (0..steps * steps)
        .map(|n| {
            let (u, v) = ((n / steps) as f64 + 0.5, (n % steps) as f64 + 0.5);
            let (u, v) = (u / steps as f64, v / steps as f64);
            let (a, b) = (
                way(at(u - step, v), at(u + step, v)),
                way(at(u, v - step), at(u, v + step)),
            );
            (
                at(u, v),
                [
                    a[1] * b[2] - a[2] * b[1],
                    a[2] * b[0] - a[0] * b[2],
                    a[0] * b[1] - a[1] * b[0],
                ],
            )
        })
        .collect()
}

/// Each edge has the poles that its faces have there, and lies between two of them that run through it in opposite directions.
fn check_edges(skin: &Skin) {
    let mut uses = BTreeMap::<i32, Vec<bool>>::new();
    for (poles, sides) in skin.poles.as_chunks::<16>().0.iter().zip(&skin.sides) {
        let along = [[0, 4, 8, 12], [12, 13, 14, 15], [3, 7, 11, 15], [0, 1, 2, 3]];
        for (k, (side, places)) in sides.iter().zip(along).enumerate() {
            let mut own = places.map(|n| poles[n]);
            if *side < 0 {
                own.reverse();
            }
            assert_eq!(own, skin.edges[4 * (side.unsigned_abs() as usize - 1)..][..4]);
            uses.entry(side.abs()).or_default().push((*side > 0) == (k < 2));
        }
    }
    assert_eq!(4 * uses.len(), skin.edges.len());
    assert!(uses.values().all(|u| u.len() == 2 && u[0] != u[1]));
}

fn distance(p: Vec3, q: Vec3) -> f64 {
    (0..3).map(|d| (p[d] - q[d]).powi(2)).sum::<f64>().sqrt()
}

/// A ball with a hollow: cells, its middle, and both radii
const BALL: ([usize; 3], Vec3, f64, f64) = ([32, 30, 31], [16.2, 15.1, 15.4], 12.0, 6.0);

fn ball(finer: usize, cell: f64, cx: &Context<'_>) -> Skin {
    let (cells, middle, wide, narrow) = BALL;
    let by = finer as f64;
    let outside = |p: Vec3| {
        let r = distance(p, middle.map(|x| x * by));
        (r - wide * by).max(narrow * by - r)
    };
    faces(cells.map(|c| c * finer), cell / by, &outside, 0.2, cx).unwrap()
}

/// The farthest that a place on the ball is from where it should be, in cells of the coarse one
fn off(skin: &Skin, cell: f64) -> f64 {
    let (_, middle, wide, narrow) = BALL;
    let mut most = 0.0f64;
    for (poles, hollow) in skin.poles.as_chunks::<16>().0.iter().zip(&skin.hollow) {
        for (p, normal) in places(poles, 4) {
            let p = p.map(|x| x / cell);
            most = most.max((distance(p, middle) - if *hollow { narrow } else { wide }).abs());
            // Also those of the hollow look away from its middle.
            assert!((0..3).map(|d| normal[d] * (p[d] - middle[d])).sum::<f64>() > 0.0);
        }
    }
    most
}

#[test]
fn a_ball_with_a_hollow_is_round_whatever_its_unit_and_its_cells() {
    with_threads(4, |cx| {
        let coarse = ball(1, 1.0, cx);
        check_edges(&coarse);
        assert!(coarse.hollow.contains(&true) && coarse.hollow.contains(&false));
        let first = off(&coarse, 1.0);
        assert!(first < 0.1, "{first}");
        assert!(coarse.sides.len() < 1200, "{}", coarse.sides.len());
        // In meters instead of millimeters
        let small = ball(1, 1e-3, cx);
        assert!(off(&small, 1e-3) < 0.1);
        assert!((small.farthest / coarse.farthest - 1e-3).abs() < 2e-4);
        let fine = ball(2, 1.0, cx);
        let second = off(&fine, 1.0);
        assert!(second < 0.6 * first, "{second} {first}");
    });
}

/// As after smoothing, whose cells are finer than those of the optimization
#[test]
fn finer_cells_take_no_more_faces_for_the_same_deviation() {
    with_threads(2, |cx| {
        let outside =
            |finer: f64| move |p: Vec3| distance(p, [16.2 * finer, 15.1 * finer, 15.4 * finer]) - 12.0 * finer;
        let coarse = faces([32, 30, 31], 1.0, &outside(1.0), 0.2, cx).unwrap();
        let fine = faces([64, 60, 62], 0.5, &outside(2.0), 0.4, cx).unwrap();
        let (coarse, fine) = (coarse.sides.len() as f64, fine.sides.len() as f64);
        assert!((fine / coarse - 1.0).abs() < 0.2, "{fine} {coarse}");
    });
}

#[test]
fn any_number_of_threads_gives_the_same_faces() {
    let skins = [1, 4].map(|threads| with_threads(threads, |cx| ball(1, 1.0, cx)));
    assert_eq!(skins[0].poles, skins[1].poles);
    assert_eq!(skins[0].edges, skins[1].edges);
    assert_eq!(skins[0].sides, skins[1].sides);
}

/// Without a rim at the sides of the part, where the cut comes later
#[test]
fn a_bar_goes_on_straight_through_the_sides_of_the_part() {
    with_threads(4, |cx| {
        let (cells, radius) = ([24, 20, 20], 6.0);
        let beside = |p: Vec3| distance([0.0, p[1], p[2]], [0.0, 10.1, 9.8]) - radius;
        let skin = faces(cells, 1.0, &beside, 0.2, cx).unwrap();
        check_edges(&skin);
        let all: Vec<Vec3> = skin
            .poles
            .as_chunks::<16>()
            .0
            .iter()
            .flat_map(|f| places(f, 4))
            .map(|(p, _)| p)
            .collect();
        let most = |axis: f64| {
            all.iter()
                .filter(|p| (p[0] - 12.0).abs() < axis)
                .map(|p| beside(*p).abs())
                .fold(0.0, f64::max)
        };
        assert!(most(12.0) < 0.15, "{}", most(12.0));
        let ends = all.iter().fold([0.0f64; 2], |[a, b], p| [a.min(p[0]), b.max(p[0])]);
        assert!(ends[0] < -3.0 && ends[1] > 27.0, "{ends:?}");
    });
}

/// The nearest place to one side of a wall may be on the other one.
#[test]
fn both_sides_of_a_thin_wall_stay_apart() {
    with_threads(4, |cx| {
        // A bent plate, 1.4 cells thick
        let middle = |p: Vec3| distance([p[0], p[1], 0.0], [15.3, -20.0, 0.0]) - 34.0;
        let outside = |p: Vec3| {
            let rim = (p[0] - 15.3).abs().max((p[2] - 15.2).abs()) - 11.0;
            let wall = middle(p).abs() - 0.7;
            wall.max(rim)
        };
        let skin = faces([31, 24, 30], 1.0, &outside, 0.2, cx).unwrap();
        assert!(skin.farthest < 0.4, "{}", skin.farthest);
        check_edges(&skin);
        let (mut inner, mut outer) = (0, 0);
        for (p, _) in skin.poles.as_chunks::<16>().0.iter().flat_map(|f| places(f, 4)) {
            if (p[0] - 15.3).abs().max((p[2] - 15.2).abs()) < 8.0 {
                let at = middle(p);
                assert!((at.abs() - 0.7).abs() < 0.1, "{at}");
                if at < 0.0 { inner += 1 } else { outer += 1 }
            }
        }
        assert!(inner > 500 && outer > 500, "{inner} {outer}");
    });
}

/// The distance to the nearest face from a place, roughly
fn to_faces(p: Vec3, skin: &Skin) -> f64 {
    let all = skin.poles.as_chunks::<16>().0.iter().flat_map(|f| places(f, 6));
    all.fold(f64::INFINITY, |m, (q, _)| m.min(distance(p, q)))
}

/// Its layout can miss it without any other place being off.
#[test]
fn a_thin_fin_with_a_free_end_is_not_lost() {
    with_threads(4, |cx| {
        let outside = |p: Vec3| {
            let fin = ((p[1] - 10.2).abs() - 0.5)
                .max((p[0] - 15.2).abs() - 3.0)
                .max(p[2] - 18.3);
            fin.min(p[2] - 8.3)
        };
        let skin = faces([30, 20, 20], 1.0, &outside, 0.2, cx).unwrap();
        check_edges(&skin);
        assert!(skin.farthest < 0.4, "{}", skin.farthest);
        for p in [
            [13.0, 10.2, 18.2],
            [15.2, 10.2, 18.2],
            [17.4, 10.2, 18.2],
            [18.1, 10.2, 13.0],
        ] {
            let off = to_faces(p, &skin);
            assert!(off < 0.5, "{p:?} {off}");
        }
    });
}

/// Where bars meet, many faces of the layout do too, and one place that fails must not spoil all others.
#[test]
fn bars_in_all_directions_get_faces_and_keep_their_volume() {
    with_threads(4, |cx| {
        let middle = |x: f64| (x - 8.3).rem_euclid(16.0) - 8.0;
        let outside = |p: Vec3| {
            let q = [p[0] + 0.07 * p[1], p[1] + 0.05 * p[2], p[2] + 0.06 * p[0]].map(middle);
            let bars = [[1, 2], [0, 2], [0, 1]].map(|[a, b]| q[a].hypot(q[b]) - 3.0);
            -bars.iter().map(|r| (-r).exp()).sum::<f64>().ln()
        };
        let skin = faces([32, 32, 32], 1.0, &outside, 0.2, cx).unwrap();
        check_edges(&skin);
        assert!(skin.farthest < 0.4, "{}", skin.farthest);
        let radius = 2.0;
        let bar = |p: Vec3| distance([0.0, p[1], p[2]], [0.0, 6.1, 4.9]) - radius;
        let thin = faces([20, 12, 10], 1.0, &bar, 0.2, cx).unwrap();
        let volume = 20.0 * std::f64::consts::PI * radius * radius;
        assert!(thin.more.abs() < 0.025 * volume, "{}", thin.more / volume);
    });
}

/// The deviation allows faces that are near everywhere and yet take much from a strut with few cells across.
#[test]
fn a_thin_strut_keeps_its_volume() {
    with_threads(4, |cx| {
        for (major, minor) in [(3.5, 1.0), (5.0, 1.2), (5.0, 0.8)] {
            let ring = |p: Vec3| {
                let q = [p[0] - 8.1, p[1] - 8.2, p[2] - 5.1];
                (q[0].hypot(q[1]) - major).hypot(q[2]) - minor
            };
            let skin = faces([16, 16, 10], 1.0, &ring, 0.3, cx).unwrap();
            let volume = 2.0 * std::f64::consts::PI.powi(2) * major * minor * minor;
            assert!(
                skin.more.abs() < 0.04 * volume,
                "{major} {minor}: {}",
                skin.more / volume
            );
        }
    });
}

/// The bar leaves a splinter between its surface and a side of the part, far thinner than a cell.
#[test]
fn a_splinter_at_a_side_is_not_missed() {
    with_threads(4, |cx| {
        let middle = |x: f64| (x - 8.3).rem_euclid(16.0) - 8.0;
        let outside = |p: Vec3| {
            let (y, z) = (p[1] + 32.0, p[2] + 16.0);
            let q = [p[0] + 0.07 * y, y + 0.05 * z, z + 0.06 * p[0]].map(middle);
            let bars = [[1, 2], [0, 2], [0, 1]].map(|[a, b]| q[a].hypot(q[b]) - 3.0);
            2.0 * bars.into_iter().fold(f64::INFINITY, f64::min)
        };
        let skin = faces([10, 16, 16], 1.0, &outside, 0.2, cx).unwrap();
        assert!(skin.farthest < 0.4, "{}", skin.farthest);
    });
}

#[test]
fn faces_that_leave_something_out_are_refused_and_a_full_part_has_none() {
    with_threads(4, |cx| {
        let ball = |p: Vec3| distance(p, [5.0, 5.0, 5.0]) - 3.0;
        let other = |p: Vec3| ball(p).min(distance(p, [14.0, 5.0, 5.0]) - 2.0);
        let (cells, grid) = ([20, 10, 10], 1.0);
        let [one, both] = [uncut(cells, grid, &ball, cx), uncut(cells, grid, &other, cx)];
        let of = |surface: &Surface| {
            let shape = Shape {
                surface,
                part: &sides(cells, grid),
                conditions: &[],
                together: &[],
                pockets: &[],
                cell: grid,
            };
            smooth(&shape, &one, 0.2, cx)
        };
        assert!(of(&one).is_ok());
        // The second ball is not in what the faces are made from.
        let refused = of(&both).err();
        assert!(matches!(refused, Some(JobError::BadInput(_))), "{refused:?}");
        let full = faces([8, 8, 8], 1.0, &|_| -1.0, 0.2, cx);
        assert!(full.is_ok_and(|skin| skin.sides.is_empty()));
    });
}

#[test]
fn a_hollow_or_a_body_smaller_than_a_patch_gets_faces_too() {
    with_threads(2, |cx| {
        for radius in [0.8, 1.0] {
            let plate = |p: Vec3| (p[2] - 10.0).abs() - 4.0;
            let hole = |p: Vec3| radius - distance(p, [10.0, 10.0, 10.0]);
            let skin = faces([20; 3], 1.0, &|p| plate(p).max(hole(p)), 0.2, cx).unwrap();
            check_edges(&skin);
            assert!(skin.hollow.iter().any(|h| *h) && skin.hollow.iter().any(|h| !h));
            let body = |p: Vec3| distance(p, [10.0, 10.0, 17.0]) - radius;
            let skin = faces([20; 3], 1.0, &|p| plate(p).min(body(p)), 0.2, cx).unwrap();
            check_edges(&skin);
        }
    });
}

#[test]
fn a_large_deviation_does_not_lose_a_thin_wall() {
    with_threads(2, |cx| {
        // A plate 2 cells thick with four rims
        let plate = |p: Vec3| ((p[2] - 10.2).abs() - 1.0).max((p[0] - 15.3).abs().max((p[1] - 15.2).abs()) - 9.0);
        let skin = faces([31, 30, 20], 1.0, &plate, 0.5, cx).unwrap();
        let more = skin.more / (2.0 * 18.0 * 18.0);
        assert!(skin.farthest <= 0.75 && more.abs() < 0.05, "{} {more}", skin.farthest);
    });
}
