//! Curved faces for a result whose shape is known exactly.

use std::collections::BTreeMap;
use topo_core::discretization::Grid;
use topo_core::job::{CancelWord, Context};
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
fn faces(cells: [usize; 3], cell: f64, outside: &dyn Fn(Vec3) -> f64, deviation: f64, cx: &Context<'_>) -> Skin {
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
    let uncut = iso_surface(&grid, &density.collect::<Vec<_>>(), 0.5, cx).unwrap();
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
    smooth(&shape, &uncut, deviation * cell, cx).unwrap()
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
    faces(cells.map(|c| c * finer), cell / by, &outside, 0.2, cx)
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
        let skin = faces(cells, 1.0, &beside, 0.2, cx);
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
        let skin = faces([31, 24, 30], 1.0, &outside, 0.2, cx);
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
