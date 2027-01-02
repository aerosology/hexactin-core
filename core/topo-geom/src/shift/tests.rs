use super::{Shape, Shifting};
use crate::Surface;
use crate::fitted::is_nearly_mirrored;
use crate::place::{Body, FaceCondition};
use crate::surface::examine;
use crate::vector::{Vec3, bounds};
use topo_core::discretization::Grid;
use topo_core::job::{CancelWord, Context, JobError};
use topo_core::pool::NativePool;
use topo_core::problem::Zone;

pub(super) fn with<T>(threads: usize, run: impl FnOnce(&Context<'_>) -> T) -> T {
    let (pool, cancel) = (NativePool::new(threads).unwrap(), CancelWord::new());
    run(&Context {
        pool: &pool,
        cancel: &cancel,
        id: 1,
    })
}

/// Its sides in squares, so that points are where thickness is looked up
pub(super) fn block(min: Vec3, max: Vec3) -> Surface {
    const N: usize = 4;
    let mut all = Surface::default();
    for d in 0..3 {
        let (u, v) = ((d + 1) % 3, (d + 2) % 3);
        for side in [min, max] {
            for n in 0..N * N {
                let corner = |i: usize, j: usize| {
                    let mut p = side;
                    for (axis, at) in [(u, n % N + i), (v, n / N + j)] {
                        p[axis] = min[axis] + (max[axis] - min[axis]) * at as f64 / N as f64;
                    }
                    p
                };
                let mut square = [corner(0, 0), corner(1, 0), corner(1, 1), corner(0, 1)];
                if side == min {
                    square.reverse();
                }
                for t in [[0, 1, 2], [0, 2, 3]] {
                    let numbers = t.map(|k| {
                        let known = all.points.iter().position(|p| *p == square[k]);
                        known.unwrap_or_else(|| {
                            all.points.push(square[k]);
                            all.points.len() - 1
                        }) as u32
                    });
                    all.triangles.push(numbers);
                }
            }
        }
    }
    all
}

/// A ball stretched to these radii
fn round(center: Vec3, radii: Vec3, cells: &Context<'_>) -> Surface {
    let size = 2.0 / 40.0;
    let grid = Grid {
        cells: [48; 3],
        size: [size; 3],
        origin: [-24.0 * size; 3],
    };
    let mut all = crate::iso::iso_surface_of(&grid, 1.0, cells, &mut |k, values| {
        for (n, to) in values.iter_mut().enumerate() {
            let p = [n % 49, n / 49, k].map(|n| grid.origin[0] + size * n as f64);
            *to = (1.0 + 5.0 * (1.0 - p.iter().map(|x| x * x).sum::<f64>().sqrt())).max(0.0);
        }
    })
    .unwrap();
    for p in &mut all.points {
        *p = [0, 1, 2].map(|d| center[d] + radii[d] * p[d]);
    }
    all
}

fn volume(surface: &Surface, cx: &Context<'_>) -> f64 {
    examine(&mut surface.clone(), 0, None, cx).unwrap().0.volume.unwrap()
}

fn shifted(
    result: &Surface,
    part: &Surface,
    conditions: &[FaceCondition],
    [size, least, reach, shift]: [f64; 4],
    cx: &Context<'_>,
) -> Result<Surface, JobError> {
    let shape = Shape {
        surface: result,
        part,
        conditions,
        together: &[],
        pockets: &[],
        cell: size,
    };
    Shifting::new(&shape, least, reach, cx)?.surface(shift, cx)
}

/// How high the surface is above and below the middle of the part, along z beside x and y
fn heights(surface: &Surface, [x, y]: [f64; 2], within: f64) -> Vec<f64> {
    let points = surface.points.iter();
    let mut near: Vec<f64> = points
        .filter(|p| (p[0] - x).abs() < within && (p[1] - y).abs() < within)
        .map(|p| p[2])
        .collect();
    near.sort_by(f64::total_cmp);
    near.dedup_by(|a, b| (*a - *b).abs() < 1e-4 * within);
    near
}

#[test]
fn a_ball_gets_the_new_radius_in_every_unit_and_on_a_finer_grid() {
    with(2, |cx| {
        for unit in [1.0, 1e-3] {
            let part = block([5.0 * unit, 0.0, 0.0], [35.0 * unit, 30.0 * unit, 30.0 * unit]);
            let ball = round([20.0, 15.0, 15.0].map(|x| x * unit), [10.0 * unit; 3], cx);
            let before = volume(&ball, cx);
            for (size, allowed) in [(1.0, 3e-3), (0.5, 1e-3)] {
                for shift in [-0.9, -0.2, 0.0, 0.7] {
                    let moved = shifted(&ball, &part, &[], [size * unit, 0.0, unit, shift * unit], cx).unwrap();
                    let grown = (volume(&moved, cx) / before).cbrt();
                    let exact = (10.0 + shift) / 10.0;
                    assert!((grown / exact - 1.0).abs() < allowed, "{unit} {size} {shift}: {grown}");
                }
            }
        }
    });
}

#[test]
fn a_point_knows_where_it_has_come_from() {
    with(2, |cx| {
        let part = block([0.0; 3], [16.0; 3]);
        let lower = block([0.0; 3], [16.0, 16.0, 6.0]);
        let shape = Shape {
            surface: &lower,
            part: &part,
            conditions: &[],
            together: &[],
            pockets: &[],
            cell: 1.0,
        };
        let shifting = Shifting::new(&shape, 0.0, 1.0, cx).unwrap();
        let points = [[8.0, 8.0, 6.75], [0.0, 8.0, 6.75], [0.0, 8.0, 3.0], [8.0, 8.0, 0.0]];
        let ways = shifting.ways(&points, 0.75, cx).unwrap();
        for (way, exact) in ways.iter().zip([0.75, 0.75, 0.0, 0.0]) {
            assert!(
                way[0].abs() + way[1].abs() < 1e-9 && (way[2] - exact).abs() < 1e-9,
                "{ways:?}"
            );
        }
    });
}

#[test]
fn the_sides_of_the_part_stay() {
    with(2, |cx| {
        let part = block([0.0; 3], [16.0; 3]);
        let lower = block([0.0; 3], [16.0, 16.0, 6.0]);
        let moved = shifted(&lower, &part, &[], [1.0, 0.0, 1.0, 0.75], cx).unwrap();
        let (min, max) = bounds(&moved.points);
        assert!((max[2] - 6.75).abs() < 1e-4, "{max:?}");
        // All else goes on beyond the part, to be cut off there.
        assert!(
            min.iter().all(|x| *x < -0.5) && max[0] > 16.5 && max[1] > 16.5,
            "{min:?} {max:?}"
        );
        assert!(shifted(&part, &part, &[], [1.0, 0.0, 1.0, 0.5], cx).is_err());
    });
}

#[test]
fn a_wall_keeps_the_least_thickness_and_a_thinner_one_stays() {
    with(2, |cx| {
        let part = block([0.0; 3], [16.0; 3]);
        let between = |z: [f64; 2], least: f64, shift: f64| {
            let wall = block([0.0, 0.0, z[0]], [16.0, 16.0, z[1]]);
            let moved = shifted(&wall, &part, &[], [1.0, least, 1.0, shift], cx).unwrap();
            heights(&moved, [8.0, 8.0], 2.0)
        };
        let close = |found: Vec<f64>, exact: &[f64]| {
            let fits = found.iter().zip(exact).all(|(a, b)| (a - b).abs() < 1e-3);
            assert!(found.len() == exact.len() && fits, "{found:?} {exact:?}");
        };
        close(between([7.0, 10.0], 2.0, -0.25), &[7.25, 9.75]);
        close(between([7.0, 10.0], 2.0, -1.0), &[7.5, 9.5]);
        close(between([7.0, 10.0], 3.5, -1.0), &[7.0, 10.0]);
        close(between([7.0, 10.0], 3.5, 0.5), &[6.5, 10.5]);
        // Only one side of a wall at the side of the part moves.
        close(between([0.0, 3.0], 2.5, -1.0)[1..].to_vec(), &[2.5]);
    });
}

#[test]
fn solid_zones_stay_and_empty_ones_stay_empty() {
    with(2, |cx| {
        let part = block([0.0; 3], [16.0; 3]);
        // Not symmetric along x: there the zones would count for both sides.
        let lower = block([1.0, 0.0, 0.0], [16.0, 16.0, 8.0]);
        let zone = |min: Vec3, max: Vec3, zone: Zone| FaceCondition::ZoneIn {
            body: Body::Box { min, max },
            zone,
        };
        let zones = [
            zone([0.0, 0.0, 0.0], [6.0, 16.0, 8.0], Zone::Solid),
            zone([11.0, 0.0, 8.0], [16.0, 16.0, 12.0], Zone::Void),
        ];
        let at = |shift: f64| {
            let moved = shifted(&lower, &part, &zones, [1.0, 0.0, 1.0, shift], cx).unwrap();
            [3.5, 8.5, 14.0].map(|x| *heights(&moved, [x, 8.0], 1.0).last().unwrap())
        };
        for (shift, exact) in [(-0.75, [8.0, 7.25, 7.25]), (0.75, [8.75, 8.75, 8.0])] {
            let found = at(shift);
            assert!(
                found.iter().zip(exact).all(|(a, b)| (a - b).abs() < 1e-3),
                "{shift}: {found:?}"
            );
        }
    });
}

#[test]
fn a_symmetric_result_stays_symmetric_and_threads_change_nothing() {
    let moved = |threads: usize| {
        with(threads, |cx| {
            // The middle of its grid lies between nodes.
            let part = block([0.0; 3], [33.0, 21.0, 21.0]);
            let result = round([16.5, 10.0, 10.0], [13.0, 6.0, 4.0], cx);
            let moved = shifted(&result, &part, &[], [1.0, 2.0, 1.0, -0.6], cx).unwrap();
            assert!(is_nearly_mirrored(&moved, 0, 16.5, 1.0, cx).unwrap());
            assert!(!is_nearly_mirrored(&moved, 1, 10.5, 1.0, cx).unwrap());
            moved
        })
    };
    assert_eq!(moved(1), moved(5));
}
