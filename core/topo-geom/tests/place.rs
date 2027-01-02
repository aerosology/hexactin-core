//! A part in a grid: shares of cells against exact volumes, conditions against their sums, and the same numbers in
//! every unit, order and number of threads.

mod support;

use std::f64::consts::PI;
use std::time::{Duration, Instant};
use support::*;
use topo_core::discretization::Grid;
use topo_core::job::{CancelWord, Context, Job, JobError};
use topo_core::opt::Optimization;
use topo_core::pool::{NativePool, Pool};
use topo_core::problem::{Aim, FaceSpring, Material, Parameters, Problem, Zone};
use topo_core::symmetry::{Symmetry, Turn};
use topo_geom::Surface;
use topo_geom::place::{Body, FaceCondition, Per, Placed, Plan, Spot, place, plan, plan_layer};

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

fn planned(surface: &Surface, cell: f64) -> Plan {
    with(|cx| plan(surface, cell, &[], false, cx)).unwrap()
}

fn placed(surface: &Surface, grid: &Grid, conditions: &[FaceCondition]) -> Placed {
    with(|cx| place(surface, grid, STEEL, conditions, None, cx)).unwrap()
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

fn part(path: &str) -> Surface {
    open(path, &fixture(path)).unwrap().surface
}

const PARTS: [&str; 4] = [
    "geometry/bracket.stl",
    "geometry/tube.stl",
    "geometry/plate_with_holes.stl",
    "geometry/round_cantilever.stl",
];

fn tube(n: usize) -> Vec<Triangle> {
    let ring = |r: f64, u: f64, y: f64| {
        let angle = 2.0 * std::f64::consts::PI * u.fract();
        [5.0 + r * angle.sin(), y, 5.0 + r * angle.cos()]
    };
    [
        patch(n, 6, |u, v| ring(4.5, u, 30.0 * v)),
        patch(n, 6, |u, v| ring(2.5, u, 30.0 * (1.0 - v))),
        patch(n, 1, |u, v| ring(2.5 + 2.0 * v, u, 0.0)),
        patch(n, 1, |u, v| ring(4.5 - 2.0 * v, u, 30.0)),
    ]
    .concat()
}

/// The longest edge of the box around the part.
fn extent(surface: &Surface) -> f64 {
    let size = |d: usize| {
        let along = || surface.points.iter().map(move |p| p[d]);
        along().fold(f64::MIN, f64::max) - along().fold(f64::MAX, f64::min)
    };
    size(0).max(size(1)).max(size(2))
}

fn volume(surface: &Surface) -> f64 {
    let six: f64 = surface
        .triangles
        .iter()
        .map(|t| {
            let [a, b, c] = t.map(|p| {
                let p = surface.points[p as usize];
                [0, 1, 2].map(|d| p[d] - surface.points[0][d])
            });
            a[0] * (b[1] * c[2] - b[2] * c[1]) + a[1] * (b[2] * c[0] - b[0] * c[2]) + a[2] * (b[0] * c[1] - b[1] * c[0])
        })
        .sum();
    six / 6.0
}

fn filled(grid: &Grid, inside: &[[f32; 8]]) -> f64 {
    let sum: f64 = inside.iter().flatten().map(|s| f64::from(*s)).sum();
    sum / 8.0 * grid.size.iter().product::<f64>()
}

/// Moves the grid by shares of a cell, with one cell more on every side so that the part stays in it.
fn shifted(grid: &Grid, by: [f64; 3]) -> Grid {
    Grid {
        cells: grid.cells.map(|c| c + 2),
        size: grid.size,
        origin: [0, 1, 2].map(|d| grid.origin[d] - (1.0 - by[d]) * grid.size[d]),
    }
}

const SHIFTS: [[f64; 3]; 4] = [[0.0; 3], [0.25, 0.5, 0.75], [0.013, 0.987, 0.5], [1e-4, 0.3141, 1e-8]];

#[test]
fn a_box_of_whole_cells_is_met_exactly() {
    for (min, size, cell, cells) in [
        ([1.0, -2.0, 0.0], [2.0, 3.0, 4.0], 0.5, [4, 6, 8]),
        ([0.1, 0.7, 30.1], [1.2, 0.3, 0.6], 0.1, [12, 3, 6]),
        ([1000.1, 0.0, 0.0], [10.0, 20.0, 5.0], 1.0, [10, 20, 5]),
    ] {
        // Through a binary file: single precision moves the sides.
        let surface = open("", &binary(&cuboid(min, size, 3))).unwrap().surface;
        let plan = planned(&surface, cell);
        assert_eq!((plan.grid.cells, plan.cells), (cells, cells.iter().product()));
    }
    let plan = planned(&surface(&cuboid([0.0; 3], [1.0, 1.0, 1.0], 1)), 0.4);
    assert_eq!(plan.grid.cells, [3; 3]);
    plan.grid.origin.iter().for_each(|x| close(*x, -0.1, 1e-12));
}

#[test]
fn a_plate_gets_one_layer_however_large_the_cells() {
    for length in [1.0, 1e-3, 1.0 / 25.4] {
        for thickness in [0.04, 3.0] {
            let plate = surface(&cuboid(
                [-4.0, 1.0, 2.0].map(|x| x * length),
                [8.0, 6.0, thickness].map(|x| x * length),
                1,
            ));
            for (cell, along) in [(0.5, [16, 12]), (0.125, [64, 48])] {
                let Plan { grid, cells, .. } = with(|cx| plan_layer(&plate, cell * length, &[], cx)).unwrap();
                assert_eq!((grid.cells, cells), ([along[0], along[1], 1], along[0] * along[1]));
                close(grid.size[2], thickness * length, 1e-5); // of a file in single precision
                close(grid.origin[2], 2.0 * length, 1e-5);
                close(filled(&grid, &placed(&plate, &grid, &[]).inside), volume(&plate), 1e-5);
            }
            let halved = with(|cx| plan_layer(&plate, 8.0 / 7.0 * length, &[Turn::mirror(0)], cx)).unwrap();
            assert_eq!(halved.grid.cells, [8, 6, 1]);
        }
    }
    let plate = surface(&cuboid([0.0; 3], [2.0, 2.0, 0.1], 1));
    assert!(refused(with(|cx| plan_layer(&plate, 0.0, &[], cx))).contains("positive"));
}

#[test]
fn every_eighth_of_a_box_has_its_exact_share_at_any_shift() {
    let (min, size) = ([1.0, -2.0, 0.5], [2.0, 3.0, 1.7]);
    let surface = surface(&cuboid(min, size, 3));
    for by in SHIFTS {
        for cell in [0.31, 0.5] {
            let grid = shifted(&planned(&surface, cell).grid, by);
            let inside = placed(&surface, &grid, &[]).inside;
            close(filled(&grid, &inside), size.iter().product(), 1e-6);
            for (c, shares) in inside.iter().enumerate() {
                let at = [
                    c % grid.cells[0],
                    c / grid.cells[0] % grid.cells[1],
                    c / grid.cells[0] / grid.cells[1],
                ];
                for (e, share) in shares.iter().enumerate() {
                    let exact: f64 = (0..3)
                        .map(|d| {
                            let low = grid.origin[d] + (at[d] as f64 + 0.5 * (e >> d & 1) as f64) * cell;
                            let (from, to) = (low.max(min[d]), (low + 0.5 * cell).min(min[d] + size[d]));
                            (to - from).max(0.0) / (0.5 * cell)
                        })
                        .product();
                    assert!((f64::from(*share) - exact).abs() < 2e-6, "{at:?} {e}: {share} {exact}");
                }
            }
        }
    }
}

#[test]
fn round_parts_have_their_exact_volume_in_coarse_and_fine_cells() {
    let (exact, _) = cylinder_size(5.0, 20.0, 48);
    let round = surface(&cylinder(5.0, 20.0, 48));
    let mut shapes = vec![
        (round, exact),
        (surface(&tube(96)), 0.0),
        (surface(&sphere([3.0; 3], 2.0, 24)), 0.0),
    ];
    shapes.extend(PARTS.map(|p| (part(p), 0.0)));
    for (surface, exact) in shapes {
        let exact = if exact > 0.0 { exact } else { volume(&surface) };
        for across in [3.0, 11.0, 40.0] {
            let grid = planned(&surface, extent(&surface) / across).grid;
            for by in SHIFTS {
                let grid = shifted(&grid, by);
                close(filled(&grid, &placed(&surface, &grid, &[]).inside), exact, 1e-6);
            }
        }
    }
}

/// The sums run along x. Along the other two axes other triangles and cuts are at work.
#[test]
fn shares_are_the_same_from_every_direction() {
    let mut parts = PARTS.map(part).to_vec();
    parts.push(surface(&tube(96)));
    for original in parts {
        let grid = planned(&original, extent(&original) / 37.3).grid;
        let inside = placed(&original, &grid, &[]).inside;
        for turn in [1, 2] {
            let axes = [0, 1, 2].map(|d| (d + turn) % 3);
            let mut surface = original.clone();
            surface.points.iter_mut().for_each(|p| *p = axes.map(|d| p[d]));
            let other = Grid {
                cells: axes.map(|d| grid.cells[d]),
                size: axes.map(|d| grid.size[d]),
                origin: axes.map(|d| grid.origin[d]),
            };
            let found = placed(&surface, &other, &[]).inside;
            for (c, shares) in found.iter().enumerate() {
                let own = [
                    c % other.cells[0],
                    c / other.cells[0] % other.cells[1],
                    c / other.cells[0] / other.cells[1],
                ];
                let mut at = [0; 3];
                (0..3).for_each(|d| at[axes[d]] = own[d]);
                let same = &inside[at[0] + grid.cells[0] * (at[1] + grid.cells[1] * at[2])];
                for (e, share) in shares.iter().enumerate() {
                    let corner: usize = (0..3).map(|d| (e >> d & 1) << axes[d]).sum();
                    assert!((share - same[corner]).abs() < 3e-6, "{at:?}: {share} {}", same[corner]);
                }
            }
        }
    }
}

/// Several bodies as one file has them, those marked `true` facing inward.
fn bodies(bodies: &[(Vec<Triangle>, bool)]) -> Surface {
    let all = bodies
        .iter()
        .map(|(b, inward)| if *inward { turned(b) } else { b.clone() });
    surface(&all.collect::<Vec<_>>().concat())
}

fn in_grid(surface: &Surface, cell: f64) -> f64 {
    let grid = planned(surface, cell).grid;
    filled(&grid, &placed(surface, &grid, &[]).inside)
}

#[test]
fn the_file_decides_what_is_a_hollow() {
    let cube = |min: f64, size: f64| cuboid([min; 3], [size; 3], 2);
    // A body with a hollow, one in the hollow, and one beside them.
    let parts = |hollow| {
        bodies(&[
            (cube(0.0, 8.0), false),
            (cube(1.0, 6.0), hollow),
            (cube(2.0, 3.0), false),
            (cube(9.0, 1.0), false),
        ])
    };
    for cell in [0.7, 1.0] {
        close(in_grid(&parts(true), cell), 512.0 - 216.0 + 27.0 + 1.0, 1e-6);
        close(in_grid(&parts(false), 1.0), 512.0 + 1.0, 1e-6);
    }
}

#[test]
fn bodies_that_touch_or_overlap_all_stay() {
    let outline = [[0.0, 0.0], [8.0, 0.0], [8.0, 2.0], [2.0, 2.0], [2.0, 8.0], [0.0, 8.0]];
    let at = |i: usize, z: f64| [outline[i][0], outline[i][1], z];
    let mut angle = Vec::new();
    for i in 0..6 {
        let next = (i + 1) % 6;
        angle.extend([
            [at(i, 0.0), at(next, 0.0), at(next, 7.0)],
            [at(i, 0.0), at(next, 7.0), at(i, 7.0)],
        ]);
    }
    for i in 1..5 {
        angle.extend([
            [at(0, 7.0), at(i, 7.0), at(i + 1, 7.0)],
            [at(0, 0.0), at(i + 1, 0.0), at(i, 0.0)],
        ]);
    }
    for (min, cell, volume) in [
        // Against both walls, off them, and sunk into both by 1.
        ([2.0, 2.0, 1.0], 1.0, 28.0 * 7.0 + 27.0),
        ([2.0, 2.0, 1.0], 0.37, 28.0 * 7.0 + 27.0),
        ([2.01, 2.01, 1.0], 0.37, 28.0 * 7.0 + 27.0),
        ([1.0, 1.0, 1.0], 1.0, 28.0 * 7.0 + 2.0 * 2.0 * 3.0),
    ] {
        let part = bodies(&[(angle.clone(), false), (cuboid(min, [3.0; 3], 1), false)]);
        close(in_grid(&part, cell), volume, 1e-6);
    }
}

/// Triangles whose normal points along `axis`, for `sign` 1 or -1; without an axis, those of a curved face.
fn facing(surface: &Surface, axis: Option<usize>, sign: f64) -> Vec<u32> {
    let normal = |t: &[u32; 3]| {
        let [a, b, c] = t.map(|p| surface.points[p as usize]);
        let (u, v) = ([0, 1, 2].map(|d| b[d] - a[d]), [0, 1, 2].map(|d| c[d] - a[d]));
        let n = [
            u[1] * v[2] - u[2] * v[1],
            u[2] * v[0] - u[0] * v[2],
            u[0] * v[1] - u[1] * v[0],
        ];
        let long = n.iter().map(|x| x * x).sum::<f64>().sqrt();
        n.map(|x| x / long)
    };
    let along = |n: [f64; 3], d: usize| n[d].abs() > 0.999_999;
    (0..surface.triangles.len() as u32)
        .filter(|t| {
            let n = normal(&surface.triangles[*t as usize]);
            match axis {
                Some(d) => along(n, d) && n[d] * sign > 0.0,
                None => !(0..3).any(|d| along(n, d)),
            }
        })
        .collect()
}

fn position(grid: &Grid, node: usize) -> [f64; 3] {
    let [x, y, _] = grid.cells.map(|c| c + 1);
    let at = [node % x, node / x % y, node / x / y];
    [0, 1, 2].map(|d| grid.origin[d] + at[d] as f64 * grid.size[d])
}

fn moments(surface: &Surface, triangles: &[u32], from: [f64; 3]) -> (f64, [f64; 3]) {
    let mut sum = (0.0, [0.0; 3]);
    for t in triangles {
        let [a, b, c] = surface.triangles[*t as usize].map(|p| surface.points[p as usize]);
        let (u, v) = ([0, 1, 2].map(|d| b[d] - a[d]), [0, 1, 2].map(|d| c[d] - a[d]));
        let n = [
            u[1] * v[2] - u[2] * v[1],
            u[2] * v[0] - u[0] * v[2],
            u[0] * v[1] - u[1] * v[0],
        ];
        let area = 0.5 * n.iter().map(|x| x * x).sum::<f64>().sqrt();
        sum.0 += area;
        for d in 0..3 {
            sum.1[d] += area * ((a[d] - from[d]) + (b[d] - from[d]) + (c[d] - from[d])) / 3.0;
        }
    }
    sum
}

fn carried(grid: &Grid, inside: &[[f32; 8]]) -> Vec<bool> {
    let mut nodes = vec![false; grid.node_count()];
    let [x, y, _] = grid.cells;
    for (c, _) in inside.iter().enumerate().filter(|(_, s)| s.iter().any(|s| *s > 0.0)) {
        let at = [c % x, c / x % y, c / x / y];
        for corner in 0..8 {
            let [i, j, k] = [0, 1, 2].map(|d| at[d] + (corner >> d & 1));
            nodes[i + (x + 1) * (j + (y + 1) * k)] = true;
        }
    }
    nodes
}

#[test]
fn force_and_moment_stay_exact_on_nodes_that_can_carry_them() {
    let force = [3.0, -7.0, 11.0];
    let mut parts = PARTS.map(part).to_vec();
    parts.push(surface(&tube(48)));
    parts.push(surface(&cuboid([0.0; 3], [4.0, 5.0, 6.0], 1)));
    for surface in parts {
        let size = extent(&surface);
        let mut faces = vec![facing(&surface, None, 1.0)];
        faces.extend([0, 1, 2].map(|d| facing(&surface, Some(d), 1.0)));
        faces.extend([0, 1, 2].map(|d| facing(&surface, Some(d), -1.0)));
        for across in [4.0, 6.0, 23.7] {
            let grid = planned(&surface, size / across).grid;
            for by in SHIFTS {
                let grid = shifted(&grid, by);
                for triangles in faces.iter().filter(|f| !f.is_empty()) {
                    let (area, first) = moments(&surface, triangles, grid.origin);
                    for (per, whole) in [(Per::Total, 1.0), (Per::Area, area)] {
                        let triangles = triangles.clone();
                        let output = FaceCondition::Output {
                            triangles: triangles.clone(),
                            direction: force,
                        };
                        let push = FaceCondition::Force {
                            triangles,
                            force,
                            per,
                            aim: None,
                        };
                        let conditions = [fixed(&[0], [true; 3]), turning(&push), push, output];
                        let Placed { inside, problem, .. } = placed(&surface, &grid, &conditions);
                        check_turning(&problem, force);
                        // The weights of an output are the loads of a force of the same size.
                        if per == Per::Total {
                            assert!(problem.output == problem.load);
                        }
                        let carried = carried(&grid, &inside);
                        let mut sum = [0.0; 3];
                        let mut arm = [[0.0; 3]; 3];
                        for (n, f) in problem.load.as_chunks::<3>().0.iter().enumerate() {
                            assert!(carried[n] || *f == [0.0; 3], "node {n} hangs in the air");
                            let at = position(&grid, n);
                            for c in 0..3 {
                                sum[c] += f[c];
                                (0..3).for_each(|d| arm[d][c] += (at[d] - grid.origin[d]) * f[c]);
                            }
                        }
                        for c in 0..3 {
                            close(sum[c], force[c] * whole, 1e-12);
                            for d in 0..3 {
                                let exact = first[d] / area * force[c] * whole;
                                let error = (arm[d][c] - exact).abs() / (size * force[c].abs() * whole);
                                assert!(error < 1e-12, "moment off by {error:e}");
                            }
                        }
                    }
                }
            }
        }
    }
}

fn full(spring: &FaceSpring) -> [[f64; 8]; 8] {
    let mut matrix = [[0.0; 8]; 8];
    let mut entries = spring.shape.iter();
    for i in 0..8 {
        for j in i..8 {
            matrix[i][j] = *entries.next().unwrap();
            matrix[j][i] = matrix[i][j];
        }
    }
    matrix
}

/// ∫ 1, x, y, z times 1, x, y, z over the triangles, seen from `from`.
fn products(surface: &Surface, triangles: &[u32], from: [f64; 3]) -> [[f64; 4]; 4] {
    let mut sum = [[0.0; 4]; 4];
    for t in triangles {
        let corners = surface.triangles[*t as usize].map(|p| {
            let p = surface.points[p as usize];
            [1.0, p[0] - from[0], p[1] - from[1], p[2] - from[2]]
        });
        let (area, _) = moments(surface, &[*t], from);
        for (i, row) in sum.iter_mut().enumerate() {
            for (j, sum) in row.iter_mut().enumerate() {
                let each: f64 = corners.iter().map(|c| c[i] * c[j]).sum();
                let all = |k: usize| corners.iter().map(|c| c[k]).sum::<f64>();
                *sum += area / 12.0 * (each + all(i) * all(j));
            }
        }
    }
    sum
}

/// Shifted by 1 and turned about each axis, a body is moved by 1, x, y or z along each direction. The force the springs
/// then need and its moment are the integrals of the products of these four.
#[test]
fn springs_over_a_face_answer_a_rigid_movement_exactly() {
    let mut parts = PARTS.map(part).to_vec();
    parts.push(surface(&tube(48)));
    // Shifted by so little that its side lies in cells without a share.
    parts.push(surface(&cuboid([0.0; 3], [4.0; 3], 1)));
    let mut random = Random(3);
    for surface in parts {
        let size = extent(&surface);
        for triangles in [facing(&surface, None, 1.0), facing(&surface, Some(2), 1.0)] {
            if triangles.is_empty() {
                continue;
            }
            for across in [4.0, 23.7] {
                let grid = planned(&surface, size / across).grid;
                for by in SHIFTS.into_iter().chain([[1e-8; 3], [-1e-8; 3]]) {
                    let grid = shifted(&grid, by);
                    let fixed = FaceCondition::Fixed {
                        triangles: triangles.clone(),
                        components: [true, false, true],
                    };
                    let Placed { inside, problem, .. } = placed(&surface, &grid, &[fixed]);
                    assert!(problem.springs.is_empty() && problem.fixed.iter().all(|f| !f));
                    let springs = &problem.face_springs;
                    assert!(springs.is_sorted_by(|a, b| a.cell < b.cell));
                    let exact = products(&surface, &triangles, grid.origin);
                    let mut found = [[0.0; 4]; 4];
                    for spring in springs {
                        assert_eq!(spring.stiffness, [f64::INFINITY, 0.0, f64::INFINITY]);
                        assert!(inside[spring.cell].iter().any(|s| *s > 0.0));
                        let matrix = full(spring);
                        let [x, y, _] = grid.cells;
                        let at = [spring.cell % x, spring.cell / x % y, spring.cell / x / y];
                        let moved: [[f64; 4]; 8] = std::array::from_fn(|corner| {
                            let p = [0, 1, 2].map(|d| (at[d] + (corner >> d & 1)) as f64 * grid.size[d]);
                            [1.0, p[0], p[1], p[2]]
                        });
                        for (i, row) in matrix.iter().enumerate() {
                            for (j, entry) in row.iter().enumerate() {
                                for (a, found) in found.iter_mut().enumerate() {
                                    (0..4).for_each(|b| found[b] += moved[i][a] * entry * moved[j][b]);
                                }
                            }
                        }
                        // No movement of the corners sets energy free.
                        let largest = (0..8).fold(0.0, |m: f64, i| m.max(matrix[i][i]));
                        for _ in 0..5 {
                            let u = [0; 8].map(|_: i32| random.below(2001) as f64 / 1000.0 - 1.0);
                            let energy: f64 = (0..64).map(|n| u[n / 8] * matrix[n / 8][n % 8] * u[n % 8]).sum();
                            assert!(energy >= -1e-13 * largest, "{energy} beside {largest}");
                        }
                    }
                    let area = exact[0][0];
                    for (a, row) in found.iter().enumerate() {
                        for (b, found) in row.iter().enumerate() {
                            let long = size.powi(i32::from(a > 0) + i32::from(b > 0));
                            let error = (found - exact[a][b]).abs() / (area * long);
                            assert!(error < 1e-12, "{a} {b}: {found} is not {}", exact[a][b]);
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn springs_keep_their_total_stiffness() {
    let surface = surface(&tube(48));
    let triangles = facing(&surface, None, 1.0);
    let (area, _) = moments(&surface, &triangles, [0.0; 3]);
    let stiffness = [5.0, 0.0, 2.0];
    for cell in [2.0, 0.37] {
        let grid = planned(&surface, cell).grid;
        for (per, whole) in [(Per::Total, 1.0), (Per::Area, area)] {
            let spring = FaceCondition::Spring {
                triangles: triangles.clone(),
                stiffness,
                per,
            };
            // Two conditions on the same cells stay two springs.
            let springs = placed(&surface, &grid, &[spring.clone(), spring]).problem.face_springs;
            let (first, second) = springs.split_at(springs.len() / 2);
            assert_eq!(first, second);
            for c in 0..3 {
                let sum: f64 = first
                    .iter()
                    .map(|s| s.stiffness[c] * full(s).as_flattened().iter().sum::<f64>())
                    .sum();
                close(sum, stiffness[c] * whole, 1e-12);
            }
        }
    }
}

#[test]
fn a_face_between_cells_belongs_to_the_cells_behind_it() {
    let block = surface(&cuboid([0.0; 3], [4.0; 3], 1));
    let grid = Grid {
        cells: [8; 3],
        size: [1.0; 3],
        origin: [0.0; 3],
    };
    let all: Vec<u32> = (0..12).collect();
    let springs = placed(&block, &grid, &[fixed(&all, [true; 3])]).problem.face_springs;
    // All cells of the block but the 2 × 2 × 2 within.
    assert_eq!(springs.len(), 56);
    // Seen from another cell, a shape function would be negative.
    assert!(springs.iter().all(|s| s.shape.iter().all(|x| *x > -1e-15)));
}

/// The supports for the triangles of the first and of the second body.
type Supports<'a> = &'a dyn Fn(&[u32], &[u32]) -> Vec<FaceCondition>;

/// A block of 4 × 4 × 4 at the origin and a second body, in cells of 1. The force acts on the second one.
fn beside(second: Vec<Triangle>, supports: Supports<'_>) -> (Surface, Grid, Vec<u32>, Result<Placed, JobError>) {
    let both = bodies(&[(cuboid([0.0; 3], [4.0; 3], 1), false), (second, false)]);
    let grid = Grid {
        cells: [8; 3],
        size: [1.0; 3],
        origin: [0.0; 3],
    };
    let (first, second): (Vec<u32>, Vec<u32>) = (0..both.triangles.len() as u32).partition(|t| *t < 12);
    let mut conditions = supports(&first, &second);
    conditions.push(FaceCondition::Force {
        triangles: second.clone(),
        force: [3.0, -7.0, 11.0],
        per: Per::Total,
        aim: None,
    });
    let placed = with(|cx| place(&both, &grid, STEEL, &conditions, None, cx));
    (both, grid, second, placed)
}

fn fixed(triangles: &[u32], components: [bool; 3]) -> FaceCondition {
    FaceCondition::Fixed {
        triangles: triangles.to_vec(),
        components,
    }
}

#[test]
fn a_force_on_a_crumb_goes_to_the_held_part_beside_it() {
    // In one cell at the corner of the block, also nearly a whole one, and in two cells beside its edge.
    for crumb in [
        cuboid([4.1, 4.1, 4.1], [0.3; 3], 1),
        cuboid([4.0, 4.0, 4.0], [0.95; 3], 1),
        cuboid([2.6, 4.1, 4.1], [0.8, 0.3, 0.3], 1),
    ] {
        let (surface, grid, second, placed) = beside(crumb, &|first, _| vec![fixed(first, [true; 3])]);
        let load = placed.unwrap().problem.load;
        let (area, first) = moments(&surface, &second, [0.0; 3]);
        let mut sum = [0.0; 3];
        let mut arm = [[0.0; 3]; 3];
        for (n, f) in load.as_chunks::<3>().0.iter().enumerate() {
            let at = position(&grid, n);
            assert!(
                *f == [0.0; 3] || at[0] >= 2.0 && at[1] >= 3.0 && at[2] >= 3.0 && at.iter().all(|x| *x <= 4.0),
                "{at:?} is not of the nearest cells of the block"
            );
            for c in 0..3 {
                sum[c] += f[c];
                (0..3).for_each(|d| arm[d][c] += at[d] * f[c]);
            }
        }
        for (c, force) in [3.0, -7.0, 11.0].into_iter().enumerate() {
            close(sum[c], force, 1e-12);
            (0..3).for_each(|d| close(arm[d][c], first[d] / area * force, 1e-12));
        }
    }
}

fn turning(force: &FaceCondition) -> FaceCondition {
    let mut turning = force.clone();
    if let FaceCondition::Force { aim, .. } = &mut turning {
        *aim = Some(Aim::Any);
    }
    turning
}

/// The only force of uncertain direction lies on the nodes like the only fixed one.
fn check_turning(problem: &Problem, force: [f64; 3]) {
    let [turning] = &problem.turning[..] else {
        panic!("{} forces", problem.turning.len())
    };
    assert_eq!((turning.force, turning.aim), (force, Aim::Any));
    let largest = problem.load.iter().fold(0.0, |most: f64, f| most.max(f.abs()));
    for (spread, load) in turning.spread.iter().zip(problem.load.as_chunks::<3>().0) {
        (0..3).for_each(|c| assert!((spread * force[c] - load[c]).abs() < 1e-12 * largest));
    }
}

#[test]
fn a_crumb_does_not_change_where_the_force_on_another_goes() {
    // Along two edges of the block and through three layers of cells, so the cells of one come between those of the other.
    let crumb = |x| cuboid([x, 4.1, 0.1], [0.3, 0.3, 2.8], 1);
    let load = |crumbs: Vec<Triangle>| {
        let both = bodies(&[(cuboid([1.0, 0.0, 0.0], [4.0; 3], 1), false), (crumbs, false)]);
        let (first, second): (Vec<u32>, Vec<u32>) = (0..both.triangles.len() as u32).partition(|t| *t < 12);
        let grid = Grid {
            cells: [8; 3],
            size: [1.0; 3],
            origin: [0.0; 3],
        };
        let force = FaceCondition::Force {
            triangles: second,
            force: [1.0, 2.0, 3.0],
            per: Per::Area,
            aim: None,
        };
        let found = placed(&both, &grid, &[fixed(&first, [true; 3]), turning(&force), force]).problem;
        check_turning(&found, [1.0, 2.0, 3.0]);
        found.load
    };
    let [one, other] = [0.6, 5.1].map(|x| load(crumb(x)));
    let together = load([crumb(0.6), crumb(5.1)].concat());
    for ((a, b), sum) in one.iter().zip(&other).zip(&together) {
        assert!((a + b - sum).abs() <= 1e-12, "{a} + {b} is not {sum}");
    }
}

#[test]
fn a_force_needs_a_body_that_is_held() {
    let refusal = |second: &[Triangle], supports: Supports<'_>, text: &str| {
        let message = refused(beside(second.to_vec(), supports).3);
        assert!(message.contains(text), "{message:?} does not contain {text:?}");
    };
    // Along an edge of the block, and away from it: neither is a crumb.
    let at_edge = cuboid([4.0, 4.0, 0.0], [1.5; 3], 1);
    let away = cuboid([5.5, 5.5, 5.5], [1.5; 3], 1);
    // Less than a cell, but nothing touches it.
    let lost = cuboid([6.2, 6.2, 6.2], [0.5; 3], 1);
    // Touches the corner of the block, but is a little more than a cell.
    let large = cuboid([4.0; 3], [1.05; 3], 1);
    for body in [&at_edge, &away, &lost, &large] {
        refusal(
            body,
            &|first, _| vec![fixed(first, [true; 3])],
            "condition 2 (force) acts on a body",
        );
    }
    refusal(&away, &|_, _| vec![], "in the x direction");
    let in_x = |first: &[u32], second: &[u32]| vec![fixed(first, [true; 3]), fixed(&second[..2], [true, false, false])];
    refusal(
        &away,
        &in_x,
        "condition 3 (force) acts on a body that nothing holds in the y direction",
    );
    let soft = |stiffness| {
        move |first: &[u32], second: &[u32]| {
            let spring = FaceCondition::Spring {
                triangles: second[..2].to_vec(),
                stiffness,
                per: Per::Total,
            };
            vec![fixed(first, [true; 3]), spring]
        }
    };
    refusal(&away, &soft([1.0, 1.0, 0.0]), "in the z direction");
    beside(away.clone(), &soft([1.0; 3])).3.unwrap();
    beside(at_edge, &|first, second| {
        vec![fixed(first, [true; 3]), fixed(&second[..2], [true; 3])]
    })
    .3
    .unwrap();
}

#[test]
fn rounding_in_a_file_does_not_hold_a_loose_body() {
    // The second body touches the first one along an edge. Single precision puts slivers of each into the cells of the other.
    for scale in [0.1, 0.3, 0.7, 1.0, 2.54] {
        for offset in [0.0, 0.1, 1.7, 33.3, 100.0] {
            let block = |at: [f64; 3], size| cuboid(at.map(|x| scale * x + offset), [scale * size; 3], 1);
            let file = binary(&[block([0.0; 3], 4.0), block([4.0, 4.0, 0.0], 2.0)].concat());
            let both = open("", &file).unwrap().surface;
            let (first, second): (Vec<u32>, Vec<u32>) = (0..24).partition(|t| *t < 12);
            let force = FaceCondition::Force {
                triangles: second.clone(),
                force: [3.0, -7.0, 11.0],
                per: Per::Total,
                aim: None,
            };
            let side: Vec<u32> = facing(&both, Some(0), 1.0).into_iter().filter(|t| *t < 12).collect();
            let exact = Grid {
                cells: [8; 3],
                size: [scale; 3],
                origin: [offset - scale; 3],
            };
            for grid in [planned(&both, scale).grid, exact] {
                for held in [&side, &first] {
                    let conditions = [fixed(held, [true; 3]), force.clone()];
                    let message = refused(with(|cx| place(&both, &grid, STEEL, &conditions, None, cx)));
                    assert!(message.contains("acts on a body that nothing holds"), "{message}");
                }
                let both_held = fixed(&[side[0], second[0]], [true; 3]);
                placed(&both, &grid, &[both_held, force.clone()]);
            }
        }
    }
}

#[test]
fn a_force_that_only_pulls_at_supports_is_refused() {
    let block = surface(&cuboid([0.0; 3], [4.0; 3], 1));
    let grid = planned(&block, 1.0).grid;
    let left = facing(&block, Some(0), -1.0);
    let force = |triangles: &[u32], force| FaceCondition::Force {
        triangles: triangles.to_vec(),
        force,
        per: Per::Total,
        aim: None,
    };
    let try_with = |conditions: &[FaceCondition]| with(|cx| place(&block, &grid, STEEL, conditions, None, cx));
    let all = facing(&block, Some(0), 1.0);
    let hold = [fixed(&left, [true, false, false]), fixed(&all, [false, true, true])];
    let with_forces = |forces: &[FaceCondition]| try_with(&[&hold[..], forces].concat());
    // Held in x by the first support only.
    let useless = force(&left, [5.0, 0.0, 0.0]);
    let output = |direction| FaceCondition::Output {
        triangles: left.clone(),
        direction,
    };
    let push = force(&left, [0.0, 0.0, 1.0]);
    assert!(refused(with_forces(&[push.clone(), output([-1.0, 0.0, 0.0])])).contains("it cannot move"));
    with_forces(&[push, output([0.0, 1.0, 0.0])]).unwrap();
    assert!(refused(with_forces(std::slice::from_ref(&useless))).contains("held in their direction"));
    // Unless it can turn out of that direction.
    let turning = |aim| {
        let mut turning = useless.clone();
        if let FaceCondition::Force { aim: a, .. } = &mut turning {
            *a = Some(aim);
        }
        turning
    };
    with_forces(&[turning(Aim::Any)]).unwrap();
    with_forces(&[turning(Aim::Around { normal: 1, angle: 5.0 })]).unwrap();
    let all_but_y = [
        fixed(&left, [false, false, true]),
        turning(Aim::Around { normal: 1, angle: 5.0 }),
    ];
    assert!(refused(with_forces(&all_but_y)).contains("held in their direction"));
    // Also when another support holds the same face in another direction.
    let twice = [&hold[..], &[fixed(&left, [false, true, false]), useless.clone()]].concat();
    assert!(refused(try_with(&twice)).contains("held in their direction"));
    with_forces(&[force(&left, [5.0, 1.0, 0.0])]).unwrap();
    with_forces(&[useless.clone(), force(&all, [5.0, 0.0, 0.0])]).unwrap();
    // A triangle without area does not count, though nothing holds it.
    let mut flat = cuboid([0.0; 3], [4.0; 3], 1);
    let [a, b, c] = flat[0];
    let half = [0, 1, 2].map(|d| 0.5 * (a[d] + b[d]));
    flat[0] = [a, half, c];
    flat.extend([[half, b, c], [a, b, half]]);
    let flat = surface(&flat);
    let conditions = [fixed(&[0, 12], [true; 3]), force(&[0, 12, 13], [5.0, 0.0, 0.0])];
    let message = refused(with(|cx| place(&flat, &grid, STEEL, &conditions, None, cx)));
    assert!(message.contains("held in their direction"), "{message}");
    // One of its triangles is free.
    with_forces(&[force(&[left[0], left[1], all[0]], [5.0, 0.0, 0.0])]).unwrap();
}

fn zone(triangles: &[u32], depth: f64, zone: Zone) -> FaceCondition {
    FaceCondition::Zone {
        triangles: triangles.to_vec(),
        depth,
        straight: false,
        zone,
    }
}

fn inside(from: [f64; 3], radius: f64) -> FaceCondition {
    let to = from.map(|x| x + 1.0);
    FaceCondition::ZoneIn {
        body: Body::Cylinder { from, to, radius },
        zone: Zone::Void,
    }
}

#[test]
fn a_zone_reaches_as_deep_as_it_says() {
    // Depth 1 behind the curved face of the tube: a ring from 3.5 to 4.5, and one from 2.5 to 3.5 for the inner face.
    let round = surface(&tube(192));
    let outer: Vec<u32> = facing(&round, None, 1.0)
        .into_iter()
        .filter(|t| {
            let [x, _, z] = round.points[round.triangles[*t as usize][0] as usize];
            (x - 5.0).hypot(z - 5.0) > 3.0
        })
        .collect();
    let ring = std::f64::consts::PI * (4.5f64.powi(2) - 3.5f64.powi(2)) * 30.0;
    for (cell, precision) in [(0.5, 0.1), (0.25, 0.04), (0.125, 0.015)] {
        let grid = planned(&round, cell).grid;
        let Placed { inside, problem, .. } = placed(&round, &grid, &[zone(&outer, 1.0, Zone::Solid)]);
        let of_zone: Vec<[f32; 8]> = inside
            .iter()
            .zip(&problem.zones)
            .map(|(s, z)| if *z == Zone::Solid { *s } else { [0.0; 8] })
            .collect();
        close(filled(&grid, &of_zone), ring, precision);
        assert!(
            inside
                .iter()
                .zip(&problem.zones)
                .all(|(s, z)| *z == Zone::Free || s.iter().any(|s| *s > 0.0))
        );
    }

    let block = surface(&cuboid([0.0; 3], [6.0, 4.0, 5.0], 2));
    let grid = planned(&block, 1.0).grid;
    let bottom = facing(&block, Some(2), -1.0);
    let left = facing(&block, Some(0), -1.0);
    let zones = placed(
        &block,
        &grid,
        &[zone(&bottom, 1.5, Zone::Solid), zone(&left, 0.7, Zone::Void)],
    )
    .problem
    .zones;
    for (c, found) in zones.iter().enumerate() {
        let expected = match (c % 6, c / 24) {
            (0, _) => Zone::Void,
            (_, 0 | 1) => Zone::Solid,
            _ => Zone::Free,
        };
        assert_eq!(*found, expected, "cell {c}");
    }
}

#[test]
fn a_zone_in_a_body_needs_no_faces() {
    // The same in millimeters, meters and inches, and closer to the volume of the body on finer cells.
    for length in [1.0, 1e-3, 1.0 / 25.4] {
        let block = surface(&cuboid([0.0; 3], [12.0, 8.0, 6.0].map(|x| x * length), 1));
        let at = |p: [f64; 3]| p.map(|x| x * length);
        let bodies = [
            (
                Body::Box {
                    min: at([2.0, 1.0, -3.0]),
                    max: at([5.0, 3.0, 4.0]),
                },
                3.0 * 2.0 * 4.0,
            ),
            (
                Body::Cylinder {
                    from: at([6.0, 4.0, 2.0]),
                    to: at([6.0, 4.0, 9.0]),
                    radius: 3.0 * length,
                },
                PI * 9.0 * 4.0,
            ),
            (
                Body::Cylinder {
                    from: at([3.0, 2.0, 3.0]),
                    to: at([9.0, 6.0, 3.0]),
                    radius: 1.5 * length,
                },
                PI * 2.25 * 52f64.sqrt(),
            ),
        ];
        for (body, volume) in bodies {
            for (cell, precision) in [(0.5, 0.05), (0.125, 0.01)] {
                let grid = planned(&block, cell * length).grid;
                let free = FaceCondition::ZoneIn { body, zone: Zone::Void };
                let zones = placed(&block, &grid, &[free]).problem.zones;
                let count = zones.iter().filter(|z| **z == Zone::Void).count();
                close(count as f64 * cell.powi(3), volume, precision);
            }
        }
    }
    // The last zone on a cell counts, whatever its kind.
    let block = surface(&cuboid([0.0; 3], [4.0; 3], 1));
    let grid = planned(&block, 1.0).grid;
    let all: Vec<u32> = (0..12).collect();
    let half = FaceCondition::ZoneIn {
        body: Body::Box {
            min: [0.0; 3],
            max: [2.0, 4.0, 4.0],
        },
        zone: Zone::Void,
    };
    for (order, void) in [
        ([zone(&all, 9.0, Zone::Solid), half.clone()], 32),
        ([half, zone(&all, 9.0, Zone::Solid)], 0),
    ] {
        let zones = placed(&block, &grid, &order).problem.zones;
        assert_eq!(zones.iter().filter(|z| **z == Zone::Void).count(), void);
    }
}

#[test]
fn a_force_acts_beside_a_void_zone_only() {
    let block = surface(&cuboid([0.0; 3], [8.0, 4.0, 4.0], 1));
    let (top, bottom) = (facing(&block, Some(2), 1.0), facing(&block, Some(2), -1.0));
    let hollow = |max: f64| FaceCondition::ZoneIn {
        body: Body::Box {
            min: [0.0, 0.0, 3.0],
            max: [max, 4.0, 4.0],
        },
        zone: Zone::Void,
    };
    for cell in [1.0, 0.5] {
        let grid = planned(&block, cell).grid;
        let nodes = grid.cells.map(|c| c + 1);
        for (per, whole, left) in [(Per::Total, 7.0, 7.0), (Per::Area, 7.0 * 32.0, 7.0 * 12.0)] {
            let force = FaceCondition::Force {
                triangles: top.clone(),
                force: [0.0, 0.0, 7.0],
                per,
                aim: None,
            };
            // Wherever the zone stands in the list
            for (zone, expected, from) in [(None, whole, 0.0), (Some(hollow(5.0)), left, 5.0)] {
                let conditions: Vec<_> = [fixed(&bottom, [true; 3]), force.clone()]
                    .into_iter()
                    .chain(zone)
                    .collect();
                let load = placed(&block, &grid, &conditions).problem.load;
                close(load.iter().sum(), expected, 1e-9);
                let first = (0..load.len() / 3)
                    .filter(|n| load[3 * n + 2] != 0.0)
                    .map(|n| n % nodes[0])
                    .min();
                assert_eq!(first, Some((from / cell) as usize));
            }
        }
        // The image of the zone empties the other end too.
        let force = FaceCondition::Force {
            triangles: top.clone(),
            force: [0.0, 0.0, 7.0],
            per: Per::Total,
            aim: None,
        };
        let mirror = Symmetry::new(&[Turn::mirror(0)], [true, false, false]);
        let conditions = [fixed(&bottom, [true; 3]), force, hollow(2.0)];
        let load = with(|cx| place(&block, &grid, STEEL, &conditions, Some(&mirror), cx))
            .unwrap()
            .problem
            .load;
        close(load.iter().sum(), 7.0, 1e-9);
        for (n, _) in load.iter().enumerate().filter(|(_, f)| **f != 0.0) {
            let x = (n / 3 % nodes[0]) as f64 * cell;
            assert!((2.0..=6.0).contains(&x), "{x}");
        }
        let up = FaceCondition::Force {
            triangles: top.clone(),
            force: [0.0, 0.0, 1.0],
            per: Per::Total,
            aim: None,
        };
        let conditions = [fixed(&bottom, [true; 3]), up, hollow(8.0)];
        let message = refused(with(|cx| place(&block, &grid, STEEL, &conditions, None, cx)));
        assert!(
            message.contains("condition 2 (force) acts only on faces in a void zone"),
            "{message}"
        );
    }
}

#[test]
fn a_corner_of_a_zone_is_round() {
    // One square in the middle of each side: the zone is the set of cells around it, not behind it only.
    let block = surface(&cuboid([0.0; 3], [9.0; 3], 3));
    let grid = planned(&block, 0.5).grid;
    for (axis, sign) in [(0, 1.0), (0, -1.0), (1, 1.0), (1, -1.0), (2, 1.0), (2, -1.0)] {
        let across = [(axis + 1) % 3, (axis + 2) % 3];
        let middle: Vec<u32> = facing(&block, Some(axis), sign)
            .into_iter()
            .filter(|t| {
                let points = block.triangles[*t as usize].map(|p| block.points[p as usize]);
                points
                    .iter()
                    .all(|p| across.iter().all(|d| (2.9..6.1).contains(&p[*d])))
            })
            .collect();
        assert_eq!(middle.len(), 2);
        let zones = placed(&block, &grid, &[zone(&middle, 2.6, Zone::Solid)]).problem.zones;
        for (c, found) in zones.iter().enumerate() {
            let at = [c % 18, c / 18 % 18, c / 324].map(|i| 0.5 * i as f64 + 0.25);
            let out = across.map(|d| (3.0 - at[d]).max(at[d] - 6.0).max(0.0));
            let deep = if sign > 0.0 { 9.0 - at[axis] } else { at[axis] };
            let far = (out[0].powi(2) + out[1].powi(2) + deep.powi(2)).sqrt();
            assert_eq!(*found == Zone::Solid, far <= 2.6, "{at:?}: {far}");
        }
    }
}

fn conditions(surface: &Surface, length: f64, force: f64) -> Vec<FaceCondition> {
    let on = |axis| facing(surface, axis, 1.0);
    vec![
        FaceCondition::Fixed {
            triangles: on(Some(0)),
            components: [true; 3],
        },
        FaceCondition::Force {
            triangles: on(None),
            force: [force, 0.0, -force],
            per: Per::Total,
            aim: None,
        },
        FaceCondition::Force {
            triangles: on(Some(2)),
            force: [0.0, force / length / length, 0.0],
            per: Per::Area,
            aim: None,
        },
        FaceCondition::Spring {
            triangles: on(Some(1)),
            stiffness: [force / length; 3],
            per: Per::Total,
        },
        FaceCondition::Output {
            triangles: on(Some(2)),
            direction: [0.0, 1.0, 0.0],
        },
        zone(&on(None), 4.03 * length, Zone::Solid),
    ]
}

#[test]
fn units_scale_only_what_has_a_unit() {
    let original = part("geometry/bracket.stl");
    let one = planned(&original, 2.9);
    let before = placed(&original, &one.grid, &conditions(&original, 1.0, 1.0));
    for (length, force) in [(1e3, 1.0), (1e-3, 1e6), (25.4, 1.0)] {
        let mut surface = original.clone();
        surface.points.iter_mut().flatten().for_each(|x| *x *= length);
        let plan = planned(&surface, 2.9 * length);
        assert_eq!(
            (plan.grid.cells, plan.cells, &plan.thin),
            (one.grid.cells, one.cells, &one.thin)
        );
        let after = placed(&surface, &plan.grid, &conditions(&surface, length, force));
        assert!(
            before
                .inside
                .iter()
                .flatten()
                .zip(after.inside.iter().flatten())
                .all(|(a, b)| (a - b).abs() < 3e-6)
        );
        assert_eq!(before.problem.zones, after.problem.zones);
        let same = |a: &[f64], b: &[f64], by: f64| {
            let most = a.iter().fold(0.0, |m: f64, x| m.max(x.abs()));
            assert!(most > 0.0 && a.len() == b.len());
            a.iter()
                .zip(b)
                .for_each(|(a, b)| assert!((a * by - b).abs() < 1e-9 * most * by, "{a} {b}"));
        };
        same(&before.problem.load, &after.problem.load, force);
        same(&before.problem.output, &after.problem.output, 1.0);
        let (a, b) = (&before.problem.face_springs, &after.problem.face_springs);
        assert_eq!(a.len(), b.len());
        for (a, b) in a.iter().zip(b) {
            assert_eq!(a.cell, b.cell);
            same(&a.shape, &b.shape, length * length);
            if a.stiffness[0].is_infinite() {
                assert_eq!(a.stiffness, b.stiffness);
            } else {
                same(&a.stiffness, &b.stiffness, force / length.powi(3));
            }
        }
    }
}

fn bits(placed: &Placed) -> (Vec<u32>, Vec<u64>, Vec<usize>, Vec<Zone>) {
    let p = &placed.problem;
    (
        placed.inside.iter().flatten().map(|x| x.to_bits()).collect(),
        p.load
            .iter()
            .chain(p.face_springs.iter().flat_map(|s| s.shape.iter().chain(&s.stiffness)))
            .map(|x| x.to_bits())
            .collect(),
        p.face_springs.iter().map(|s| s.cell).collect(),
        p.zones.clone(),
    )
}

#[test]
fn threads_and_the_order_of_triangles_change_nothing() {
    let original = part("geometry/bracket.stl");
    let first = planned(&original, 1.7);
    let expected = bits(&placed(&original, &first.grid, &conditions(&original, 1.0, 1.0)));
    for threads in [2, 5] {
        let (pool, cancel) = (NativePool::new(threads).unwrap(), CancelWord::new());
        let cx = Context {
            pool: &pool,
            cancel: &cancel,
            id: 1,
        };
        assert_eq!(plan(&original, 1.7, &[], false, &cx).unwrap(), first);
        let found = place(
            &original,
            &first.grid,
            STEEL,
            &conditions(&original, 1.0, 1.0),
            None,
            &cx,
        )
        .unwrap();
        assert!(bits(&found) == expected);
    }

    let mut random = Random(7);
    let mut order: Vec<usize> = (0..original.triangles.len()).collect();
    random.shuffle(&mut order);
    let mut mixed = original.clone();
    for (new, old) in order.iter().enumerate() {
        mixed.triangles[new] = original.triangles[*old];
        mixed.triangles[new].rotate_left(new % 3);
    }
    let mut again = conditions(&mixed, 1.0, 1.0);
    if let FaceCondition::Force { triangles, .. } = &mut again[1] {
        random.shuffle(triangles);
        // Named twice, meant once.
        triangles.push(triangles[0]);
    }
    let plan = planned(&mixed, 1.7);
    let mut thin: Vec<u32> = plan.thin.iter().map(|t| order[*t as usize] as u32).collect();
    thin.sort_unstable();
    assert_eq!((plan.grid, plan.cells, thin), (first.grid, first.cells, first.thin));
    assert!(bits(&placed(&mixed, &plan.grid, &again)) == expected);
}

#[test]
fn thin_walls_are_found() {
    for (n, cell) in [(1, 1.0), (7, 1.0), (30, 1.0)] {
        let thin = |thickness: f64| {
            let plate = surface(&cuboid([0.0; 3], [40.0, thickness, 25.0], n));
            let found = planned(&plate, cell).thin;
            let mut faces = facing(&plate, Some(1), 1.0);
            faces.extend(facing(&plate, Some(1), -1.0));
            faces.sort_unstable();
            (found, faces)
        };
        let (found, faces) = thin(2.0);
        assert_eq!(found, faces);
        assert_eq!(thin(2.9).0.len(), faces.len());
        assert!(thin(3.0).0.is_empty() && thin(4.0).0.is_empty());
    }
    // The wall of the tube is 2 thick, a cylinder of 9 is not thin, and neither is what lies between two bodies.
    let round = surface(&tube(48));
    assert_eq!(planned(&round, 1.0).thin.len(), facing(&round, None, 1.0).len());
    assert!(planned(&round, 0.6).thin.is_empty());
    assert!(planned(&surface(&cylinder(4.5, 9.0, 48)), 1.0).thin.is_empty());
    let pair = [cuboid([0.0; 3], [5.0; 3], 1), cuboid([0.0, 0.0, 6.0], [5.0; 3], 1)].concat();
    assert!(planned(&surface(&pair), 1.0).thin.is_empty());
    // The wall of this tube is three cells thick, its flat triangles make it a little thinner or thicker from place to place.
    // In any unit.
    for unit in [1.0, 1e-3] {
        let mut tube = surface(&tube(48));
        tube.points.iter_mut().flatten().for_each(|x| *x *= unit);
        let marked = planned(&tube, 2.0 / 3.0 * unit).thin;
        let outside = |p: &u32| {
            let [x, _, z] = tube.points[*p as usize].map(|x| x / unit);
            ((x - 5.0).hypot(z - 5.0) - 4.5).abs() < 0.01
        };
        let outside: Vec<u32> = (0..tube.triangles.len() as u32)
            .filter(|t| tube.triangles[*t as usize].iter().all(outside))
            .collect();
        let missing = outside.iter().filter(|t| !marked.contains(t)).count();
        assert!(outside.len() > 100 && missing == 0, "{missing} of {}", outside.len());
    }
    // The line from the middle of the upper triangle meets the point where the three lower ones join.
    let (a, b, c) = ([0.0, 0.0], [3.0, 0.0], [0.0, 3.0]);
    let at = |p: [f64; 2], z: f64| [p[0], p[1], z];
    let mut wedge = vec![[at(a, 1.0), at(b, 1.0), at(c, 1.0)]];
    for (p, q) in [(a, b), (b, c), (c, a)] {
        wedge.push([at(q, 0.0), at(p, 0.0), [1.0, 1.0, 0.0]]);
        wedge.push([at(p, 0.0), at(q, 0.0), at(q, 1.0)]);
        wedge.push([at(p, 0.0), at(q, 1.0), at(p, 1.0)]);
    }
    let wedge = surface(&wedge);
    assert!(planned(&wedge, 1.0).thin.contains(&facing(&wedge, Some(2), 1.0)[0]));
    // A pocket under a large triangle: only a part of the plate is thin.
    let pocket = [
        cuboid([0.0; 3], [40.0, 40.0, 10.0], 1),
        turned(&cuboid([30.0, 4.0, 1.0], [6.0, 6.0, 7.0], 1)),
    ]
    .concat();
    let block = surface(&pocket);
    let thin = planned(&block, 1.0).thin;
    let below = |t: &u32| {
        block.triangles[*t as usize]
            .iter()
            .all(|p| block.points[*p as usize][2] == 0.0)
    };
    assert!(thin.iter().any(below), "{thin:?}");
}

#[test]
fn what_cannot_be_placed_is_refused_by_name() {
    let good = surface(&cuboid([0.0; 3], [2.0; 3], 1));
    let grid = planned(&good, 0.5).grid;
    let says = |surface: &Surface, conditions: &[FaceCondition], text: &str| {
        let message = refused(with(|cx| place(surface, &grid, STEEL, conditions, None, cx)));
        assert!(message.contains(text), "{message:?} does not contain {text:?}");
    };
    let change = |change: fn(&mut Surface)| {
        let mut surface = good.clone();
        change(&mut surface);
        surface
    };
    says(&change(|s| s.points[1][2] = f64::NAN), &[], "point 2 ");
    says(&change(|s| s.points[1][2] = 1e300), &[], "point 2 ");
    says(&change(|s| s.triangles[3][1] = 99), &[], "triangle 4 ");
    says(&change(|s| s.triangles[3][1] = u32::MAX), &[], "triangle 4 ");
    says(&change(|s| s.triangles.truncate(9)), &[], "not closed");
    says(&change(|s| s.triangles[0].swap(0, 1)), &[], "not closed");
    says(&change(|s| s.triangles.clear()), &[], "no triangles");
    says(
        &change(|s| s.points.iter_mut().for_each(|p| p[0] += 1.0)),
        &[],
        "beyond the grid",
    );
    says(
        &change(|s| s.points.iter_mut().for_each(|p| p[0] = 0.5)),
        &[],
        "no volume",
    );

    let fixed = |triangles: Vec<u32>, components| FaceCondition::Fixed { triangles, components };
    let force = |triangles: Vec<u32>, force| FaceCondition::Force {
        triangles,
        force,
        per: Per::Total,
        aim: None,
    };
    let spring = |stiffness| FaceCondition::Spring {
        triangles: vec![0],
        stiffness,
        per: Per::Area,
    };
    let output = |direction| FaceCondition::Output {
        triangles: vec![0],
        direction,
    };
    let first = || fixed(vec![0], [true; 3]);
    for (condition, name, why) in [
        (fixed(vec![], [true; 3]), "support", "no faces"),
        (fixed(vec![0], [false; 3]), "support", "no direction"),
        (force(vec![12], [1.0; 3]), "force", "no triangle 12"),
        (force(vec![0], [0.0, f64::NAN, 0.0]), "force", "not a number"),
        (output([0.0; 3]), "output", "needs a direction"),
        (output([f64::NAN, 1.0, 0.0]), "output", "needs a direction"),
        (spring([1.0, -1.0, 0.0]), "spring", "zero or more"),
        (spring([1.0, f64::INFINITY, 0.0]), "spring", "zero or more"),
        (zone(&[0], 0.0, Zone::Solid), "zone", "positive"),
        (zone(&[0], f64::NAN, Zone::Void), "zone", "positive"),
        (zone(&[0], 0.2, Zone::Void), "zone", "reaches nothing"),
        (inside([90.0; 3], 1.0), "zone", "reaches nothing"),
        (inside([0.0; 3], 0.0), "zone", "place and a size"),
        (inside([f64::NAN; 3], 1.0), "zone", "place and a size"),
    ] {
        says(&good, &[first(), condition.clone()], &format!("condition 2 ({name})"));
        says(&good, &[first(), condition], why);
    }
    // A triangle whose corners lie on a line, as a file may have it.
    let mut flat = good.clone();
    let [a, b, _] = flat.triangles[0];
    let (p, q) = (flat.points[a as usize], flat.points[b as usize]);
    flat.points.push([0, 1, 2].map(|d| 0.5 * (p[d] + q[d])));
    let middle = flat.points.len() as u32 - 1;
    flat.triangles.extend([[a, b, middle], [b, a, middle]]);
    says(&flat, &[force(vec![12], [1.0; 3])], "no area");
    placed(&flat, &grid, &[first()]);

    let cell = |cell| refused(with(|cx| plan(&good, cell, &[], false, cx)));
    for bad in [0.0, -1.0, f64::NAN, f64::INFINITY] {
        assert!(cell(bad).contains("positive"));
    }
    assert!(cell(1e-3).contains("larger cells") && cell(1e-300).contains("larger cells"));
    let open = change(|s| s.triangles.truncate(9));
    assert!(refused(with(|cx| plan(&open, 0.5, &[], false, cx))).contains("not closed"));
    assert_eq!(planned(&good, 100.0).grid.cells, [1; 3]);
    assert!(cell(1e30).contains("far larger than the part"));
}

#[test]
fn a_large_part_is_fast_and_a_cancel_faster() {
    let ball = surface(&sphere([0.0; 3], 50.0, 160));
    assert!(ball.triangles.len() > 100_000);
    let (pool, cancel) = (NativePool::new(8).unwrap(), CancelWord::new());
    let at = |id| Context {
        pool: &pool,
        cancel: &cancel,
        id,
    };
    let before = Instant::now();
    let plan = plan(&ball, 1.0, &[], false, &at(1)).unwrap();
    println!("plan: {:?}", before.elapsed());
    assert_eq!(plan.grid.cell_count(), 1_000_000);
    let all: Vec<u32> = (0..ball.triangles.len() as u32).collect();
    let conditions = [
        fixed(&[0], [true; 3]),
        FaceCondition::Force {
            triangles: all.clone(),
            force: [1.0; 3],
            per: Per::Area,
            aim: None,
        },
        FaceCondition::Fixed {
            triangles: all.clone(),
            components: [true, true, false],
        },
        zone(&all, 5.0, Zone::Solid),
    ];
    for (name, conditions) in [
        ("shares", &[][..]),
        ("with a force", &conditions[..2]),
        ("all", &conditions[..]),
    ] {
        let before = Instant::now();
        place(&ball, &plan.grid, STEEL, conditions, None, &at(1)).unwrap();
        println!("{name}: {:?}", before.elapsed());
    }
    for wait in [0, 30, 100, 200] {
        let slow = [zone(&all, 5.0, Zone::Solid), zone(&all, 30.0, Zone::Solid)];
        std::thread::scope(|s| {
            let job = s.spawn(|| {
                (
                    place(&ball, &plan.grid, STEEL, &slow, None, &at(2)).err(),
                    Instant::now(),
                )
            });
            std::thread::sleep(Duration::from_millis(wait));
            let asked = Instant::now();
            cancel.request(2);
            let (error, end) = job.join().unwrap();
            assert_eq!(error, Some(JobError::Cancelled), "after {wait} ms");
            assert!(end.saturating_duration_since(asked) < Duration::from_secs(1));
        });
        cancel.request(0);
    }
}

/// All of its cells lie in one layer, and its triangles are as large as it.
#[test]
fn a_flat_plate_is_cancelled_as_fast() {
    let plate = surface(&cuboid([0.0; 3], [2000.0, 1000.0, 1.0], 1));
    let force = [
        fixed(&[0], [true; 3]),
        FaceCondition::Force {
            triangles: (0..12).collect(),
            force: [1.0; 3],
            per: Per::Total,
            aim: None,
        },
    ];
    let grid = planned(&plate, 1.0).grid;
    let (pool, cancel) = (NativePool::new(4).unwrap(), CancelWord::new());
    let cx = Context {
        pool: &pool,
        cancel: &cancel,
        id: 2,
    };
    let before = Instant::now();
    place(&plate, &grid, STEEL, &force, None, &cx).unwrap();
    let whole = before.elapsed();
    // The shares come first, the force takes the second half.
    for part in [0.1, 0.5, 0.6] {
        cancel.request(0);
        std::thread::scope(|s| {
            let run = s.spawn(|| (place(&plate, &grid, STEEL, &force, None, &cx).err(), Instant::now()));
            std::thread::sleep(whole.mul_f64(part));
            let asked = Instant::now();
            cancel.request(2);
            let (error, end) = run.join().unwrap();
            assert_eq!(error, Some(JobError::Cancelled), "at {part}");
            let took = end.saturating_duration_since(asked);
            assert!(took < Duration::from_millis(250), "at {part} of {whole:?}: {took:?}");
        });
    }
}

/// Rows are computed in strips, and a side may lie between two of them.
#[test]
fn a_side_between_two_strips_counts_once() {
    let block = surface(&cuboid([0.0; 3], [4.0, 32.0, 4.0], 1));
    let grid = Grid {
        cells: [4, 70, 4],
        size: [1.0; 3],
        origin: [0.0; 3],
    };
    for origin in [0.0, -32.0] {
        let grid = Grid {
            origin: [0.0, origin, 0.0],
            ..grid
        };
        let inside = placed(&block, &grid, &[]).inside;
        assert_eq!(inside.iter().filter(|s| **s == [1.0; 8]).count(), 512);
        assert_eq!(filled(&grid, &inside), 512.0);
    }
}

#[test]
fn a_center_exactly_at_the_depth_belongs_to_the_zone() {
    let block = surface(&cuboid([0.0; 3], [0.9; 3], 1));
    let grid = planned(&block, 0.1).grid;
    let bottom = facing(&block, Some(2), -1.0);
    for layers in 1..9 {
        let depth = (layers as f64 - 0.5) / 10.0;
        let zones = placed(&block, &grid, &[zone(&bottom, depth, Zone::Solid)])
            .problem
            .zones;
        assert_eq!(zones.iter().filter(|z| **z == Zone::Solid).count(), 81 * layers);
    }
}

/// Pulled along x between flat faces that hold it along z: (1 - ν²) σ / E is the strain, also at the first node.
#[test]
fn a_single_layer_between_held_faces_does_not_move_along_z() {
    for (n, unit) in [(2, 1.0), (4, 1.0), (2, 1e-3)] {
        let size = [4.0, 2.0, 1.0].map(|x| x * unit);
        let surface = surface(&cuboid([0.0; 3], size, 1));
        let grid = |layers: usize| Grid {
            cells: [4 * n, 2 * n, layers],
            size: [unit / n as f64, unit / n as f64, unit / layers as f64],
            origin: [0.0; 3],
        };
        let side = |axis, sign| facing(&surface, Some(axis), sign);
        let sides = [side(0, -1.0), side(1, -1.0), [side(2, -1.0), side(2, 1.0)].concat()];
        let [mut x, y, z] = [0, 1, 2].map(|d| fixed(&sides[d], [d == 0, d == 1, d == 2]));
        let force = FaceCondition::Force {
            triangles: side(0, 1.0),
            force: [1.0, 0.0, 0.0],
            per: Per::Area,
            aim: None,
        };
        let all = [x.clone(), y.clone(), z, force.clone()];
        let held = placed(&surface, &grid(1), &all);
        assert!(held.problem.fixed.chunks(3).all(|held| held == [false, false, true]));
        assert!(
            held.problem
                .face_springs
                .iter()
                .all(|spring| spring.stiffness[2] == 0.0)
        );
        assert_eq!(held.problem.face_springs.len(), 6 * n);

        let parameters = Parameters {
            volume_fraction: 1.0,
            penalty: 3.0,
            epsilon: 1e-6,
            filter_radius: unit,
            move_limit: 0.1,
            beta_interval: 50,
            beta_max: 1.0,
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
        let (young, poisson) = (STEEL.young, STEEL.poisson);
        let mut job = Optimization::on_cut_grid(&grid(1), &held.inside, held.problem, parameters, None).unwrap();
        let solid = with(|cx| {
            job.step(cx).unwrap();
            job.solid(cx, 0.0, 0).unwrap().unwrap()
        });
        let u = solid.displacement.as_chunks::<3>().0;
        let strain = (u[4 * n][0] - u[0][0]) / (4.0 * unit);
        let exact = (1.0 - poisson * poisson) / young;
        assert!((strain / exact - 1.0).abs() < 1e-4, "{n} {unit}: {strain} {exact}");

        // Springs over the faces stay where something may move along z.
        let one_face = fixed(&side(2, 1.0), [false, false, true]);
        let spot = FaceCondition::Within {
            spot: Spot::Ball {
                center: [2.0 * unit, unit, unit],
                radius: 0.6 * unit,
            },
            condition: Box::new(one_face.clone()),
        };
        let below = fixed(&side(2, -1.0), [false, false, true]);
        if let FaceCondition::Fixed { components, .. } = &mut x {
            components[2] = true;
        }
        for (layers, more) in [
            (1, vec![one_face.clone()]),
            (1, vec![below.clone(), spot]),
            (2, vec![below, one_face]),
        ] {
            let conditions = [&[x.clone(), y.clone(), force.clone()], &more[..]].concat();
            let problem = placed(&surface, &grid(layers), &conditions).problem;
            assert!(!problem.fixed.contains(&true));
            assert!(problem.face_springs.iter().any(|spring| spring.stiffness[2] > 0.0));
        }
    }
}
