//! Hexahedra along the surface of a part: whether they fill it, keep its faces, and depend on neither its place nor its
//! unit.

mod support;

use std::f64::consts::PI;
use support::{Triangle, binary, fixture, open, patch, text};
use topo_core::job::{CancelWord, Context, JobError};
use topo_core::mesh::{Match, turns_of};
use topo_core::pool::{NativePool, Pool};
use topo_geom::place::{Allowed, Sampling, mesh_size, sampling_layer, symmetries, turns};
use topo_geom::{Fitted, Part, body_fitted, flat_fitted};

fn try_fit(part: &Part, size: f64) -> Result<Fitted, JobError> {
    fit_with(&Pool::new(), part, size)
}

fn fit_with(pool: &Pool, part: &Part, size: f64) -> Result<Fitted, JobError> {
    let cancel = CancelWord::new();
    let cx = Context {
        pool,
        cancel: &cancel,
        id: 1,
    };
    body_fitted(part, 30.0, size, &cx)
}

fn fit(part: &Part, size: f64) -> Fitted {
    try_fit(part, size).unwrap()
}

fn refusal(part: &Part, size: f64) -> String {
    try_fit(part, size).err().expect("this should be refused").to_string()
}

/// Once around a square, -1 to 1 in both directions, from the middle of the right side on.
fn border(a: f64) -> [f64; 2] {
    let a = (a * 8.0).rem_euclid(8.0);
    match a {
        a if a < 1.0 => [1.0, a],
        a if a < 3.0 => [2.0 - a, 1.0],
        a if a < 5.0 => [-1.0, 4.0 - a],
        a if a < 7.0 => [a - 6.0, -1.0],
        a => [1.0, a - 8.0],
    }
}

/// A tube along y with a hole of radius `r` through one wall, halfway. Inside and outside are rings from the hole to the
/// border of the unrolled wall.
fn drilled([inner, outer]: [f64; 2], long: f64, r: f64) -> Vec<Triangle> {
    const AROUND: usize = 240;
    let rolled = |radius: f64, angle: f64, y: f64| [radius * angle.sin(), y, radius * angle.cos()];
    let rim = |radius: f64, a: f64| {
        let t = 2.0 * PI * a;
        [(r * t.cos() / radius).asin(), long / 2.0 + r * t.sin()]
    };
    let edge = |a: f64| {
        let [x, y] = border(a);
        [PI * x, long / 2.0 * (1.0 + y)]
    };
    let wall = |radius: f64, a: f64, out: f64| {
        let (from, to) = (rim(radius, a), edge(a));
        rolled(
            radius,
            from[0] + (to[0] - from[0]) * out,
            from[1] + (to[1] - from[1]) * out,
        )
    };
    let mut all = patch(AROUND, 30, |a, out| wall(outer, a, 1.0 - out));
    all.extend(patch(AROUND, 30, |a, out| wall(inner, a, out)));
    all.extend(patch(AROUND, 2, |a, k| {
        let radius = [inner, (inner + outer) / 2.0, outer][(2.0 * k).round() as usize];
        let [angle, y] = rim(radius, a);
        rolled(radius, angle, y)
    }));
    // At both ends the quarter of the border that lies there
    for (from, to) in [(0.125, 0.375), (0.625, 0.875)] {
        all.extend(patch(AROUND / 4, 1, |a, k| {
            let radius = [outer, inner][k.round() as usize];
            let [angle, y] = edge(from + (to - from) * a);
            rolled(radius, angle, y)
        }));
    }
    all
}

/// The outline of a wall as distance from the axis and height, counterclockwise with the axis upwards, once around.
fn turned(wall: &[[f64; 2]]) -> Vec<Triangle> {
    let sides = (0..wall.len()).flat_map(|i| {
        let ends = [wall[i], wall[(i + 1) % wall.len()]];
        patch(240, 1, |a, k| {
            let [r, z] = ends[k.round() as usize];
            let (s, c) = (2.0 * PI * a).sin_cos();
            [r * c, r * s, z]
        })
    });
    sides.collect()
}

/// Two walls of 10 at a right angle.
fn angle() -> Part {
    let outline = [
        [0.0, 0.0],
        [10.0, 0.0],
        [80.0, 0.0],
        [80.0, 10.0],
        [10.0, 10.0],
        [10.0, 60.0],
        [0.0, 60.0],
        [0.0, 10.0],
    ];
    let mut all: Vec<Triangle> = vec![];
    for (i, [x, z]) in outline.into_iter().enumerate() {
        let [to_x, to_z] = outline[(i + 1) % outline.len()];
        all.extend(patch(1, 1, |a, k| {
            [x + (to_x - x) * a, 50.0 * (1.0 - k), z + (to_z - z) * a]
        }));
    }
    for ([x, z], [long, high]) in [
        ([0.0, 0.0], [10.0, 10.0]),
        ([10.0, 0.0], [70.0, 10.0]),
        ([0.0, 10.0], [10.0, 50.0]),
    ] {
        all.extend(patch(1, 1, |a, k| [x + long * a, 0.0, z + high * k]));
        all.extend(patch(1, 1, |a, k| [x + long * (1.0 - a), 50.0, z + high * k]));
    }
    open("angle.stl", &binary(&all)).unwrap()
}

/// 24 × 48 × 10 with two holes of radius 5 side by side.
fn two_holes() -> Part {
    const AROUND: usize = 96;
    let mut all = vec![];
    for middle in [-12.0, 12.0] {
        let at = |a: f64, out: f64, z: f64| {
            let (s, c) = (2.0 * PI * a).sin_cos();
            let [x, y] = border(a);
            [
                5.0 * c + (12.0 * x - 5.0 * c) * out,
                middle + 5.0 * s + (12.0 * y - 5.0 * s) * out,
                z,
            ]
        };
        all.extend(patch(AROUND, 4, |a, k| at(a, 1.0 - k, 10.0)));
        all.extend(patch(AROUND, 4, |a, k| at(a, k, 0.0)));
        all.extend(patch(AROUND, 1, |a, k| at(a, 0.0, 10.0 * (1.0 - k))));
        // Without the side where the two halves meet
        let shared = if middle < 0.0 { 0.25 } else { 0.75 };
        for i in (0..4).map(|i| f64::from(i) / 4.0).filter(|i| *i != shared) {
            all.extend(patch(AROUND / 4, 1, |a, k| at(i - 0.125 + a / 4.0, 1.0, 10.0 * k)));
        }
    }
    open("holes.stl", &binary(&all)).unwrap()
}

/// A round plate with a boss and a hole through both.
fn flange() -> Part {
    let wall = [
        [8.0, 0.0],
        [16.0, 0.0],
        [16.0, 6.0],
        [12.0, 6.0],
        [12.0, 14.0],
        [8.0, 14.0],
    ];
    open("flange.stl", &text(&turned(&wall))).unwrap()
}

/// A cone with a hole along its axis.
fn cone() -> Part {
    let wall = [[4.0, 0.0], [16.0, 0.0], [10.0, 12.0], [4.0, 12.0]];
    open("cone.stl", &text(&turned(&wall))).unwrap()
}

/// Without a flat face or an edge.
fn ring() -> Part {
    let wall: Vec<[f64; 2]> = (0..60)
        .map(|i| (PI * f64::from(i) / 30.0).sin_cos())
        .map(|(s, c)| [12.0 + 5.0 * c, 5.0 * s])
        .collect();
    open("ring.stl", &text(&turned(&wall))).unwrap()
}

fn cantilever() -> Part {
    open("round_cantilever.stl", &fixture("geometry/round_cantilever.stl")).unwrap()
}

fn moved(triangles: &[Triangle], to: impl Fn([f64; 3]) -> [f64; 3]) -> Vec<Triangle> {
    triangles.iter().map(|t| t.map(&to)).collect()
}

fn area([a, b, c]: &Triangle) -> f64 {
    let [u, v] = [b, c].map(|p| [0, 1, 2].map(|d| p[d] - a[d]));
    let n = [0, 1, 2].map(|d| u[(d + 1) % 3] * v[(d + 2) % 3] - u[(d + 2) % 3] * v[(d + 1) % 3]);
    n.iter().map(|x| x * x).sum::<f64>().sqrt() / 2.0
}

fn triangles(part: &Part) -> Vec<Triangle> {
    let corners = |t: &[u32; 3]| t.map(|p| part.surface.points[p as usize]);
    part.surface.triangles.iter().map(corners).collect()
}

/// Turned about two axes and moved away.
fn oblique([x, y, z]: [f64; 3]) -> [f64; 3] {
    let ((s, c), (t, d)) = (0.7f64.sin_cos(), 1.1f64.sin_cos());
    let (x, y) = (c * x - s * y, s * x + c * y);
    [x + 7.0, d * y - t * z - 20.0, t * y + d * z + 3.0]
}

/// A disk of radius 4 in the plane of x and y, with four holes of radius 0.6.
fn disk() -> Vec<Triangle> {
    const SIDES: usize = 90;
    const THICK: f64 = 0.4;
    let (large, small, at) = (4.0, 0.6, 1.7);
    // Around one quarter: along x, along the rim, and back along y
    let border = |a: f64| match 3.0 * a.rem_euclid(1.0) {
        a if a < 1.0 => [large * a, 0.0],
        a if a < 2.0 => [
            large * (PI / 2.0 * (a - 1.0)).cos(),
            large * (PI / 2.0 * (a - 1.0)).sin(),
        ],
        a => [0.0, large * (3.0 - a)],
    };
    let hole = |a: f64| {
        let [x, y] = border(a).map(|x| x - at);
        let long = x.hypot(y);
        [at + small * x / long, at + small * y / long]
    };
    let mut all = vec![];
    for (x, y) in [(1.0, 1.0), (-1.0, 1.0), (-1.0, -1.0), (1.0, -1.0)] {
        let up = |p: [f64; 2], z: f64| [x * p[0], y * p[1], z];
        let mut quarter = patch(SIDES, 1, |a, out| {
            up(if out < 0.5 { border(a) } else { hole(a) }, THICK)
        });
        quarter.extend(patch(SIDES, 1, |a, out| {
            up(if out < 0.5 { hole(a) } else { border(a) }, 0.0)
        }));
        quarter.extend(patch(SIDES, 1, |a, z| up(hole(a), THICK * (1.0 - z))));
        quarter.extend(patch(SIDES / 3, 1, |a, z| up(border((1.0 + a) / 3.0), THICK * z)));
        if x * y < 0.0 {
            quarter.iter_mut().for_each(|t| t.swap(0, 1));
        }
        all.extend(quarter);
    }
    all
}

fn try_flat(pool: &Pool, part: &Part, size: f64) -> Result<Fitted, JobError> {
    let cancel = CancelWord::new();
    let cx = Context {
        pool,
        cancel: &cancel,
        id: 1,
    };
    flat_fitted(part, 30.0, size, &cx)
}

/// How many nodes inside the outline of a single layer have another number of cells around them than four.
fn irregular(fitted: &Fitted) -> usize {
    let mesh = &fitted.part.volume.as_ref().unwrap().mesh;
    let (mut around, mut sides) = (vec![0; mesh.points.len()], std::collections::BTreeMap::new());
    for cell in mesh.nodes.chunks(8) {
        for i in 0..4 {
            let (a, b) = (cell[i], cell[(i + 1) % 4]);
            around[a as usize] += 1;
            *sides.entry([a.min(b), a.max(b)]).or_insert(0) += 1;
        }
    }
    for nodes in sides.iter().filter(|(_, count)| **count == 1).map(|(nodes, _)| nodes) {
        nodes.iter().for_each(|n| around[*n as usize] = 0);
    }
    around.iter().filter(|n| **n != 0 && **n != 4).count()
}

fn bracket() -> Part {
    open("bracket.stl", &fixture("geometry/bracket.stl")).unwrap()
}

fn tube() -> Part {
    open("tube.stl", &text(&drilled([8.0, 10.0], 40.0, 4.0))).unwrap()
}

#[test]
fn the_mesh_fills_the_part_and_keeps_its_faces() {
    let fixtures = ["plate_with_holes", "tube"].map(|name| {
        let part = open(name, &fixture(&format!("geometry/{name}.stl"))).unwrap();
        (name, part, if name == "tube" { 1.0 } else { 2.0 })
    });
    let shapes = [
        ("drilled tube", tube(), 1.0),
        ("angle", angle(), 2.0),
        ("two holes", two_holes(), 2.0),
        ("flange", flange(), 1.0),
    ];
    for (name, part, size) in fixtures.into_iter().chain(shapes) {
        let fitted = fit(&part, size);
        let mesh = &fitted.part.volume.as_ref().unwrap().mesh;
        let cells = mesh.kinds.len() as f64 * size.powi(3) / part.report.volume.unwrap();
        println!(
            "{name}: {} cells, volume {}, worst {}",
            mesh.kinds.len(),
            fitted.volume,
            fitted.worst
        );
        assert!((0.7..2.0).contains(&cells), "{name}: {cells}");
        assert!((fitted.volume - 1.0).abs() < 0.012, "{name}: {}", fitted.volume);
        assert!(fitted.worst > 0.65, "{name}: {}", fitted.worst);
        assert_eq!(fitted.left_out, 0.0);
        assert!(fitted.part.report.open_edges.is_empty() && fitted.part.report.bodies == 1);

        let (before, after) = (part.faces(30.0).unwrap(), fitted.part.faces(30.0).unwrap());
        let sorted = |mut areas: Vec<f64>| {
            areas.sort_by(f64::total_cmp);
            areas
        };
        let (before, after) = (sorted(before.areas), sorted(after.areas));
        assert_eq!(before.len(), after.len(), "{name}");
        for (b, a) in before.iter().zip(&after) {
            assert!((a / b - 1.0).abs() < 0.03, "{name}: {before:?} {after:?}");
        }
    }
}

#[test]
fn any_other_part_gets_a_layer_along_its_surface() {
    for (name, part, size, worst) in [
        ("cantilever", cantilever(), 1.0, 0.6),
        ("cone", cone(), 1.5, 0.3),
        ("ring", ring(), 1.0, 0.3),
        ("bracket", bracket(), 1.5, 0.2),
        ("bracket", bracket(), 2.0, 0.25),
        ("bracket", bracket(), 2.1, 0.2),
    ] {
        let fitted = fit(&part, size);
        println!("{name}: volume {}, worst {}", fitted.volume, fitted.worst);
        assert!((fitted.volume - 1.0).abs() < 0.01, "{name}: {}", fitted.volume);
        assert!(fitted.worst > worst, "{name}: {}", fitted.worst);
        assert!(fitted.part.report.open_edges.is_empty() && fitted.part.report.bodies == 1);
        let mut areas = vec![0.0; part.faces(30.0).unwrap().areas.len()];
        let faces = part.faces(30.0).unwrap();
        for (side, on) in triangles(&fitted.part).iter().zip(&fitted.lies_on) {
            areas[faces.of_triangle[*on as usize] as usize] += area(side);
        }
        for (before, after) in faces.areas.iter().zip(&areas) {
            assert!(
                (after / before - 1.0).abs() < 0.03,
                "{name}: {:?} {areas:?}",
                faces.areas
            );
        }
    }
}

/// Two rows around the hole: as many points at the same distance in both.
#[test]
fn a_hole_has_even_rows_around_it() {
    let fitted = fit(&cone(), 1.5);
    let mut off: Vec<f64> = fitted
        .part
        .volume
        .as_ref()
        .unwrap()
        .mesh
        .points
        .iter()
        .filter(|p| p[2] < 0.01)
        .map(|p| (p[0] * p[0] + p[1] * p[1]).sqrt() - 4.0)
        .collect();
    off.sort_by(f64::total_cmp);
    let count = off.iter().filter(|x| x.abs() < 0.05).count();
    println!("{count} {off:.2?}");
    assert!(count >= 12, "{off:?}");
    assert!(off[2 * count - 1] - off[count] < 0.3 && off[count] > 0.6, "{off:?}");
}

/// A wall with a slight draft under a brim, around a hole. `by` scales it.
fn hat(by: f64) -> Part {
    let wall = [
        [4.0, 0.0],
        [15.0, 0.0],
        [16.0, 8.0],
        [18.0, 8.0],
        [18.0, 10.0],
        [4.0, 10.0],
    ];
    open("hat.stl", &text(&turned(&wall.map(|p| p.map(|x| x * by))))).unwrap()
}

#[test]
fn a_wall_with_a_draft_and_the_ledge_on_it_get_even_rows() {
    for (by, size, across) in [(1.0, 1.0, 2), (0.01, 0.01, 2), (1.0, 0.7, 3)] {
        let fitted = fit(&hat(by), size);
        let mesh = &fitted.part.volume.as_ref().unwrap().mesh;
        let points = mesh.points.iter().map(|p| p.map(|x| x / by));
        let polar: Vec<[f64; 2]> = points.map(|[x, y, z]| [x.hypot(y), z]).collect();
        // The rows on the ledge are rings, and each has as many points as the wall has at every height.
        let mut rings = vec![0; across + 1];
        for [r, _] in polar.iter().filter(|[r, z]| *r > 15.9 && (z - 8.0).abs() < 0.05) {
            let row = (r - 16.0) / 2.0 * across as f64;
            assert!((row - row.round()).abs() < 0.25, "{r} is on no row of cells of {size}");
            rings[row.round() as usize] += 1;
        }
        let on_wall = |[r, z]: &&[f64; 2]| (r - 15.0 - z / 8.0).abs() < 0.03 && *z < 8.1;
        let mut heights: Vec<f64> = polar.iter().filter(on_wall).map(|p| p[1]).collect();
        heights.sort_by(f64::total_cmp);
        let levels: Vec<usize> = heights
            .chunk_by(|a, b| b - a < 0.2 * size / by)
            .map(<[f64]>::len)
            .collect();
        assert!(
            levels.len() >= 8 && levels.iter().chain(&rings).all(|n| *n == levels[0]),
            "{levels:?} {rings:?}"
        );
    }
}

#[test]
fn a_rounding_finer_than_a_cell_ends_in_an_edge() {
    // Steps of 10 degrees: the slope, the rounding and the top are one face.
    let arc = (0..=6).map(|i| f64::from(i * 10 + 30).to_radians().sin_cos());
    let mut wall = vec![[4.0, 0.0], [16.0, 0.0]];
    wall.extend(arc.map(|(s, c)| [9.0 + 0.4 * c, 11.6 + 0.4 * s]));
    wall.push([4.0, 12.0]);
    for by in [1.0, 0.01] {
        let scaled: Vec<_> = wall.iter().map(|p| p.map(|x| x * by)).collect();
        let part = open("rounded.stl", &text(&turned(&scaled))).unwrap();
        assert_eq!(part.faces(30.0).unwrap().areas.len(), 3);
        for size in [1.0, 0.7] {
            let fitted = fit(&part, size * by);
            let names = fitted.part.faces(30.0).unwrap();
            assert_eq!(names.areas.len(), 3, "the faces are those of the part");
            // Close to the edge between slope and top, and none of them on the slope
            let points = fitted.part.surface.points.iter().map(|p| p.map(|x| x / by));
            let top: Vec<f64> = points
                .filter(|p| p[2] > 11.4 && p[0].hypot(p[1]) < 9.3)
                .map(|p| p[2])
                .collect();
            assert!(top.len() > 50 && top.iter().all(|z| (z - 12.0).abs() < 0.02), "{top:?}");
        }
    }
}

#[test]
fn threads_change_nothing() {
    let pool = NativePool::new(4).unwrap();
    let (one, more) = (fit(&cone(), 1.0), fit_with(&pool, &cone(), 1.0).unwrap());
    let points = |f: &Fitted| {
        f.part
            .volume
            .as_ref()
            .unwrap()
            .mesh
            .points
            .iter()
            .map(|p| p.map(f64::to_bits))
            .collect::<Vec<_>>()
    };
    assert!(points(&one) == points(&more) && one.lies_on == more.lies_on);
}

#[test]
fn each_side_knows_the_triangle_it_lies_on() {
    for (part, size) in [
        (angle(), 2.0),
        (two_holes(), 2.0),
        (flange(), 1.0),
        (tube(), 1.0),
        (cantilever(), 1.0),
        (cone(), 1.5),
        (bracket(), 2.0),
    ] {
        let fitted = fit(&part, size);
        let (sides, whole) = (triangles(&fitted.part), triangles(&part));
        assert_eq!(fitted.lies_on.len(), sides.len());
        for (pair, on) in fitted.part.surface.triangles.chunks(2).zip(fitted.lies_on.chunks(2)) {
            let shared = pair[0].iter().filter(|p| pair[1].contains(p)).count();
            assert!(
                shared == 2 && on[0] == on[1],
                "two triangles make a side: {pair:?} {on:?}"
            );
        }
        for (side, on) in sides.iter().zip(&fitted.lies_on) {
            let normal = |[a, b, c]: Triangle| {
                let [u, v] = [b, c].map(|p| [0, 1, 2].map(|d| p[d] - a[d]));
                let n = [0, 1, 2].map(|d| u[(d + 1) % 3] * v[(d + 2) % 3] - u[(d + 2) % 3] * v[(d + 1) % 3]);
                let long = n.iter().map(|x| x * x).sum::<f64>().sqrt();
                n.map(|x| x / long)
            };
            let on = whole[*on as usize];
            let n = normal(on);
            let dot = |a: [f64; 3]| (0..3).map(|d| a[d] * n[d]).sum::<f64>();
            assert!(dot(normal(*side)) > 0.8, "{side:?} {on:?}");
            for corner in side {
                assert!((dot(*corner) - dot(on[0])).abs() < 0.3 * size, "{side:?} {on:?}");
            }
        }
    }
}

/// A support on the end of a tube must hold all of the mesh there, also where the part has a chamfer.
#[test]
fn an_end_beside_a_chamfer_belongs_to_its_face() {
    let wall = [[8.0, 0.0], [9.4, 0.0], [10.0, 0.6], [10.0, 40.0], [8.0, 40.0]];
    let part = open("chamfer.stl", &text(&turned(&wall))).unwrap();
    let fitted = fit(&part, 1.0);
    assert!((0.01..0.03).contains(&fitted.left_out), "{}", fitted.left_out);
    let whole = triangles(&part);
    let area: f64 = triangles(&fitted.part)
        .iter()
        .zip(&fitted.lies_on)
        .filter(|(_, on)| whole[**on as usize].iter().all(|p| p[2] == 0.0))
        .map(|([a, b, c], _)| ((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])).abs() / 2.0)
        .sum();
    assert!((area / (PI * 36.0) - 1.0).abs() < 0.01, "{area}");
}

#[test]
fn finer_cells_come_closer_to_the_part() {
    let part = tube();
    let off = [2.0, 1.0, 0.5].map(|size| (fit(&part, size).volume - 1.0).abs());
    println!("{off:?}");
    assert!(off[1] < 0.6 * off[0] && off[2] < 0.002, "{off:?}");
}

/// Numbers of points and cells, and for each cell the length of its diagonals, in order.
fn outline(fitted: &Fitted) -> (usize, usize, Vec<f64>) {
    let mesh = &fitted.part.volume.as_ref().unwrap().mesh;
    let long = |cell: &[u32]| {
        let opposite = |[i, j]: [usize; 2]| {
            let [a, b] = [cell[i], cell[j]].map(|n| mesh.points[n as usize]);
            (0..3).map(|d| (a[d] - b[d]).powi(2)).sum::<f64>().sqrt()
        };
        [[0, 6], [1, 7], [2, 4], [3, 5]].map(opposite).iter().sum::<f64>()
    };
    let mut diagonals: Vec<f64> = mesh.nodes.chunks(8).map(long).collect();
    diagonals.sort_by(f64::total_cmp);
    (mesh.points.len(), mesh.kinds.len(), diagonals)
}

#[test]
fn place_unit_and_order_change_nothing() {
    // The wall of the tube is 2.5 cells thick, where a last digit could decide.
    let plate = open("plate.stl", &fixture("geometry/plate_with_holes.stl")).unwrap();
    for (part, size, close) in [
        (angle(), 2.5, 0.01),
        (two_holes(), 2.5, 0.01),
        (flange(), 1.2, 0.01),
        (plate, 2.0, 0.01),
        (tube(), 0.8, 0.01),
        (cantilever(), 1.3, 0.05),
        // Evening out the layer carries the last digits of the points on.
        (bracket(), 3.0, 0.1),
    ] {
        let own = triangles(&part);
        let one = outline(&fit(&part, size));
        let backwards: Vec<_> = own.iter().rev().copied().collect();
        for (name, other, unit) in [
            ("meters", moved(&own, |p| p.map(|x| x * 1e-3)), 1e-3),
            ("micrometers", moved(&own, |p| p.map(|x| x * 1e3)), 1e3),
            ("oblique", moved(&own, oblique), 1.0),
            ("backwards", backwards, 1.0),
        ] {
            let other = outline(&fit(&open("other.stl", &binary(&other)).unwrap(), size * unit));
            assert_eq!((one.0, one.1), (other.0, other.1), "{name}");
            for (a, b) in one.2.iter().zip(&other.2) {
                assert!((b / unit - a).abs() < close * size, "{name}: {a} {b}");
            }
        }
    }
}

#[test]
fn a_flat_part_gets_one_layer_whose_rows_follow_the_outline() {
    let part = open("disk.stl", &binary(&disk())).unwrap();
    for size in [0.35, 0.2, 0.1] {
        let fitted = try_flat(&Pool::new(), &part, size).unwrap();
        let mesh = &fitted.part.volume.as_ref().unwrap().mesh;
        assert!(
            mesh.points
                .iter()
                .all(|p| p[2].abs() < 1e-6 || (p[2] - 0.4).abs() < 1e-6)
        );
        // Rows along the rim and around the four holes need twelve places where five of them meet, at any size.
        assert_eq!(irregular(&fitted), 12, "{size}");
        assert!(
            (fitted.volume - 1.0).abs() < 5e-3 && fitted.worst > 0.6,
            "{size}: {}",
            fitted.worst
        );
        let wanted = 45.7 / (size * size);
        assert!(
            (0.8..1.4).contains(&(mesh.kinds.len() as f64 / wanted)),
            "{size}: {}",
            mesh.kinds.len()
        );
        let known: std::collections::HashSet<_> = mesh
            .points
            .iter()
            .map(|p| p.map(|x| (x * 1e4).round() as i64))
            .collect();
        assert!(
            known
                .iter()
                .all(|[x, y, z]| known.contains(&[-x, *y, *z]) && known.contains(&[*x, -y, *z]))
        );
    }
}

#[test]
fn a_single_layer_is_shown_in_a_single_layer() {
    let pool = Pool::new();
    for unit in [1.0, 1e-3] {
        let part = open("disk.stl", &binary(&moved(&disk(), |p| p.map(|x| x * unit)))).unwrap();
        for size in [0.35, 0.1] {
            let Fitted { part: own, .. } = try_flat(&pool, &part, size * unit).unwrap();
            let volume = own.volume.unwrap();
            let grid = sampling_layer(&part.surface, &volume).unwrap();
            assert_eq!(grid.cells[2], 1);
            assert!((grid.size[2] / unit - 0.4).abs() < 1e-6 && grid.origin[2].abs() < 1e-6 * unit);
            let share = mesh_size(&volume.mesh).unwrap().1 / volume.mesh.kinds.len() as f64;
            let edge = grid.size[0] / (share / grid.size[2]).sqrt();
            assert!(
                grid.size[0] == grid.size[1] && edge > 0.3 && edge < 0.5,
                "{size}: {edge}"
            );

            let slope = |x: f64| 0.5 + 0.1 * x / unit;
            let density: Vec<[f64; 1]> = volume.mesh.points.iter().map(|p| [slope(p[0])]).collect();
            let cancel = CancelWord::new();
            let cx = Context {
                pool: &pool,
                cancel: &cancel,
                id: 1,
            };
            let sampling = Sampling::new(&own.surface, volume, &grid, &cx).unwrap();
            let mut shown = vec![[0f32; 1]; sampling.len()];
            sampling.read(&density, &mut shown);
            let across = grid.cells[0] + 1;
            let layer = shown.len() / 2;
            assert_eq!(shown[..layer], shown[layer..]);
            let mut inside = 0;
            for (n, [found]) in shown[..layer].iter().enumerate() {
                let x = grid.origin[0] + (n % across) as f64 * grid.size[0];
                let y = grid.origin[1] + (n / across) as f64 * grid.size[1];
                if x.hypot(y) < 2.0 * unit && (x / unit - 1.0).hypot(y / unit - 1.0) > 1.0 {
                    inside += usize::from((f64::from(*found) - slope(x)).abs() < 1e-5);
                }
            }
            assert!(inside > 200, "{size}: {inside}");
        }
    }
}

#[test]
fn a_flat_part_gets_the_same_mesh_everywhere() {
    // Longer along x, so that it has no other mirror planes than two.
    let own = moved(&disk(), |[x, y, z]| [1.2 * x, y, z]);
    let mesh = |part: &[Triangle], size: f64, threads: usize| {
        let part = open("part.stl", &binary(part)).unwrap();
        outline(&try_flat(&NativePool::new(threads).unwrap(), &part, size).unwrap())
    };
    let one = mesh(&own, 0.25, 1);
    assert_eq!(one, mesh(&own, 0.25, 3));
    let backwards: Vec<_> = own.iter().rev().copied().collect();
    for (name, other, unit) in [
        ("meters", moved(&own, |p| p.map(|x| x * 1e-3)), 1e-3),
        ("oblique", moved(&own, oblique), 1.0),
        ("backwards", backwards, 1.0),
    ] {
        let other = mesh(&other, 0.25 * unit, 1);
        assert_eq!((one.0, one.1), (other.0, other.1), "{name}");
        for (a, b) in one.2.iter().zip(&other.2) {
            assert!((b / unit - a).abs() < 0.01 * 0.25, "{name}: {a} {b}");
        }
    }
}

#[test]
fn a_thick_plate_gets_as_many_cells_in_a_layer_as_a_thin_one() {
    let cells = |thick: f64, size: f64| {
        let part = open("disk.stl", &binary(&moved(&disk(), |[x, y, z]| [x, y, thick * z]))).unwrap();
        try_flat(&Pool::new(), &part, size).map(|made| made.part.volume.unwrap().mesh.kinds.len())
    };
    // 1.7 million cubes of this size would fit into the thick one.
    let thin = cells(1.0, 0.045).unwrap();
    assert!(thin > 20_000);
    assert_eq!(cells(8.0, 0.045).unwrap(), thin);
    let refusal = cells(8.0, 0.006).unwrap_err().to_string();
    assert!(refusal.contains("the cells are too small"), "{refusal}");
}

#[test]
fn what_is_not_flat_gets_no_single_layer() {
    let reason = |part: &Part, size| try_flat(&Pool::new(), part, size).err().unwrap().to_string();
    assert!(reason(&bracket(), 3.0).contains("needs a flat part"));
    assert!(reason(&cone(), 1.0).contains("needs a flat part"));
}

#[test]
fn a_symmetric_part_gets_a_symmetric_mesh() {
    // The middle of the part, and the axes across its mirror planes
    for (part, middle, axes, size, within) in [
        (cantilever(), [23.0, 5.0, 6.0], vec![1, 2], 1.3, 0.01),
        (cone(), [0.0, 0.0, 6.0], vec![0, 1], 1.5, 0.05),
        (bracket(), [40.0, 25.0, 30.0], vec![1], 2.0, 1e-3),
        // The blocks around the two holes are closer to each other than a cell.
        (two_holes(), [0.0, 0.0, 5.0], vec![0, 1], 4.0, 1e-3),
        (tube(), [0.0, 20.0, 0.0], vec![0, 1], 1.5, 1e-3),
    ] {
        let fitted = fit(&part, size);
        let points = &fitted.part.volume.as_ref().unwrap().mesh.points;
        let place = |p: &[f64; 3]| p.map(|x| (x / within).round() as i64);
        let known: std::collections::HashSet<_> = points.iter().map(place).collect();
        for axis in axes {
            let alone = points.iter().filter(|p| {
                let mut image = **p;
                image[axis] = 2.0 * middle[axis] - image[axis];
                let at = place(&image);
                let near = |i: i64| [i % 3 - 1, i / 3 % 3 - 1, i / 9 - 1];
                !(0..27).any(|i| known.contains(&std::array::from_fn(|d| at[d] + near(i)[d])))
            });
            assert_eq!(alone.count(), 0, "axis {axis}");
        }
    }
}

#[test]
fn borders_between_cells_lie_on_the_mirror_planes_of_the_part() {
    let (pool, cancel) = (Pool::new(), CancelWord::new());
    let cx = Context {
        pool: &pool,
        cancel: &cancel,
        id: 1,
    };
    let plate = open("plate.stl", &fixture("geometry/plate_with_holes.stl")).unwrap();
    // How many of the three planes normal to the axes the part has
    for (name, part, planes, sizes) in [
        ("bracket", bracket(), 1, [3.0, 2.0]),
        // With 2 the plate has three cells through its thickness, so none in the middle.
        ("plate", plate, 1, [2.0, 1.3]),
        ("tube", tube(), 2, [1.5, 0.8]),
        ("cantilever", cantilever(), 2, [1.3, 0.8]),
        ("cone", cone(), 2, [2.0, 1.2]),
        ("ring", ring(), 3, [1.5, 1.0]),
        ("disk", open("disk.stl", &binary(&disk())).unwrap(), 3, [0.4, 0.25]),
    ] {
        for unit in [1.0, 1e-3] {
            let part = open("part.stl", &binary(&moved(&triangles(&part), |p| p.map(|x| x * unit)))).unwrap();
            let own = symmetries(&part.surface, &[], &[], &cx).unwrap();
            assert_eq!(own[..3].iter().filter(|a| **a != Allowed::No).count(), planes, "{name}");
            for size in sizes {
                let fitted = fit(&part, size * unit);
                let mesh = &fitted.part.volume.as_ref().unwrap().mesh;
                let on = turns_of(mesh, &turns()[..3], &cx).unwrap();
                for (own, on) in own.iter().zip(on) {
                    assert!(
                        *own == Allowed::No || on == Match::Divided,
                        "{name} {size} {unit}: {on:?}"
                    );
                }
            }
        }
    }
}

/// A cube of 40 without its last corner.
fn cut_cube() -> Vec<Triangle> {
    let [a, b, c] = [[30.0, 40.0, 40.0], [40.0, 26.0, 40.0], [40.0, 40.0, 28.0]];
    let at = |x: u8, y: u8, z: u8| [x, y, z].map(|i| 40.0 * f64::from(i));
    let faces = [
        vec![at(0, 0, 0), at(0, 1, 0), at(1, 1, 0), at(1, 0, 0)],
        vec![at(0, 0, 0), at(1, 0, 0), at(1, 0, 1), at(0, 0, 1)],
        vec![at(0, 0, 0), at(0, 0, 1), at(0, 1, 1), at(0, 1, 0)],
        vec![at(0, 0, 1), at(1, 0, 1), b, a, at(0, 1, 1)],
        vec![at(1, 0, 0), at(1, 1, 0), c, b, at(1, 0, 1)],
        vec![at(0, 1, 0), at(0, 1, 1), a, c, at(1, 1, 0)],
        vec![a, b, c],
    ];
    let fan = |face: &Vec<[f64; 3]>| -> Vec<Triangle> { face[1..].windows(2).map(|p| [face[0], p[0], p[1]]).collect() };
    faces.iter().flat_map(fan).collect()
}

#[test]
fn cubes_far_from_a_slanted_face_stay_as_they_are() {
    for (size, unit) in [(1.0, 1.0), (1.0, 1e-3), (0.5, 1.0)] {
        let part = open("cut.stl", &binary(&moved(&cut_cube(), |p| p.map(|x| x * unit)))).unwrap();
        let fitted = fit(&part, size * unit);
        assert!(fitted.worst > 0.3, "{size} {unit}: {}", fitted.worst);
        let points = &fitted.part.volume.as_ref().unwrap().mesh.points;
        let lines = points.iter().map(|p| p.map(|x| x / unit / size));
        // The slanted face begins at 26. Cells move up to six cells from the ones that touch it.
        let far: Vec<_> = lines
            .filter(|p| p.iter().any(|x| x * size < 26.0 - 9.0 * size))
            .collect();
        let off = far.iter().flatten().map(|x| (x - x.round()).abs()).fold(0.0, f64::max);
        assert!(far.len() > 10_000 && off < 1e-6, "{size} {unit}: {} {off}", far.len());
    }
}

/// A cube of 40 with all edges rounded by 6.
fn rounded_cube() -> Vec<Triangle> {
    let rounded = |p: [f64; 3]| {
        let inner = p.map(|x| x.clamp(6.0, 34.0));
        let out: [f64; 3] = std::array::from_fn(|d| p[d] - inner[d]);
        let long = out.iter().map(|x| x * x).sum::<f64>().sqrt();
        std::array::from_fn(|d| inner[d] + 6.0 * out[d] / long)
    };
    moved(&support::cuboid([0.0; 3], [40.0; 3], 40), rounded)
}

#[test]
fn rows_along_a_flat_face_are_even_far_from_its_rounded_rim() {
    for (size, unit) in [(1.0, 1.0), (1.0, 1e-3), (0.7, 1.0)] {
        let part = open("rounded.stl", &binary(&moved(&rounded_cube(), |p| p.map(|x| x * unit)))).unwrap();
        let fitted = fit(&part, size * unit);
        let mesh = &fitted.part.volume.as_ref().unwrap().mesh;
        let uneven = mesh.nodes.as_chunks::<8>().0.iter().filter(|cell| {
            let long = |a: usize, b: usize| {
                let [a, b] = [cell[a], cell[b]].map(|n| mesh.points[n as usize]);
                (0..3).map(|d| (a[d] - b[d]).powi(2)).sum::<f64>().sqrt()
            };
            let edges: [f64; 12] = std::array::from_fn(|i| match i / 4 {
                0 => long(i, (i + 1) % 4),
                1 => long(i, 4 + (i + 1) % 4),
                _ => long(i - 8, i - 4),
            });
            edges.into_iter().fold(0.0, f64::max) > 2.0 * edges.into_iter().fold(f64::INFINITY, f64::min)
        });
        let share = uneven.count() as f64 / mesh.kinds.len() as f64;
        assert!(share < 0.002, "{size} {unit}: {share}");
    }
}

#[test]
fn what_cannot_be_meshed_is_refused_with_the_reason() {
    assert!(refusal(&ring(), 9.0).contains("smaller"));
    let bracket = bracket();
    assert!(refusal(&bracket, 200.0).contains("larger than the part"));
    assert!(refusal(&bracket, 0.01).contains("too small"));
    for size in [0.0, -1.0, f64::NAN] {
        assert!(refusal(&bracket, size).contains("must be positive"));
    }
    let mut open_part = triangles(&bracket);
    open_part.pop();
    assert!(refusal(&open("open.stl", &binary(&open_part)).unwrap(), 2.0).contains("closed"));
    let fitted = fit(&bracket, 5.0);
    assert!(refusal(&fitted.part, 5.0).contains("a mesh of its own"));
}
