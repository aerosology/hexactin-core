//! STL files: known shapes, defects, and faces at an angle.

mod support;

use std::time::Instant;
use support::*;
use topo_geom::{Format, Part, Unit};

/// Closed, all triangles facing outward, nothing to report.
#[track_caller]
fn sound(part: &Part, bodies: usize) {
    let r = &part.report;
    assert_eq!((r.bodies, r.dropped, r.turned), (bodies, 0, 0));
    assert_eq!(
        (r.open_edges.len(), r.crowded_edges.len(), r.twisted_edges.len()),
        (0, 0, 0)
    );
    assert!(r.volume.is_some());
}

fn count(part: &Part, angle: f64) -> usize {
    part.faces(angle).unwrap().areas.len()
}

/// The triangles of each face, each from its smallest corner on, sorted: the same for every order in the file.
fn as_sets(part: &Part, angle: f64) -> Vec<Vec<[u64; 9]>> {
    let faces = part.faces(angle).unwrap();
    let mut sets = vec![Vec::new(); faces.areas.len()];
    for (t, f) in part.surface.triangles.iter().zip(&faces.of_triangle) {
        let mut corners = t.map(|p| part.surface.points[p as usize].map(f64::to_bits));
        let smallest = (0..3).min_by_key(|c| corners[*c]).unwrap();
        corners.rotate_left(smallest);
        sets[*f as usize].push(corners.as_flattened().try_into().unwrap());
    }
    sets.iter_mut().for_each(|s| s.sort_unstable());
    sets.sort_unstable();
    sets
}

#[test]
fn the_bracket_has_the_faces_of_its_cad_model() {
    let part = open("bracket.stl", &fixture("geometry/bracket.stl")).unwrap();
    sound(&part, 1);
    assert_eq!((part.format, part.report.unit), (Format::Stl, Unit::Millimeter));
    assert_eq!((count(&part, 30.0), count(&part, 60.0)), (10, 10));
    // From the dimensions in reference/bracket.py. The holes are polygons, so a little smaller than round ones.
    close(part.report.volume.unwrap(), 227_496.46, 3e-4);
    close(part.report.max[0], 80.0, 1e-6);
}

#[test]
fn known_shapes_have_their_volume_area_and_faces_in_every_unit() {
    for scale in [1e-3, 1.0, 25.4, 1e6] {
        let s = |x: f64| x * scale;
        let ball = 4.0 / 3.0 * std::f64::consts::PI;
        let shapes = [
            (
                cuboid([s(1.0), s(-2.0), 0.0], [s(2.0), s(3.0), s(4.0)], 3),
                (24.0, 52.0),
                6,
                1e-6,
            ),
            (cylinder(s(5.0), s(20.0), 48), cylinder_size(5.0, 20.0, 48), 3, 1e-6),
            // A sphere of triangles is a little smaller than a round one.
            (sphere([0.0; 3], s(3.0), 60), (ball * 27.0, 3.0 * ball * 9.0), 1, 3e-3),
        ];
        for (triangles, (volume, area), faces, precision) in shapes {
            for bytes in [binary(&triangles), text(&triangles)] {
                let part = open("", &bytes).unwrap();
                sound(&part, 1);
                close(part.report.volume.unwrap(), volume * scale.powi(3), precision);
                close(part.report.area, area * scale.powi(2), precision);
                assert_eq!(part.surface.triangles.len(), triangles.len());
                let found = part.faces(30.0).unwrap();
                assert_eq!(found.areas.len(), faces);
                close(found.areas.iter().sum(), part.report.area, 1e-12);
            }
        }
    }
}

#[test]
fn a_refined_surface_has_the_same_faces_and_size() {
    for n in [1, 4, 40] {
        let part = open("", &binary(&cuboid([0.0; 3], [2.0, 3.0, 4.0], n))).unwrap();
        assert_eq!(count(&part, 30.0), 6);
        close(part.report.volume.unwrap(), 24.0, 1e-6);
    }
    for n in [24, 96, 384] {
        assert_eq!(count(&open("", &binary(&cylinder(1.0, 2.0, n))).unwrap(), 30.0), 3);
    }
}

#[test]
fn the_angle_decides_where_faces_end() {
    let part = open("", &binary(&cuboid([0.0; 3], [1.0; 3], 5))).unwrap();
    assert_eq!(
        [0.01, 45.0, 90.0, 91.0, 180.0].map(|a| count(&part, a)),
        [6, 6, 6, 1, 1]
    );
    // 36 sides meet at 10°, so an angle of exactly 10° separates all of them.
    let part = open("", &binary(&cylinder(1.0, 1.0, 36))).unwrap();
    assert_eq!([9.9, 10.0, 10.1].map(|a| count(&part, a)), [38, 38, 3]);
    for angle in [0.0, -1.0, 180.1, f64::NAN] {
        assert!(part.faces(angle).is_err());
    }
}

#[test]
fn faces_are_numbered_by_their_first_triangle_and_bounded_by_edges() {
    let part = open("", &binary(&cuboid([0.0; 3], [1.0, 2.0, 3.0], 2))).unwrap();
    let faces = part.faces(30.0).unwrap();
    let expected: Vec<u32> = (0..6).flat_map(|f| [f; 8]).collect();
    assert_eq!(faces.of_triangle, expected);
    for (found, exact) in faces.areas.iter().zip([2.0, 2.0, 3.0, 3.0, 6.0, 6.0]) {
        close(*found, exact, 1e-9);
    }
    // Twelve edges with two pieces each.
    assert_eq!(faces.edges.len(), 24);
    assert_eq!(part.faces(91.0).unwrap().edges.len(), 0);
}

#[test]
fn the_order_of_triangles_changes_nothing() {
    let mut random = Random(7);
    // Half of the box is turned, so the majority is a tie.
    let mut half = cuboid([0.0; 3], [1.0; 3], 4);
    let middle = half.len() / 2;
    half.truncate(half.len() - 32);
    let some = turned(&half[..middle - 16]);
    half[..some.len()].copy_from_slice(&some);
    let bracket = part_triangles(&open("", &fixture("geometry/bracket.stl")).unwrap());
    for mut triangles in [bracket, half] {
        let first = open("", &binary(&triangles)).unwrap();
        for _ in 0..5 {
            random.shuffle(&mut triangles);
            let second = open("", &binary(&triangles)).unwrap();
            assert_eq!(first.report.turned, second.report.turned);
            assert_eq!(first.report.open_edges.len(), second.report.open_edges.len());
            for angle in [5.0, 30.0] {
                assert!(as_sets(&first, angle) == as_sets(&second, angle));
            }
        }
    }
}

fn part_triangles(part: &Part) -> Vec<Triangle> {
    let point = |p: u32| part.surface.points[p as usize];
    part.surface.triangles.iter().map(|t| t.map(point)).collect()
}

#[test]
fn a_hole_is_reported_with_its_rim() {
    let mut triangles = cuboid([0.0; 3], [1.0; 3], 3);
    triangles.remove(20);
    let part = open("", &binary(&triangles)).unwrap();
    assert_eq!((part.report.open_edges.len(), part.report.volume), (3, None));
    assert_eq!(part.report.bodies, 1);
    // Which way is out cannot be told for sure any more.
    let inward = open("", &binary(&turned(&triangles))).unwrap();
    assert_eq!(inward.report.turned, 0);
    let rims = part.faces(180.0).unwrap().edges;
    assert_eq!(rims, part.report.open_edges);
}

#[test]
fn turned_triangles_are_turned_back() {
    let good = cuboid([0.0; 3], [1.0, 2.0, 3.0], 3);
    let mut some = good.clone();
    for i in [3, 4, 50] {
        some[i] = turned(&good[i..=i])[0];
    }
    for (triangles, count) in [(some, 3), (turned(&good), good.len())] {
        let part = open("", &binary(&triangles)).unwrap();
        assert_eq!(part.report.turned, count);
        close(part.report.volume.unwrap(), 6.0, 1e-6);
        assert_eq!(part.report.twisted_edges.len(), 0);
        assert_eq!(part.faces(30.0).unwrap().areas.len(), 6);
    }
}

#[test]
fn hollows_and_neighbors_keep_their_meaning() {
    let outer = cuboid([0.0; 3], [4.0; 3], 2);
    let hollow = turned(&cuboid([1.0; 3], [2.0; 3], 2));
    let beside = cuboid([9.0, 0.0, 0.0], [1.0; 3], 2);
    let volume = |parts: &[&[Triangle]]| {
        let part = open("", &binary(&parts.concat())).unwrap();
        assert_eq!(part.report.bodies, parts.len());
        (part.report.volume.unwrap().round() as i64, part.report.turned)
    };
    assert_eq!(volume(&[&outer, &hollow]), (56, 0));
    assert_eq!(
        volume(&[&hollow, &turned(&beside), &outer]),
        (57, 48),
        "only the body beside it is inside out"
    );
    assert_eq!(
        volume(&[&turned(&hollow), &turned(&outer)]),
        (56, 96),
        "all is inside out"
    );
    assert_eq!(
        volume(&[&outer, &turned(&hollow)]),
        (72, 0),
        "a body inside a body stays one"
    );
    // In the corner of the box around a ball, but not inside the ball.
    let ball = turned(&sphere([0.0; 3], 4.0, 24));
    let corner = cuboid([3.0; 3], [0.9; 3], 1);
    assert_eq!(volume(&[&ball, &corner]).1, ball.len());
    // Below the ball, so that a line upward crosses it twice.
    let below = cuboid([2.0, 2.0, -3.9], [0.8; 3], 1);
    assert_eq!(volume(&[&ball, &below]).1, ball.len());
}

fn porous(n: usize) -> Vec<Triangle> {
    let mut all = cuboid([0.0; 3], [n as f64; 3], n);
    for i in 0..n * n * n {
        let min = [i % n, i / n % n, i / n / n].map(|x| x as f64 + 0.25);
        all.extend(turned(&cuboid(min, [0.5; 3], 1)));
    }
    all
}

#[test]
fn many_pores_are_told_from_bodies() {
    let good = porous(8);
    let beside: Vec<Triangle> = turned(&cuboid([9.0; 3], [1.0; 3], 1));
    for (body, count) in [(good.clone(), 12), (turned(&good), 12 + good.len())] {
        let part = open("", &binary(&[body, beside.clone()].concat())).unwrap();
        assert_eq!((part.report.bodies, part.report.turned), (514, count));
        close(part.report.volume.unwrap(), 512.0 * 0.875 + 1.0, 1e-6);
    }
}

/// Which shell lies in which is told from the smallest point, so neither the order in the file nor the unit decides it.
#[test]
fn shells_that_cross_give_the_same_part_in_every_order_and_unit() {
    let small = sphere([0.25, 0.0, 0.0], 0.1, 8);
    let (ball, other) = (sphere([0.0; 3], 1.0, 16), turned(&sphere([0.5, 0.0, 0.0], 1.0, 16)));
    let octahedron: Vec<Triangle> = (0..8)
        .map(|i| {
            let [x, y, z] = [0, 1, 2].map(|d| if i >> d & 1 == 1 { 2.0 } else { 0.0 });
            let t = [[x, 1.0, 1.0], [1.0, y, 1.0], [1.0, 1.0, z]];
            if [0, 1, 2].iter().filter(|d| i >> **d & 1 == 1).count() % 2 == 1 {
                t
            } else {
                [t[0], t[2], t[1]]
            }
        })
        .collect();
    let cube = cuboid([0.0; 3], [2.0; 3], 1);
    let mut volumes = Vec::new();
    for shells in [vec![ball, other, small], vec![cube, turned(&octahedron)]] {
        let mut first = None;
        for unit in [1.0, 0.001, 25.4, 0.3] {
            for turn in 0..shells.len() {
                for backward in [false, true] {
                    let mut order = shells.clone();
                    order.rotate_left(turn);
                    if backward {
                        order.reverse();
                    }
                    let mut all = order.concat();
                    for x in all.iter_mut().flatten().flatten() {
                        *x *= unit;
                    }
                    let volume = open("", &binary(&all)).unwrap().report.volume.unwrap() / f64::powi(unit, 3);
                    close(volume, *first.get_or_insert(volume), 1e-5);
                }
            }
        }
        volumes.extend(first);
    }
    close(volumes[1], 8.0 - 4.0 / 3.0, 1e-5);
}

#[test]
fn a_fan_of_flat_triangles_belongs_to_its_face() {
    let mut triangles = cuboid([0.0; 3], [1.0; 3], 1);
    let at = triangles.iter().position(|t| t.iter().all(|p| p[2] == 1.0)).unwrap();
    let [a, b, c] = triangles.swap_remove(at);
    for n in [10, 34, 200] {
        let on_edge = |i: usize| [0, 1, 2].map(|d| a[d] + (c[d] - a[d]) * i as f64 / n as f64);
        let mut divided = triangles.clone();
        for i in 0..n {
            divided.push([b, on_edge(i + 1), on_edge(i)]);
            if i > 0 {
                divided.push([a, on_edge(i), on_edge(i + 1)]);
            }
        }
        let part = open("", &text(&divided)).unwrap();
        assert_eq!((count(&part, 30.0), part.report.open_edges.len()), (6, 0), "{n}");
    }
}

#[test]
fn a_strip_with_one_side_is_reported_and_left_alone() {
    // A Möbius strip: after one turn, up is down.
    let strip = patch(24, 1, |u, v| {
        let flip = if u == 1.0 { -1.0 } else { 1.0 };
        let angle = 2.0 * std::f64::consts::PI * u.fract();
        let (w, half) = ((v - 0.5) * flip, angle / 2.0);
        let r = 3.0 + w * half.cos();
        [r * angle.cos(), r * angle.sin(), w * half.sin()]
    });
    let part = open("", &binary(&strip)).unwrap();
    assert_eq!((part.report.turned, part.report.twisted_edges.len()), (0, 1));
    assert_eq!((part.report.open_edges.len(), part.report.volume), (48, None));
}

#[test]
fn bodies_that_share_an_edge_are_reported() {
    let a = cuboid([0.0; 3], [1.0; 3], 1);
    let b = cuboid([1.0, 1.0, 0.0], [1.0; 3], 1);
    let part = open("", &binary(&[a, b].concat())).unwrap();
    assert_eq!((part.report.crowded_edges.len(), part.report.volume), (1, None));
    let [p, q] = part.report.crowded_edges[0].map(|p| part.surface.points[p as usize]);
    assert_eq!((p[0], p[1], q[0], q[1]), (1.0, 1.0, 1.0, 1.0));
}

#[test]
fn triangles_without_an_area_neither_open_a_surface_nor_cut_a_face() {
    let mut triangles = cuboid([0.0; 3], [1.0; 3], 1);
    // The top is divided in the middle of its diagonal, on one side only: a flat triangle closes the gap.
    let at = triangles.iter().position(|t| t.iter().all(|p| p[2] == 1.0)).unwrap();
    let [a, b, c] = triangles.swap_remove(at);
    // In the middle, a rounding error above it, and the same far from the origin, where rounding errors are larger.
    for (lift, far) in [(0.0, 0.0), (1.2e-7, 0.0), (6.2e-5, 1000.0)] {
        let m = [0.5, 0.5, 1.0 + lift];
        let mut divided = triangles.clone();
        divided.extend([[a, b, m], [m, b, c], [a, m, c]]);
        divided.push([a, b, b]);
        for x in divided.as_flattened_mut().as_flattened_mut() {
            *x += far;
        }
        let part = open("", &binary(&divided)).unwrap();
        assert_eq!((part.report.dropped, part.report.open_edges.len()), (1, 0));
        close(part.report.volume.unwrap(), 1.0, 1e-4);
        assert_eq!(count(&part, 30.0), 6);
    }
}

#[test]
fn a_part_far_from_the_origin_keeps_its_faces() {
    let moved: Vec<Triangle> = cylinder(5.0, 20.0, 48)
        .iter()
        .map(|t| t.map(|p| [p[0] + 1000.0, p[1] - 2000.0, p[2]]))
        .collect();
    let part = open("", &binary(&moved)).unwrap();
    sound(&part, 1);
    assert_eq!(count(&part, 30.0), 3);
    close(part.report.volume.unwrap(), cylinder_size(5.0, 20.0, 48).0, 1e-3);
}

/// The bottom of the plate is a square on its corner, so that each narrow side is one triangle with its long edge at
/// the top. The sides are still far higher than the rounding of the points there.
#[test]
fn a_thin_plate_far_from_the_origin_keeps_its_sides() {
    let top = [[0.0, 0.0, 0.5], [10.0, 0.0, 0.5], [10.0, 10.0, 0.5], [0.0, 10.0, 0.5]];
    let low = [[5.0, 0.0, 0.0], [10.0, 5.0, 0.0], [5.0, 10.0, 0.0], [0.0, 5.0, 0.0]];
    let mut plate = vec![[top[0], top[1], top[2]], [top[0], top[2], top[3]]];
    plate.extend([[low[0], low[2], low[1]], [low[0], low[3], low[2]]]);
    for i in 0..4 {
        let next = (i + 1) % 4;
        plate.extend([[top[i], low[i], top[next]], [top[next], low[i], low[next]]]);
    }
    for far in [0.0, 1e5] {
        let moved: Vec<Triangle> = plate
            .iter()
            .map(|t| t.map(|p| [p[0] + far, p[1] + far, p[2]]))
            .collect();
        let part = open("", &binary(&moved)).unwrap();
        sound(&part, 1);
        assert_eq!(count(&part, 30.0), 6);
    }
}

/// `cargo test --release -p topo-geom -- --ignored --nocapture speed`
#[test]
#[ignore = "a measurement; run it alone and in release"]
fn speed() {
    let mut triangles = [sphere([0.0; 3], 50.0, 354), cylinder(5.0, 20.0, 50_000)].concat();
    let names = ["in order", "shuffled"];
    for name in names {
        let bytes = binary(&triangles);
        let start = Instant::now();
        let part = open("", &bytes).unwrap();
        let read = start.elapsed();
        part.faces(30.0).unwrap();
        let first = start.elapsed();
        let mut again = Vec::new();
        for angle in [0.001, 10.0, 30.0, 180.0] {
            let start = Instant::now();
            part.faces(angle).unwrap();
            again.push(start.elapsed().as_millis());
        }
        println!(
            "{} triangles {name}: read {read:?}, with faces {first:?}, again {again:?} ms",
            triangles.len()
        );
        assert!(first.as_secs_f64() < 2.0 && again.iter().all(|ms| *ms < 50));
        Random(3).shuffle(&mut triangles);
    }
    // One body inside out, so that each has to be looked up.
    let mut boxes: Vec<Triangle> = (0..50 * 50 * 33)
        .flat_map(|i| cuboid([i % 50, i / 50 % 50, i / 2500].map(|x| 2.0 * x as f64), [1.0; 3], 1))
        .collect();
    boxes[..12].reverse();
    let first = turned(&boxes[..12]);
    boxes[..12].copy_from_slice(&first);
    let mut hollow = sphere([22.0; 3], 45.0, 400);
    hollow.extend(turned(&porous(22)[22 * 22 * 12..]));
    for (name, triangles) in [("boxes", boxes), ("pores", hollow)] {
        let bytes = binary(&triangles);
        let start = Instant::now();
        open("", &bytes).unwrap();
        println!("{} triangles of {name}: {:?}", triangles.len(), start.elapsed());
        assert!(start.elapsed().as_secs_f64() < 2.0);
    }
}
