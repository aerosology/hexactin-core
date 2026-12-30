//! Broken surfaces whose whole shape is known, mended.

mod support;

use support::*;
use topo_geom::{OpenFile, Part, Repair};

fn mended(mut job: OpenFile) -> Part {
    job.mend();
    read(job).unwrap()
}

fn mend(triangles: &[Triangle]) -> (Part, Repair) {
    let part = mended(OpenFile::new("", binary(triangles)).unwrap());
    let repair = part.repair.clone().expect("it was asked for");
    (part, repair)
}

/// Closed, with this volume.
#[track_caller]
fn whole(part: &Part, volume: f64, bodies: usize) {
    let r = &part.report;
    assert_eq!(
        (
            r.open_edges.len(),
            r.crowded_edges.len(),
            r.twisted_edges.len(),
            r.bodies
        ),
        (0, 0, 0, bodies)
    );
    close(r.volume.unwrap(), volume, 1e-5);
}

fn defects(triangles: &[Triangle]) -> usize {
    let r = open("", &binary(triangles)).unwrap().report;
    r.open_edges.len() + r.crowded_edges.len() + r.twisted_edges.len()
}

fn corners(part: &Part) -> Vec<Triangle> {
    let point = |p: u32| part.surface.points[p as usize];
    part.surface.triangles.iter().map(|t| t.map(point)).collect()
}

fn cross([a, b, c]: Triangle) -> [f64; 3] {
    let [u, v] = [b, c].map(|p| [0, 1, 2].map(|d| p[d] - a[d]));
    [0, 1, 2].map(|d| u[(d + 1) % 3] * v[(d + 2) % 3] - u[(d + 2) % 3] * v[(d + 1) % 3])
}

fn areas(part: &Part) -> Vec<f64> {
    let size = |n: [f64; 3]| n.iter().map(|x| x * x).sum::<f64>().sqrt() / 2.0;
    corners(part).into_iter().map(|t| size(cross(t))).collect()
}

/// Of the triangles that hang together with this one by edges.
fn volume_with(part: &Part, triangle: usize) -> f64 {
    let (numbers, places) = (&part.surface.triangles, corners(part));
    let mut reached = vec![triangle];
    let mut next = 0;
    while next < reached.len() {
        let of = numbers[reached[next]];
        let shared = |t: &[u32; 3]| t.iter().filter(|p| of.contains(p)).count();
        let new: Vec<usize> = (0..numbers.len())
            .filter(|t| shared(&numbers[*t]) == 2 && !reached.contains(t))
            .collect();
        reached.extend(new);
        next += 1;
    }
    let share = |t: &usize| (0..3).map(|d| cross(places[*t])[d] * places[*t][0][d]).sum::<f64>() / 6.0;
    reached.iter().map(share).sum()
}

fn cube(n: usize) -> Vec<Triangle> {
    cuboid([0.0; 3], [1.0; 3], n)
}

/// Closed at the ends, between two radii.
fn tube(inner: f64, outer: f64, height: f64, n: usize) -> [Vec<Triangle>; 4] {
    let at = move |u: f64, r: f64, z: f64| {
        let angle = 2.0 * std::f64::consts::PI * u.fract();
        [r * angle.cos(), r * angle.sin(), z]
    };
    [
        patch(n, 1, move |u, v| at(u, outer, height * v)),
        patch(n, 1, move |u, v| at(u, inner, height * (1.0 - v))),
        patch(n, 1, move |u, v| at(u, outer + (inner - outer) * v, height)),
        patch(n, 1, move |u, v| at(u, inner + (outer - inner) * v, 0.0)),
    ]
}

#[test]
fn a_sound_part_stays_as_it_is() {
    let bytes = fixture("geometry/bracket.stl");
    let before = open("", &bytes).unwrap();
    let after = mended(OpenFile::new("", bytes).unwrap());
    assert_eq!(after.repair, Some(Repair::default()));
    assert_eq!(after.surface.triangles.len(), before.surface.triangles.len());
    assert_eq!(after.report.volume, before.report.volume);
    assert_eq!(before.repair, None);
}

#[test]
fn doubled_triangles_go_in_every_unit() {
    for scale in [1e-3, 1.0, 1e6] {
        for n in [2, 7] {
            let whole_cube = cuboid([0.0; 3], [scale; 3], n);
            let volume = scale * scale * scale;
            let mut twice = whole_cube.clone();
            twice.extend_from_slice(&whole_cube[..5]);
            assert!(defects(&twice) > 0);
            let (part, repair) = mend(&twice);
            whole(&part, volume, 1);
            assert_eq!(repair.removed, 5);

            // Two that face each other on top: a fin without a thickness.
            let [a, b, _] = whole_cube[0];
            let fin = [a, b, [a[0], a[1], a[2] - scale / 3.0]];
            let mut finned = whole_cube.clone();
            finned.extend([fin, turned(&[fin])[0]]);
            assert_eq!(defects(&finned), 1);
            let (part, repair) = mend(&finned);
            whole(&part, volume, 1);
            assert_eq!(repair.removed, 2);
        }
    }
}

/// Rounded coarsely, thin triangles collapse, and what they lay between touches itself.
#[test]
fn a_part_with_collapsed_triangles_is_closed_again() {
    let part = open("", &fixture("geometry/bracket.stl")).unwrap();
    let corner = |p: u32| part.surface.points[p as usize].map(|x| (x / 2.5).round() * 2.5);
    let rounded: Vec<Triangle> = part.surface.triangles.iter().map(|t| t.map(corner)).collect();
    let before = open("", &binary(&rounded)).unwrap().report;
    assert_eq!(
        (before.dropped, before.crowded_edges.len(), before.volume),
        (10_392, 2, None)
    );
    let (part, _) = mend(&rounded);
    // The sum over the rounded triangles, which the defects do not change.
    whole(&part, 226_942.708_333, 1);
}

#[test]
fn a_flap_goes_and_the_part_stays() {
    let mut cube = cube(3);
    let [a, b, _] = cube[4];
    let far = [0.4, 0.4, -0.5];
    cube.extend([[a, b, far], [b, [0.8, 0.8, -0.5], far]]);
    assert_eq!(defects(&cube), 4);
    let (part, repair) = mend(&cube);
    whole(&part, 1.0, 1);
    assert_eq!((repair.removed, part.report.min[2]), (2, 0.0));
}

#[test]
fn holes_are_filled_flat() {
    for n in [1, 3, 12] {
        // Without its whole top, which are the triangles from 2n² on.
        let mut open_box = cube(n);
        open_box.drain(2 * n * n..4 * n * n);
        let (part, repair) = mend(&open_box);
        whole(&part, 1.0, 1);
        assert_eq!((repair.holes, repair.cracks, repair.places.len()), (1, 0, 4 * n));
        close(repair.hole_area, 1.0, 1e-6);
        assert_eq!(part.faces(30.0).unwrap().areas.len(), 6);
        let mut a = areas(&part);
        a.sort_by(f64::total_cmp);
        // Many points lie in line there, which makes no triangle without an area.
        assert!(areas(&part).iter().all(|a| *a > 0.1 / (n * n) as f64));
    }
    // One triangle of a ball: hardly less volume than before.
    let mut ball = sphere([0.0; 3], 3.0, 20);
    let volume = open("", &binary(&ball)).unwrap().report.volume.unwrap();
    ball.remove(300);
    let (part, repair) = mend(&ball);
    whole(&part, volume, 1);
    assert_eq!(repair.holes, 1);
}

#[test]
fn a_missing_ring_leaves_the_bore_open() {
    for n in [24, 90] {
        let [outside, bore, top, bottom] = tube(2.0, 5.0, 4.0, n);
        let volume = cylinder_size(5.0, 4.0, n).0 - cylinder_size(2.0, 4.0, n).0;
        whole(
            &open(
                "",
                &binary(&[outside.clone(), bore.clone(), top, bottom.clone()].concat()),
            )
            .unwrap(),
            volume,
            1,
        );
        let mut broken = [outside, bore, bottom].concat();
        let (part, repair) = mend(&broken);
        whole(&part, volume, 1);
        assert_eq!((repair.holes, part.faces(30.0).unwrap().areas.len()), (1, 4));

        // A pin in the bore, without its top as well: a hole of its own.
        let mut pin = cylinder(1.0, 4.0, n);
        let near_top = |t: &Triangle| t.iter().all(|p| p[2] == 4.0);
        pin.retain(|t| !near_top(t));
        broken.extend(pin);
        let (part, repair) = mend(&broken);
        whole(&part, volume + cylinder_size(1.0, 4.0, n).0, 2);
        assert_eq!(repair.holes, 2);
    }
}

/// The shorter filling would lie on the triangles that are left.
#[test]
fn a_filling_does_not_repeat_what_is_there() {
    let [a, b, c, d] = [[0.0, 0.0, 0.0], [4.0, 0.0, 0.0], [2.0, 1.0, 0.5], [2.0, -1.0, 0.5]];
    let all = [[a, b, c], [a, d, b], [a, c, d], [b, d, c]];
    let volume = open("", &binary(&all)).unwrap().report.volume.unwrap();
    for left in [[0, 1], [2, 3]] {
        let (part, repair) = mend(&left.map(|t| all[t]));
        whole(&part, volume, 1);
        assert_eq!(repair.holes, 1);
    }
}

#[test]
fn an_l_shaped_hole_stays_in_its_corner() {
    // A cube without one of its eight quarters along z, open at the top.
    let mut l = Vec::new();
    let corners = [[0.0, 0.0], [2.0, 0.0], [2.0, 1.0], [1.0, 1.0], [1.0, 2.0], [0.0, 2.0]];
    for i in 0..6 {
        let ([ax, ay], [bx, by]) = (corners[i], corners[(i + 1) % 6]);
        l.extend(patch(2, 1, |u, v| [ax + (bx - ax) * u, ay + (by - ay) * u, v]));
    }
    let (part, repair) = mend(&l);
    whole(&part, 3.0, 1);
    assert_eq!(repair.holes, 2);
    close(repair.hole_area, 6.0, 1e-6);
}

#[test]
fn a_seam_with_a_small_gap_or_other_points_is_closed() {
    for scale in [1e-3, 1.0, 1e4] {
        // The top is a little too high.
        let mut lifted = cuboid([0.0; 3], [scale; 3], 4);
        for t in &mut lifted[32..64] {
            t.iter_mut().for_each(|p| p[2] += 5e-5 * scale);
        }
        assert_eq!(defects(&lifted), 32);
        let (part, repair) = mend(&lifted);
        let volume = part.report.volume.unwrap();
        close(volume, scale * scale * scale, 1e-4);
        assert_eq!((repair.joined, repair.holes, part.report.bodies), (16, 0, 1));
    }
    // The top has twice as many points along its rim as the sides have.
    let mut uneven = cube(2);
    uneven.splice(8..16, cube(4).drain(32..64));
    assert!(defects(&uneven) > 0);
    let (part, repair) = mend(&uneven);
    whole(&part, 1.0, 1);
    assert_eq!((repair.holes, repair.cracks), (0, 8));
}

#[test]
fn bodies_that_touch_at_edges_are_separated() {
    for n in [1, 2, 5] {
        let two = [cube(n), cuboid([1.0, 1.0, 0.0], [1.0; 3], n)].concat();
        assert_eq!(defects(&two), n);
        let (part, repair) = mend(&two);
        whole(&part, 2.0, 2);
        assert_eq!((repair.separated, repair.places.len()), (n, 4 * n));

        // The same edge between two hollows is one body.
        let hollows: Vec<Triangle> = two.iter().map(|t| t.map(|p| p.map(|x| x + 1.0))).collect();
        let block = [cuboid([0.0; 3], [4.0; 3], n), turned(&hollows)].concat();
        let (part, _) = mend(&block);
        close(part.report.volume.unwrap(), 62.0, 1e-5);
        assert_eq!(part.report.crowded_edges.len(), 0);
    }
    // Faces on each other, cut into other triangles: they share the four edges around, and the bodies stay two.
    let mut other = cuboid([1.0, 0.0, 0.0], [1.0; 3], 1);
    for t in &mut other {
        if t.iter().all(|p| p[0] == 1.0) {
            t.iter_mut().for_each(|p| p[1] = 1.0 - p[1]);
            t.swap(1, 2);
        }
    }
    let two = [cube(1), other].concat();
    assert_eq!(defects(&two), 4);
    let (part, repair) = mend(&two);
    whole(&part, 2.0, 2);
    assert_eq!(repair.separated, 4);
    // Each is a cube, not one the shell around both and the other the faces between them.
    close(volume_with(&part, 0), 1.0, 1e-5);
}

#[test]
fn bodies_with_a_common_face_become_one() {
    let two = [cube(3), cuboid([1.0, 0.0, 0.0], [1.0; 3], 3)].concat();
    let (part, repair) = mend(&two);
    whole(&part, 2.0, 1);
    assert_eq!(repair.removed, 36);
}

#[test]
fn what_has_no_clear_answer_stays() {
    // A wall inside a box: which side belongs to it, or whether it goes, nobody knows.
    let mut two = [cube(1), cuboid([1.0, 0.0, 0.0], [1.0; 3], 1)].concat();
    let wall = |t: &Triangle| t.iter().all(|p| p[0] == 1.0);
    let first = two.iter().position(wall).unwrap();
    let mut n = 0;
    two.retain(|t| {
        n += 1;
        !wall(t) || n <= first + 2
    });
    let (part, repair) = mend(&two);
    assert_eq!((part.report.crowded_edges.len(), repair), (4, Repair::default()));

    // A sheet is not a part.
    let sheet = patch(4, 4, |u, v| [u, v, 0.0]);
    let (part, repair) = mend(&sheet);
    assert_eq!((part.report.open_edges.len(), repair), (16, Repair::default()));
    let (part, _) = mend(&[sheet.clone(), turned(&sheet)].concat());
    assert_eq!(part.surface.triangles.len(), 64);
}

#[test]
fn the_order_of_triangles_does_not_matter() {
    let mut random = Random(3);
    let [outside, bore, _, bottom] = tube(2.0, 5.0, 4.0, 40);
    let mut broken = [outside, bore, bottom].concat();
    broken.extend_from_within(..3);
    broken.extend(cuboid([10.0, 0.0, 0.0], [1.0; 3], 2));
    broken.extend(cuboid([11.0, 1.0, 0.0], [1.0; 3], 2));
    let (first, _) = mend(&broken);
    for _ in 0..10 {
        random.shuffle(&mut broken);
        let (part, repair) = mend(&broken);
        whole(&part, first.report.volume.unwrap(), 3);
        assert_eq!((repair.removed, repair.holes, repair.separated), (3, 1, 2));
    }
}

#[test]
fn faces_of_a_cad_model_stay_with_their_triangles() {
    let triangles = cube(2);
    let points = triangles.concat();
    let numbers: Vec<[u32; 3]> = (0..40).map(|t| [3 * t, 3 * t + 1, 3 * t + 2]).collect();
    let faces = (0..40).map(|t| t / 8).collect();
    let part = mended(OpenFile::from_step(&points, &numbers, faces).unwrap());
    whole(&part, 1.0, 1);
    let faces = part.faces(30.0).unwrap();
    assert_eq!(faces.areas.len(), 6);
    faces.areas.iter().for_each(|a| close(*a, 1.0, 1e-9));
}

/// A mesh file keeps its surface, which belongs to its cells.
#[test]
fn a_mesh_is_left_alone() {
    let bytes = bricks([2, 2, 2], Cut::Hexahedra, false, |p| p);
    let part = mended(OpenFile::new("box.vtk", bytes).unwrap());
    assert_eq!(part.repair, None);
}
