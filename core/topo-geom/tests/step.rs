//! What comes out of a STEP file: triangles that already know their face.

mod support;

use support::*;
use topo_core::job::{CancelWord, Context, Job, JobError, Status};
use topo_core::pool::Pool;
use topo_geom::{Format, OpenFile, Part, Unit};

/// As a STEP reader would hand it over: without shared points, with a face for each triangle.
fn read(triangles: &[Triangle], faces: Vec<u32>) -> Result<Part, JobError> {
    let (pool, cancel) = (Pool::new(), CancelWord::new());
    let cx = Context {
        pool: &pool,
        cancel: &cancel,
        id: 1,
    };
    let numbers: Vec<u32> = (0..3 * triangles.len() as u32).collect();
    let mut job = OpenFile::from_step(triangles.as_flattened(), numbers.as_chunks().0, faces)?;
    while job.step(&cx)? == Status::Running {}
    Ok(job.take().unwrap())
}

#[test]
fn the_faces_are_those_of_the_file_at_every_angle() {
    // A face of a cube is 2 triangles. The first two faces get the same name, and the names have gaps.
    let cube = cuboid([0.0; 3], [1.0; 3], 1);
    let names = [7, 7, 900, 3, 4, 5];
    let part = read(&cube, (0..12).map(|t| names[t / 2]).collect()).unwrap();
    assert_eq!((part.format, part.report.volume), (Format::Step, Some(1.0)));
    for angle in [1.0, 30.0, 180.0] {
        let faces = part.faces(angle).unwrap();
        assert_eq!(faces.of_triangle, [0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4]);
        assert_eq!(faces.areas, [2.0, 1.0, 1.0, 1.0, 1.0]);
        assert_eq!(
            faces.edges.len(),
            12,
            "the first two faces lie opposite, so no edge is between them"
        );
    }
}

#[test]
fn a_tiny_part_is_in_millimeters_as_well() {
    let part = read(&cuboid([0.0; 3], [0.5, 0.4, 0.3], 1), vec![0; 12]).unwrap();
    assert_eq!(part.report.unit, Unit::Millimeter);
}

#[test]
fn a_triangle_without_an_area_takes_its_face_along() {
    let mut cube = cuboid([0.0; 3], [1.0; 3], 1);
    cube.insert(3, [[0.5; 3]; 3]);
    let mut names: Vec<u32> = (0..12).map(|t| t / 2).collect();
    names.insert(3, 99);
    let part = read(&cube, names).unwrap();
    assert_eq!(part.report.dropped, 1);
    let faces = part.faces(30.0).unwrap();
    assert_eq!(faces.of_triangle, [0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5]);
}

#[test]
fn what_does_not_fit_together_is_refused() {
    let cube = cuboid([0.0; 3], [1.0; 3], 1);
    assert!(read(&cube, vec![0; 11]).is_err());
    assert!(read(&[], vec![]).is_err());
    let corners = [[0.0; 3], [1.0, 0.0, 0.0], [0.0, f64::NAN, 0.0]];
    assert!(OpenFile::from_step(&corners, &[[0, 1, 2]], vec![0]).is_err());
    assert!(OpenFile::from_step(&corners[..2], &[[0, 1, 2]], vec![0]).is_err());
}

#[test]
fn two_faces_that_skip_points_of_their_edge_with_the_same_chord_stay_closed() {
    // A wedge whose lower edge bends a little. Both sides beside it skip one of its two inner points, and then both of them, with the same chords.
    let [a, p, q, b] = [[0.0, 0.0, 0.0], [1.0, 0.0, -1e-3], [2.0, 0.0, -1e-3], [3.0, 0.0, 0.0]];
    let [c, d] = [[1.5, 1.0, 2.0], [1.5, -1.0, 2.0]];
    let front = [[a, p, q], [a, q, b], [a, b, c]].map(|[x, y, z]| [y, x, z]);
    let back = [[a, p, q], [a, q, b], [a, b, d]];
    let ends = [[a, d, c], [b, c, d]].map(|[x, y, z]| [x, z, y]);
    let triangles = [front.as_slice(), &back, &ends].concat();
    let part = read(&triangles, vec![0, 0, 0, 1, 1, 1, 2, 3]).unwrap();
    assert_eq!((part.report.crowded_edges.len(), part.surface.triangles.len()), (0, 12));
    let volume = part.report.volume.unwrap();
    assert!((volume - 2.0).abs() < 1e-12, "{volume}");
}
