//! Parts turned in steps of 90° while they are opened.

mod support;

use support::*;
use topo_core::job::JobError;
use topo_geom::{OpenFile, Part};

const BOX_VTK: &str = "# vtk DataFile Version 3.0\na box\nASCII\nDATASET UNSTRUCTURED_GRID\nPOINTS 8 double\n\
0 0 0  1 0 0  1 2 0  0 2 0  0 0 5  1 0 5  1 2 5  0 2 5\nCELLS 1 9\n8 0 1 2 3 4 5 6 7\nCELL_TYPES 1\n12\n";

fn turned(name: &str, bytes: &[u8], axes: [f64; 3]) -> Result<Part, JobError> {
    let mut job = OpenFile::new(name, bytes.to_vec())?;
    job.turn(axes)?;
    read(job)
}

/// All 48 ways to put the axes, with whether they keep left and right apart.
fn ways() -> Vec<([f64; 3], bool)> {
    let orders = [[1, 2, 3], [2, 3, 1], [3, 1, 2], [1, 3, 2], [3, 2, 1], [2, 1, 3]];
    (0..48)
        .map(|n| {
            let axes = [0, 1, 2].map(|d| f64::from(orders[n / 8][d]) * if n >> d & 1 == 1 { -1.0 } else { 1.0 });
            (axes, (n / 8 < 3) == (axes.iter().product::<f64>() > 0.0))
        })
        .collect()
}

#[test]
fn a_turn_moves_only_the_points() {
    // One corner lies in the origin, so a coordinate that changes its sign could become -0.
    let stl = binary(&cuboid([0.0; 3], [1.0, 2.0, 5.0], 2));
    for (name, bytes) in [("", stl.as_slice()), ("box.vtk", BOX_VTK.as_bytes())] {
        let before = open(name, bytes).unwrap();
        for (axes, _) in ways().into_iter().filter(|(_, turns)| *turns) {
            let after = turned(name, bytes, axes).unwrap();
            let expected = |points: &[[f64; 3]]| -> Vec<[u64; 3]> {
                let at = |p: &[f64; 3], axis: f64| p[axis.abs() as usize - 1] * axis.signum() + 0.0;
                points.iter().map(|p| axes.map(|axis| at(p, axis).to_bits())).collect()
            };
            let bits = |points: &[[f64; 3]]| -> Vec<[u64; 3]> { points.iter().map(|p| p.map(f64::to_bits)).collect() };
            assert_eq!(
                bits(&after.surface.points),
                expected(&before.surface.points),
                "{axes:?}"
            );
            assert_eq!(after.surface.triangles, before.surface.triangles);
            assert_eq!(after.faces(30.0).unwrap(), before.faces(30.0).unwrap());
            for d in 0..3 {
                let size = [1.0, 2.0, 5.0][axes[d].abs() as usize - 1];
                let ends = if axes[d] < 0.0 { (-size, 0.0) } else { (0.0, size) };
                assert_eq!((after.report.min[d], after.report.max[d]), ends);
            }
            assert_eq!(after.report.volume, before.report.volume);
            assert_eq!(after.volume.is_some(), before.volume.is_some());
            if let (Some(a), Some(b)) = (&after.volume, &before.volume) {
                assert_eq!(bits(&a.mesh.points), expected(&b.mesh.points));
                assert_eq!(a.mesh.nodes, b.mesh.nodes);
            }
        }
    }
}

#[test]
fn only_turns_are_accepted() {
    let bytes = binary(&cuboid([0.0; 3], [1.0; 3], 1));
    let accepted: Vec<_> = ways()
        .into_iter()
        .filter(|(axes, _)| turned("", &bytes, *axes).is_ok())
        .collect();
    assert_eq!(accepted.len(), 24);
    assert!(accepted.iter().all(|(_, turns)| *turns));
    for axes in [
        [1.0, 1.0, 2.0],
        [0.0, 1.0, 2.0],
        [1.0, 2.0, 4.0],
        [1.5, 2.0, 3.0],
        [f64::NAN, 2.0, 3.0],
    ] {
        assert!(
            matches!(turned("", &bytes, axes), Err(JobError::BadInput(_))),
            "{axes:?}"
        );
    }
}

#[test]
fn a_step_part_and_a_mended_one_turn_as_well() {
    let cube = cuboid([0.0; 3], [1.0, 2.0, 5.0], 1);
    let numbers: Vec<u32> = (0..36).collect();
    let step = || {
        OpenFile::from_step(
            cube.as_flattened(),
            numbers.as_chunks().0,
            (0..12).map(|t| t / 4).collect(),
        )
        .unwrap()
    };
    let broken = binary(&cube[1..]);
    let mended = || {
        let mut job = OpenFile::new("", broken.clone()).unwrap();
        job.mend();
        job
    };
    for job in [&step as &dyn Fn() -> OpenFile, &mended] {
        let mut turned = job();
        turned.turn([1.0, -3.0, 2.0]).unwrap();
        let (before, after) = (read(job()).unwrap(), read(turned).unwrap());
        assert_eq!(
            (after.report.min, after.report.max),
            ([0.0, -5.0, 0.0], [1.0, 0.0, 2.0])
        );
        assert_eq!(after.surface.triangles, before.surface.triangles);
        assert_eq!(after.faces(30.0).unwrap(), before.faces(30.0).unwrap());
        assert_eq!(after.repair, before.repair);
    }
}
