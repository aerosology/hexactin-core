//! Shapes whose volume, area and number of faces are known, and the way to read files in a test.
#![allow(dead_code)]

use std::f64::consts::PI;
use std::path::Path;
use topo_core::job::{CancelWord, Context, Job, JobError, Status};
use topo_core::pool::Pool;
use topo_geom::{OpenFile, Part, Surface};

pub type Triangle = [[f64; 3]; 3];

pub fn open(name: &str, bytes: &[u8]) -> Result<Part, JobError> {
    read(OpenFile::new(name, bytes.to_vec())?)
}

pub fn read(mut job: OpenFile) -> Result<Part, JobError> {
    let (pool, cancel) = (Pool::new(), CancelWord::new());
    let cx = Context {
        pool: &pool,
        cancel: &cancel,
        id: 1,
    };
    let mut last = 0.0;
    while job.step(&cx)? == Status::Running {
        assert!(job.fraction() >= last && job.fraction() < 1.0);
        last = job.fraction();
    }
    assert_eq!(job.fraction(), 1.0);
    let part = job.take().expect("a finished job has a part");
    assert!(job.take().is_none());
    Ok(part)
}

pub fn refusal(name: &str, bytes: &[u8]) -> String {
    match open(name, bytes) {
        Ok(_) => panic!("{name} should be refused"),
        Err(JobError::BadInput(what)) => what,
        Err(other) => panic!("{name}: {other}"),
    }
}

pub fn fixture(path: &str) -> Vec<u8> {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    std::fs::read(root.join("../../fixtures").join(path)).unwrap()
}

pub fn file(name: &str) -> Vec<u8> {
    std::fs::read(Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/files").join(name)).unwrap()
}

pub fn binary(triangles: &[Triangle]) -> Vec<u8> {
    let mut out = vec![b' '; 80];
    out[..5].copy_from_slice(b"solid");
    out.extend((triangles.len() as u32).to_le_bytes());
    for t in triangles {
        out.extend([0; 12]);
        for x in t.as_flattened() {
            out.extend((*x as f32).to_le_bytes());
        }
        out.extend([0; 2]);
    }
    out
}

pub fn text(triangles: &[Triangle]) -> Vec<u8> {
    let mut out = String::from("solid a part\r\n");
    for t in triangles {
        out += "  facet normal 0 0 0\r\n    outer loop\r\n";
        for p in t {
            out += &format!("      vertex {:e} {:e} {:e}\r\n", p[0], p[1], p[2]);
        }
        out += "    endloop\r\n  endfacet\r\n";
    }
    (out + "endsolid a part\r\n").into_bytes()
}

/// A flat or bent patch of `n` by `m` quadrilaterals, seen counterclockwise when u leads to the right and v up.
pub fn patch(n: usize, m: usize, at: impl Fn(f64, f64) -> [f64; 3]) -> Vec<Triangle> {
    let p = |i: usize, j: usize| at(i as f64 / n as f64, j as f64 / m as f64);
    let mut out = Vec::new();
    for j in 0..m {
        for i in 0..n {
            let (a, b, c, d) = (p(i, j), p(i + 1, j), p(i + 1, j + 1), p(i, j + 1));
            out.push([a, b, c]);
            out.push([a, c, d]);
        }
    }
    // The poles of a sphere leave triangles without an area.
    out.retain(|t| t[0] != t[1] && t[1] != t[2] && t[2] != t[0]);
    out
}

pub fn cuboid(min: [f64; 3], size: [f64; 3], n: usize) -> Vec<Triangle> {
    let at = |p: [f64; 3]| [0, 1, 2].map(|d| min[d] + size[d] * p[d]);
    [
        patch(n, n, |u, v| at([v, u, 0.0])),
        patch(n, n, |u, v| at([u, v, 1.0])),
        patch(n, n, |u, v| at([u, 0.0, v])),
        patch(n, n, |u, v| at([v, 1.0, u])),
        patch(n, n, |u, v| at([0.0, v, u])),
        patch(n, n, |u, v| at([1.0, u, v])),
    ]
    .concat()
}

/// Point `i` of `n` on a circle; the last one is the first again, bit for bit.
fn on_circle(share: f64) -> (f64, f64) {
    let angle = 2.0 * PI * share.fract();
    (angle.cos(), angle.sin())
}

pub fn cylinder(radius: f64, height: f64, n: usize) -> Vec<Triangle> {
    let at = |u: f64, r: f64, z: f64| {
        let (x, y) = on_circle(u);
        [r * x, r * y, z]
    };
    [
        patch(n, 4, |u, v| at(u, radius, height * v)),
        patch(n, 1, |u, v| at(u, radius * (1.0 - v), height)),
        patch(n, 1, |u, v| at(u, radius * v, 0.0)),
    ]
    .concat()
}

/// The exact volume and area of [`cylinder`].
pub fn cylinder_size(radius: f64, height: f64, n: usize) -> (f64, f64) {
    let n = n as f64;
    let base = n / 2.0 * radius * radius * (2.0 * PI / n).sin();
    (base * height, 2.0 * base + 2.0 * n * radius * (PI / n).sin() * height)
}

pub fn sphere(center: [f64; 3], radius: f64, n: usize) -> Vec<Triangle> {
    patch(2 * n, n, |u, v| {
        let (x, y) = on_circle(u);
        let r = if v == 0.0 || v == 1.0 { 0.0 } else { (PI * v).sin() };
        let z = -(PI * v).cos();
        [
            center[0] + radius * r * x,
            center[1] + radius * r * y,
            center[2] + radius * z,
        ]
    })
}

pub fn turned(triangles: &[Triangle]) -> Vec<Triangle> {
    triangles.iter().map(|t| [t[0], t[2], t[1]]).collect()
}

pub struct Random(pub u64);

impl Random {
    pub fn below(&mut self, n: usize) -> usize {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0.wrapping_mul(0x2545_f491_4f6c_dd1d) >> 33) as usize % n
    }

    pub fn shuffle<T>(&mut self, list: &mut [T]) {
        for i in (1..list.len()).rev() {
            list.swap(i, self.below(i + 1));
        }
    }
}

#[track_caller]
pub fn close(found: f64, exact: f64, relative: f64) {
    assert!(
        (found - exact).abs() <= relative * exact.abs(),
        "{found} is not {exact} within {relative}"
    );
}

/// How a brick of [`bricks`] becomes cells.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Cut {
    Hexahedra,
    /// Two, with the axis along the third direction.
    Prisms,
    /// Six, around a node in the middle.
    Pyramids,
    /// Six, around a diagonal.
    Tetrahedra,
    /// The first three in turn along the first direction.
    Mixed,
}

pub const CUTS: [Cut; 5] = [Cut::Hexahedra, Cut::Prisms, Cut::Pyramids, Cut::Tetrahedra, Cut::Mixed];

/// A VTK file with a box of bricks. `at` moves the points of the unit cube to where they belong; with `ring` the ends
/// of the first direction meet.
pub fn bricks(count: [usize; 3], cut: Cut, ring: bool, at: impl Fn([f64; 3]) -> [f64; 3]) -> Vec<u8> {
    let [nx, ny, nz] = count;
    let row = if ring { nx } else { nx + 1 };
    let mut points = Vec::new();
    for n in 0..row * (ny + 1) * (nz + 1) {
        let i = [n % row, n / row % (ny + 1), n / row / (ny + 1)];
        points.push(at([0, 1, 2].map(|d| i[d] as f64 / count[d] as f64)));
    }
    // The corners as VTK numbers those of a hexahedron; 8 is the middle.
    let cuts = |cut: Cut| -> (u8, &[&[usize]]) {
        match cut {
            Cut::Hexahedra | Cut::Mixed => (12, &[&[0, 1, 2, 3, 4, 5, 6, 7]]),
            Cut::Prisms => (13, &[&[0, 1, 2, 4, 5, 6], &[0, 2, 3, 4, 6, 7]]),
            Cut::Pyramids => (
                14,
                &[
                    &[0, 1, 2, 3, 8],
                    &[4, 7, 6, 5, 8],
                    &[0, 4, 5, 1, 8],
                    &[1, 5, 6, 2, 8],
                    &[2, 6, 7, 3, 8],
                    &[3, 7, 4, 0, 8],
                ],
            ),
            Cut::Tetrahedra => (
                10,
                &[
                    &[0, 1, 2, 6],
                    &[0, 2, 3, 6],
                    &[0, 3, 7, 6],
                    &[0, 7, 4, 6],
                    &[0, 4, 5, 6],
                    &[0, 5, 1, 6],
                ],
            ),
        }
    };
    let mut cells: Vec<(u8, Vec<usize>)> = Vec::new();
    for c in 0..nx * ny * nz {
        let (i, j, k) = (c % nx, c / nx % ny, c / nx / ny);
        let corner = |a: usize, b: usize, c: usize| (i + a) % row + row * (j + b + (ny + 1) * (k + c));
        let own = match cut {
            Cut::Mixed => [Cut::Hexahedra, Cut::Prisms, Cut::Pyramids][i % 3],
            other => other,
        };
        let middle = points.len();
        let nodes = [
            corner(0, 0, 0),
            corner(1, 0, 0),
            corner(1, 1, 0),
            corner(0, 1, 0),
            corner(0, 0, 1),
            corner(1, 0, 1),
            corner(1, 1, 1),
            corner(0, 1, 1),
            middle,
        ];
        if own == Cut::Pyramids {
            let sum = nodes[..8]
                .iter()
                .fold([0.0; 3], |s: [f64; 3], n| [0, 1, 2].map(|d| s[d] + points[*n][d]));
            points.push(sum.map(|x| x / 8.0));
        }
        let (number, parts) = cuts(own);
        cells.extend(parts.iter().map(|p| (number, p.iter().map(|v| nodes[*v]).collect())));
    }
    let mut out = String::from("# vtk DataFile Version 3.0\nbricks\nASCII\nDATASET UNSTRUCTURED_GRID\n");
    out += &format!("POINTS {} double\n", points.len());
    for p in &points {
        out += &format!("{:e} {:e} {:e}\n", p[0], p[1], p[2]);
    }
    let size: usize = cells.iter().map(|c| c.1.len() + 1).sum();
    out += &format!("CELLS {} {size}\n", cells.len());
    for (_, nodes) in &cells {
        out += &nodes.len().to_string();
        nodes.iter().for_each(|n| out += &format!(" {n}"));
        out += "\n";
    }
    out += &format!("CELL_TYPES {}\n", cells.len());
    cells.iter().for_each(|(number, _)| out += &format!("{number}\n"));
    out.into_bytes()
}

pub fn where_all(surface: &Surface, holds: impl Fn([f64; 3]) -> bool) -> Vec<u32> {
    let all = 0..surface.triangles.len() as u32;
    all.filter(|t| {
        surface.triangles[*t as usize]
            .iter()
            .all(|p| holds(surface.points[*p as usize]))
    })
    .collect()
}

/// 20 × 20 around a hole along z. The diagonals of its quadrilaterals all lean the same way, so its triangles are not
/// mirrored.
pub fn tile(middle: f64, radius: f64, height: f64) -> Vec<Triangle> {
    finer_tile(middle, radius, height, 32)
}

/// The hole has so many `sides`.
pub fn finer_tile(middle: f64, radius: f64, height: f64, sides: usize) -> Vec<Triangle> {
    let at = |u: f64, hole: bool, z: f64| {
        let angle = std::f64::consts::TAU * u;
        let (x, y) = (angle.cos(), angle.sin());
        let far = if hole { radius } else { 10.0 / x.abs().max(y.abs()) };
        let rounded = |x: f64| (x * 1e6).round() / 1e6;
        [rounded(middle + far * x), rounded(10.0 + far * y), z]
    };
    [
        patch(sides, 1, |u, v| at(u, v == 1.0, height)),
        patch(sides, 1, |u, v| at(u, v == 0.0, 0.0)),
        turned(&patch(sides, 2, |u, v| at(u, true, height * v))),
        patch(sides, 1, |u, v| at(u, false, height * v)),
    ]
    .concat()
}
