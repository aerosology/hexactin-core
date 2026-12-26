//! Hexahedra that follow the faces of a part: rows along flat faces, rings around holes and round faces.
//!
//! There is no such mesh for every part. Two kinds are recognized, in any position: walls of round tubes with holes
//! across them (`tube.rs`), and parts of flat faces and cylinders along three directions at right angles (`blocks.rs`).
//! Everything else is refused with the reason, and so is a mesh that does not fill the part.

mod blocks;
mod rows;
mod shapes;
mod tube;

use crate::mesh::{Element, Raw};
use crate::place::tree::Tree;
use crate::place::zone::distance;
use crate::scan::bad;
use crate::vector::{Vec3, add, bounds, cross, dot, length, scale, sub};
use crate::{Part, Surface, surface};
use shapes::shapes;
use std::cell::Cell;
use std::collections::BTreeMap;
use topo_core::discretization::CellKind;
use topo_core::job::{Context, JobError};

/// More cells than the solver could take.
const MOST_CELLS: f64 = 1e6;
/// How far the volume may be off, as a share: round faces have flat sides, and narrow faces are left out.
const VOLUME: f64 = 0.03;
/// Of the worst corner of a cell; 1 is a right angle, 0 is flat.
const WORST: f64 = 0.1;

pub struct Fitted {
    /// With the mesh, and with the faces of the part it was made from: each keeps its number unless one is left out.
    pub part: Part,
    /// For each of its triangles the one of the original part that it lies on.
    pub lies_on: Vec<u32>,
    /// How far the worst corner of a cell is from a right angle: 1 is one, 0 is flat.
    pub worst: f64,
    /// Volume of the mesh as a share of that of the part.
    pub volume: f64,
    /// Share of the surface in chamfers and roundings narrower than a cell, which the mesh leaves out.
    pub left_out: f64,
}

/// Corners of hexahedra, the first four around one side and the others opposite.
#[derive(Default)]
struct Cells {
    points: Vec<Vec3>,
    cells: Vec<[u32; 8]>,
}

/// A mesh for the part with cells of about `size`. `angle` separates its faces, as in [`Part::faces`].
pub fn body_fitted(part: &Part, angle: f64, size: f64, cx: &Context<'_>) -> Result<Fitted, JobError> {
    if !(size.is_finite() && size > 0.0) {
        return bad(format!("the size of the cells must be positive, not {size}"));
    }
    if part.volume.is_some() {
        return bad("the file already brings a mesh of its own");
    }
    let Some(volume) = part.report.volume else {
        return bad("a mesh along the surface needs a closed surface");
    };
    if part.report.bodies != 1 {
        return bad("a mesh along the surface needs a part in one piece");
    }
    if volume / (size * size * size) > MOST_CELLS {
        return bad("the cells are too small for this part");
    }
    let faces = part.faces(angle)?;
    // Lengths in hundredths of the part, so that no unit and no place matters.
    let (min, max) = bounds(&part.surface.points);
    let extent = (0..3).fold(0.0f64, |m, d| m.max(max[d] - min[d]));
    if size >= extent {
        return bad("the cells are larger than the part");
    }
    let unit = extent / 100.0;
    let scaled = Surface {
        points: part
            .surface
            .points
            .iter()
            .map(|p| scale(sub(*p, min), 1.0 / unit))
            .collect(),
        triangles: part.surface.triangles.clone(),
    };
    let size = size / unit;
    let no = |why: String| JobError::BadInput(format!("no mesh along the surface of this part: {why}"));
    let found = shapes(&scaled, &faces, size).map_err(no)?;
    let made = match tube::Tube::find(&found) {
        Some(tube) => tube.and_then(|tube| tube.mesh(&scaled, size)),
        None => blocks::mesh(&scaled, &found, size, cx),
    };
    let made = made.map_err(no)?;
    cx.check_cancelled()?;

    // No side lies on what is left out: beside a chamfer the whole end belongs to its face.
    let narrow = |t: &u32| found.narrow[faces.of_triangle[*t as usize] as usize];
    let kept: Vec<u32> = (0..scaled.triangles.len() as u32).filter(|t| !narrow(t)).collect();
    let tree = Tree::new(kept.len(), &|i| corners(&scaled, kept[i as usize]), cx)?;
    let worst = made.cells.iter().map(|c| quality(&made.points, c)).fold(1.0, f64::min);
    let mut raw = Raw::default();
    raw.points = made.points.iter().map(|p| add(scale(*p, unit), min)).collect();
    if worst < WORST {
        return Err(no(format!("a cell would be too distorted ({worst:.2})")));
    }
    for cell in &made.cells {
        raw.add(Element::Cell(CellKind::Hexahedron), cell)?;
    }
    drop(made);
    let (mut own, volumes) = raw.finish(cx)?;
    let (report, links) = surface::examine(&mut own, 0, Some(&volumes.side_of_triangle), cx)?;
    let share = report.volume.unwrap_or(0.0) / volume;
    if (share - 1.0).abs() > VOLUME {
        return Err(no(format!(
            "a mesh of this size would have {:.0} % of its volume",
            100.0 * share
        )));
    }

    // Each side belongs to the face of the part it lies on.
    let mut lies_on = vec![];
    for sides in (0..own.triangles.len())
        .collect::<Vec<_>>()
        .chunk_by(|a, b| volumes.side_of_triangle[*a] == volumes.side_of_triangle[*b])
    {
        let points = sides
            .iter()
            .flat_map(|t| own.triangles[*t])
            .map(|p| own.points[p as usize]);
        let middle = scale(points.fold([0.0; 3], add), 1.0 / (3 * sides.len()) as f64);
        let middle = scale(sub(middle, min), 1.0 / unit);
        let nearest = Cell::new((f64::INFINITY, 0));
        let off = tree.nearest(middle, &|i| {
            let t = kept[i as usize];
            let off = distance(middle, corners(&scaled, t));
            if (off, t) < nearest.get() {
                nearest.set((off, t));
            }
            off
        });
        if off > 0.5 * size {
            return Err(no("the mesh would leave its surface".into()));
        }
        lies_on.extend(sides.iter().map(|_| nearest.get().1));
    }
    let names: Vec<u32> = lies_on.iter().map(|t| faces.of_triangle[*t as usize]).collect();
    if let Some(lost) = (0..faces.areas.len()).find(|f| !found.narrow[*f] && !names.contains(&(*f as u32))) {
        return Err(no(format!(
            "the mesh would miss a face with {:.1} % of the surface",
            100.0 * faces.areas[lost] / part.report.area
        )));
    }
    let narrow = faces.areas.iter().zip(&found.narrow).filter(|(_, narrow)| **narrow);
    let left_out = narrow.map(|(area, _)| area).fold(0.0, |sum, area| sum + area) / part.report.area;
    Ok(Fitted {
        part: Part {
            format: part.format,
            surface: own,
            report: crate::Report {
                unit: part.report.unit,
                ..report
            },
            volume: Some(volumes),
            repair: None,
            links,
            cad_faces: Some(names),
        },
        lies_on,
        worst,
        volume: share,
        left_out,
    })
}

fn corners(surface: &Surface, t: u32) -> [Vec3; 3] {
    surface.triangles[t as usize].map(|p| surface.points[p as usize])
}

fn normalized(a: Vec3) -> Vec3 {
    scale(a, 1.0 / length(a))
}

/// The smallest volume that the edges of a corner span, as a share of a box from edges as long. Below 0 where a corner
/// is turned inside out.
fn quality(points: &[Vec3], cell: &[u32; 8]) -> f64 {
    const EDGES: [[usize; 3]; 8] = [
        [1, 3, 4],
        [2, 0, 5],
        [3, 1, 6],
        [0, 2, 7],
        [7, 5, 0],
        [4, 6, 1],
        [5, 7, 2],
        [6, 4, 3],
    ];
    let at = |i: usize| points[cell[i] as usize];
    let corners: [f64; 8] = std::array::from_fn(|i| {
        let [a, b, c] = EDGES[i].map(|j| sub(at(j), at(i)));
        let box_of = length(a) * length(b) * length(c);
        if box_of > 0.0 {
            dot(cross(a, b), c) / box_of
        } else {
            0.0
        }
    });
    let turned = if corners.iter().sum::<f64>() < 0.0 { -1.0 } else { 1.0 };
    corners.iter().map(|c| turned * c).fold(1.0, f64::min)
}

/// Numbers for points; those closer than rounding are one.
#[derive(Default)]
struct Numbers {
    points: Vec<Vec3>,
    by_place: BTreeMap<[i64; 3], u32>,
}

impl Numbers {
    /// In hundredths of the part
    const NEAR: f64 = 1e-4;

    fn of(&mut self, p: Vec3) -> u32 {
        // Points that are one lie in the same box or, close to its border, in the next one.
        let boxes = |d: usize| {
            let x = p[d] / Self::NEAR;
            [(x - 0.25).floor() as i64, (x + 0.25).floor() as i64]
        };
        let [x, y, z] = [0, 1, 2].map(boxes);
        for i in 0..8 {
            if let Some(n) = self.by_place.get(&[x[i & 1], y[i >> 1 & 1], z[i >> 2]]) {
                return *n;
            }
        }
        let n = self.points.len() as u32;
        self.points.push(p);
        self.by_place.insert(p.map(|x| (x / Self::NEAR).floor() as i64), n);
        n
    }
}

/// Moves each point towards the middle of its neighbors, `rounds` times by half the way. `change` turns the
/// differences to the neighbors' mean into the step that is allowed.
fn even_out(
    points: &mut [Vec3],
    edges: &[[u32; 2]],
    rounds: usize,
    difference: impl Fn(Vec3, Vec3) -> Vec3,
    allow: impl Fn(usize, Vec3) -> Vec3,
) {
    for _ in 0..rounds {
        let mut sums = vec![([0.0; 3], 0.0); points.len()];
        for [a, b] in edges {
            for (from, to) in [(*a, *b), (*b, *a)] {
                let (sum, count) = &mut sums[from as usize];
                *sum = add(*sum, difference(points[from as usize], points[to as usize]));
                *count += 1.0;
            }
        }
        for (i, (point, (sum, count))) in points.iter_mut().zip(sums).enumerate() {
            if count > 0.0 {
                *point = add(*point, allow(i, scale(sum, 0.5 / count)));
            }
        }
    }
}

fn unique_edges(edges: impl Iterator<Item = [u32; 2]>) -> Vec<[u32; 2]> {
    let mut edges: Vec<_> = edges.map(|[a, b]| [a.min(b), a.max(b)]).collect();
    edges.sort_unstable();
    edges.dedup();
    edges
}

/// Points `from` to `to` with `count` stretches between them.
fn spaced(from: f64, to: f64, count: usize) -> impl Iterator<Item = f64> {
    (0..=count).map(move |i| {
        if i == count {
            to
        } else {
            from + (to - from) * i as f64 / count as f64
        }
    })
}

/// The lines `ends` with `counts` cells between each two.
fn divided(lines: &[f64], counts: &[usize]) -> Vec<f64> {
    let mut all = vec![lines[0]];
    for (ends, count) in lines.windows(2).zip(counts) {
        all.extend(spaced(ends[0], ends[1], *count).skip(1));
    }
    all
}

/// The border of a block between the lines `u` and `v`, counterclockwise from its corner at the end of `u` and the start
/// of `v`.
fn border(u: &[f64], v: &[f64]) -> Vec<[f64; 2]> {
    let (m, n) = (u.len() - 1, v.len() - 1);
    let mut points: Vec<[f64; 2]> = v[..n].iter().map(|y| [u[m], *y]).collect();
    points.extend(u[1..].iter().rev().map(|x| [*x, v[n]]));
    points.extend(v[1..].iter().rev().map(|y| [u[0], *y]));
    points.extend(u[..m].iter().map(|x| [*x, v[0]]));
    points
}

/// Angle of point `i` of a ring with four times `side` points that faces [`border`].
fn around(i: usize, side: usize) -> f64 {
    use std::f64::consts::FRAC_PI_2;
    FRAC_PI_2 * (i as f64 / side as f64 - 0.5)
}

fn between(a: [f64; 2], b: [f64; 2], share: f64) -> [f64; 2] {
    [a[0] + (b[0] - a[0]) * share, a[1] + (b[1] - a[1]) * share]
}

fn far(a: [f64; 2], b: [f64; 2]) -> f64 {
    let (x, y) = (a[0] - b[0], a[1] - b[1]);
    (x * x + y * y).sqrt()
}

/// The quadrilaterals between neighboring rings.
fn ringed(rings: &[Vec<[f64; 2]>]) -> impl Iterator<Item = [[f64; 2]; 4]> {
    rings.windows(2).flat_map(|pair| {
        let count = pair[0].len();
        (0..count).map(move |i| {
            let next = (i + 1) % count;
            [pair[0][i], pair[1][i], pair[1][next], pair[0][next]]
        })
    })
}

/// A length in cells of `size`, without what single precision in a file adds: it must not decide where a length lies
/// just between two choices.
fn in_cells(long: f64, size: f64) -> f64 {
    (long / size * 1e3).round() / 1e3
}

/// Width of a block beyond its cylinder, with `room` beside it. Two blocks meet halfway rather than leave a gap too
/// narrow for a cell.
fn block_width(room: f64, size: f64) -> f64 {
    const RINGS: f64 = 1.5;
    if in_cells(room, size) <= RINGS + 0.3 {
        room
    } else {
        RINGS * size
    }
}

/// How many cells of `size` fit best, at least one.
fn count(long: f64, size: f64) -> usize {
    (in_cells(long, size).round() as usize).max(1)
}
