//! Hexahedra that follow the faces of a part: rows along flat faces, rings around holes and round faces.
//!
//! Three kinds of parts get rows throughout, in any position: walls of round tubes with holes across them (`tube.rs`),
//! parts of flat faces and cylinders along three directions at right angles (`blocks.rs`), and flat parts with any outline
//! (`plate`). All others get cubes inside and a layer along the surface (`overlay.rs`). A mesh that does not fill the part is refused with the reason.

mod blocks;
mod ledges;
mod mirror;
mod overlay;
mod plate;
mod rows;
mod shapes;
mod skin;
mod smooth;
mod tube;
mod voxels;

use crate::mesh::{Element, Raw};
use crate::place::tree::Tree;
use crate::place::zone::distance;
use crate::scan::bad;
use crate::vector::{Vec3, add, bounds, cross, dot, length, scale, sub};
use crate::{Faces, Part, Surface, surface};
use shapes::shapes;
use std::cell::Cell;
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
use topo_core::discretization::CellKind;
use topo_core::job::{Context, JobError};
use topo_core::pool::Parts;

/// In the volume of the part. The mesher takes about 700 bytes for each (measured), of the 4 GB that a browser gives a
/// page. The solver needs more, but with a symmetry only for a share of them.
const MOST_CELLS: f64 = 3e6;
/// How far the volume may be off, as a share: round faces have flat sides, and narrow faces are left out.
const VOLUME: f64 = 0.03;
/// Share of the sides that may be off by more than half a cell.
const AWAY: f64 = 0.01;
/// How far mesh and part may be from each other, in cells, where the mesh has to be close; then the same for a few points,
/// such as the tip of a sharp edge, and for even fewer. A fold is farther away.
const CLOSE: [f64; 3] = [0.6, 0.9, 2.0];
/// The same for a result and its image.
const SAME: [f64; 3] = [0.1, 0.5, 0.5];
/// Shares of the points that may be farther away than the first and than the second of these distances
pub(crate) type Few = [f64; 2];
pub(crate) const FEW: Few = [1e-3, 0.0];
/// Between the faces of a result, in degrees. Its free surface is rough, and a smaller angle would cut it into many faces.
const ANGLE_OF_RESULT: f64 = 60.0;
/// Of the worst corner of a cell; 1 is a right angle, 0 is flat.
const WORST: f64 = 0.1;
const OFF: &str = "no mesh along the surface of this part: the mesh would leave its surface; smaller cells may help";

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
#[derive(Clone, Default)]
struct Cells {
    points: Vec<Vec3>,
    cells: Vec<[u32; 8]>,
}

/// The outer sides of [`Cells`], each with the face of the part it lies on.
#[derive(Clone)]
struct Sides {
    corners: Vec<[u32; 4]>,
    faces: Vec<u32>,
}

#[derive(Clone, Copy, PartialEq)]
enum Kind {
    Any,
    /// Close to the part everywhere but for this share of the points
    Close {
        few: Few,
    },
    /// A single layer
    Flat,
}

/// A mesh for the part with cells of about `size`. Where the part is mirrored across one of
/// the directions of its rows, the mesh is as well, with borders between cells on the plane. `angle` separates its faces, as in [`Part::faces`].
pub fn body_fitted(part: &Part, angle: f64, size: f64, cx: &Context<'_>) -> Result<Fitted, JobError> {
    fit(part, angle, size, Kind::Any, [None; 3], cx)
}

/// The same with a single layer across the thickness of a flat part, as a plane problem needs it. Its rows follow the outline.
pub fn flat_fitted(part: &Part, angle: f64, size: f64, cx: &Context<'_>) -> Result<Fitted, JobError> {
    fit(part, angle, size, Kind::Flat, [None; 3], cx)
}

/// The same for the surface of a result, whose walls may be only two cells thick: holes get no rows of their own, which
/// could break such a wall. A mesh is refused where it is farther than [`CLOSE`] from the part or the part from it, but for
/// a share `few` of its points. The mesh falls onto itself across the planes `x`, `y` or `z` = `mirrors`, which the result has to do
/// nearly, see [`is_nearly_mirrored`].
pub fn closely_fitted(
    result: &Part,
    size: f64,
    mirrors: [Option<f64>; 3],
    few: Few,
    cx: &Context<'_>,
) -> Result<Fitted, JobError> {
    fit(result, ANGLE_OF_RESULT, size, Kind::Close { few }, mirrors, cx)
}

/// Whether a result is the same on both sides of a plane normal to the `axis`, but for much less than a cell: its
/// triangles differ even where its densities do not.
pub fn is_nearly_mirrored(
    result: &Surface,
    axis: usize,
    at: f64,
    size: f64,
    cx: &Context<'_>,
) -> Result<bool, JobError> {
    let mut image = result.clone();
    image.points.iter_mut().for_each(|p| p[axis] = 2.0 * at - p[axis]);
    is_close(result, &image, SAME.map(|x| x * size), FEW, &|_| false, cx)
}

/// `mirrors` as in [`closely_fitted`]
fn fit(
    part: &Part,
    angle: f64,
    size: f64,
    kind: Kind,
    mirrors: [Option<f64>; 3],
    cx: &Context<'_>,
) -> Result<Fitted, JobError> {
    let close = match kind {
        Kind::Close { few } => Some(few),
        _ => None,
    };
    if !(size.is_finite() && size > 0.0) {
        return bad(format!("the size of the cells must be positive, not {size}"));
    }
    if part.volume.is_some() {
        return bad("the file already brings a mesh of its own");
    }
    let Some(volume) = part.report.volume else {
        return bad("a mesh along the surface needs a closed surface");
    };
    // A hollow counts as a body.
    if part.report.bodies != 1 && close.is_none() {
        return bad("a mesh along the surface needs a part in one piece");
    }
    // How many a single layer has does not depend on its thickness; the mesher for plates looks at that.
    if kind != Kind::Flat && volume / (size * size * size) > MOST_CELLS {
        return bad("the cells are too small for this part");
    }
    let faces = part.faces(angle)?;
    let named = faces.of_triangle.clone();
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
    let known = std::array::from_fn(|d| mirrors[d].map(|at| (at - min[d]) / unit));
    let found = shapes(&scaled, &faces, size);
    let origin = Origin {
        part,
        faces: &faces,
        named: &named,
        scaled: &scaled,
        min,
        unit,
        size,
        close,
    };
    // Borders on the mirror planes of the part first; they can be what makes a cell too thin.
    const TRIES: [bool; 2] = [true, false];
    if found.other.is_none() && kind != Kind::Flat {
        for mirrored in TRIES {
            let made = match tube::Tube::find(&found) {
                Some(tube) => tube.and_then(|tube| tube.mesh(&scaled, mirrored, size, cx)),
                None => blocks::mesh(&scaled, &found, mirrored, size, cx),
            };
            cx.check_cancelled()?;
            if let Ok(made) = made {
                match origin.fitted(made, None, &found.narrow, &found.widths, cx) {
                    Err(JobError::BadInput(_)) => {}
                    done => return done,
                }
            }
        }
    }
    if close.is_none()
        && let Some(plate) = plate::Plate::find(&scaled, &found)
    {
        let layers = (kind == Kind::Flat).then_some(1);
        // No wall is too narrow, for each layer fills it.
        let narrow = vec![false; faces.areas.len()];
        if let Some(made) = plate.mesh(&scaled, crate::angle::cos(angle.to_radians()), layers, size, cx)? {
            match origin.fitted(made, None, &narrow, &found.widths, cx) {
                Err(JobError::BadInput(_)) => {}
                done => return done,
            }
        }
        if kind == Kind::Flat {
            return bad("the outline is too fine for cells of this size; smaller ones may help");
        }
    } else if kind == Kind::Flat {
        return bad("a single layer of cells needs a flat part of the same thickness throughout");
    }
    let layered = |faces: &Faces, rows: bool, mirrored: bool| {
        let found = shapes(&scaled, faces, size);
        let areas = faces.areas.iter().zip(&found.widths);
        let narrow: Vec<bool> = areas.map(|(area, width)| *area == 0.0 || *width < 0.6 * size).collect();
        let (made, sides) = overlay::mesh(&scaled, faces, &found, &narrow, rows, close, mirrored, known, size, cx)?;
        let origin = Origin { faces, ..origin };
        origin.fitted(made, Some(&sides), &narrow, &found.widths, cx)
    };
    // Cells of this size do not see small roundings: the faces beside them end in an edge.
    let cut = part.links.without_blends(&part.surface, &faces, size * unit)?;
    let mut refused = String::new();
    // The best mesh first; where walls are about as thin as a cell, only a simpler one may fit.
    let whole = (cut.of_triangle != faces.of_triangle).then_some((&faces, false));
    // Along a smoothed surface straight rows leave it more often than they help, and a mesh that cannot be mirrored is
    // no better in one piece.
    let (with_rows, tries) = if close.is_some() {
        (None, &TRIES[..1])
    } else {
        (Some((&cut, true)), &TRIES[..])
    };
    for (faces, rows) in with_rows.into_iter().chain([(&cut, false)]).chain(whole) {
        for &mirrored in tries {
            match layered(faces, rows, mirrored) {
                Err(JobError::BadInput(why)) => refused = why,
                done => return done,
            }
        }
    }
    Err(JobError::BadInput(refused))
}

/// What a mesh was made from. `scaled` and `size` are in hundredths of the part, each `unit` long, from `min` on.
#[derive(Clone, Copy)]
struct Origin<'a> {
    part: &'a Part,
    /// In which the mesh is made
    faces: &'a Faces,
    /// Of the part
    named: &'a [u32],
    scaled: &'a Surface,
    min: Vec3,
    unit: f64,
    size: f64,
    /// If the mesh has to be close to the part: the shares of the points at which it need not
    close: Option<Few>,
}

impl Origin<'_> {
    /// Checks the mesh and finds the triangle under each side: on the face in `sides`, or on the nearest one.
    fn fitted(
        &self,
        made: Cells,
        sides: Option<&Sides>,
        narrow: &[bool],
        widths: &[f64],
        cx: &Context<'_>,
    ) -> Result<Fitted, JobError> {
        let Self {
            part,
            faces,
            named,
            scaled,
            min,
            unit,
            size,
            close,
        } = *self;
        let no = |why: String| JobError::BadInput(format!("no mesh along the surface of this part: {why}"));
        let volume = part.report.volume.unwrap_or(0.0);
        // No side lies on what is left out: beside a chamfer the whole end belongs to its face.
        let face_of = |t: u32| faces.of_triangle[t as usize];
        let kept: Vec<u32> = (0..scaled.triangles.len() as u32)
            .filter(|t| !narrow[face_of(*t) as usize])
            .collect();
        let tree = Tree::new(kept.len(), &|i| corners(scaled, kept[i as usize]), cx)?;
        let worst = match sides {
            Some(_) => upright_quality,
            None => quality,
        };
        let worst = made.cells.iter().map(|c| worst(&made.points, c)).fold(1.0, f64::min);
        let mut raw = Raw::default();
        raw.points = made.points.iter().map(|p| add(scale(*p, unit), min)).collect();
        if worst < WORST {
            return Err(no(format!(
                "a cell would be too distorted ({worst:.2}); another size may help"
            )));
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
                "with cells of this size the mesh would have {:.0} % of its volume; smaller ones may help",
                100.0 * share
            )));
        }

        // Each side belongs to the face of the part it lies on.
        let known: BTreeMap<[u32; 4], u32> = sides
            .iter()
            .flat_map(|s| s.corners.iter().zip(&s.faces))
            .map(|(corners, face)| (sorted(*corners), *face))
            .collect();
        let numbers: Vec<usize> = (0..own.triangles.len()).collect();
        let of_side = |a: &usize, b: &usize| volumes.side_of_triangle[*a] == volumes.side_of_triangle[*b];
        let groups: Vec<&[usize]> = numbers.chunk_by(of_side).collect();
        // Distance and number of the triangle under each side
        let mut under = vec![(f64::INFINITY, 0); groups.len()];
        let parts = Parts::new(&mut under);
        cx.pool.run(groups.len(), 32, &|n| {
            let points = groups[n]
                .iter()
                .flat_map(|t| own.triangles[*t])
                .map(|p| own.points[p as usize]);
            let middle = scale(points.fold([0.0; 3], add), 1.0 / (3 * groups[n].len()) as f64);
            let middle = scale(sub(middle, min), 1.0 / unit);
            let mut nodes: Vec<u32> = groups[n]
                .iter()
                .flat_map(|t| own.triangles[*t])
                .map(|p| volumes.node_of_point[p as usize])
                .collect();
            nodes.sort_unstable();
            nodes.dedup();
            let face = <[u32; 4]>::try_from(nodes).ok().and_then(|n| known.get(&n));
            let nearest = Cell::new((f64::INFINITY, 0));
            tree.nearest(middle, &|i| {
                let t = kept[i as usize];
                if face.is_some_and(|f| *f != face_of(t)) {
                    return f64::INFINITY;
                }
                let off = distance(middle, corners(scaled, t));
                if (off, t) < nearest.get() {
                    nearest.set((off, t));
                }
                off
            });
            // SAFETY: every item has its own element.
            unsafe { parts.part(n, 1)[0] = nearest.get() };
        });
        let away = under.iter().filter(|u| u.0 > 0.5 * size).count();
        let lies_on: Vec<u32> = groups
            .iter()
            .zip(&under)
            .flat_map(|(group, u)| group.iter().map(|_| u.1))
            .collect();
        // A layer may leave its faces in a few places where the part is finer than a cell.
        let most_away = if sides.is_some() {
            AWAY * lies_on.len() as f64 / 2.0
        } else {
            0.0
        };
        if away as f64 > most_away {
            return bad(OFF);
        }
        let near = CLOSE.map(|x| x * size * unit);
        if let Some(few) = close
            && !(is_close(&own, &part.surface, near, few, &|_| false, cx)?
                && is_close(&part.surface, &own, near, few, &|_| false, cx)?)
        {
            return bad(OFF);
        }
        let mut met = vec![false; faces.areas.len()];
        lies_on.iter().for_each(|t| met[face_of(*t) as usize] = true);
        // A strip or a remnant beside a rounding may be missed.
        let few = 4.0 * (size * unit) * (size * unit);
        if let Some(lost) =
            (0..met.len()).find(|f| !narrow[*f] && !met[*f] && widths[*f] > size && faces.areas[*f] > few)
        {
            return Err(no(format!(
                "with cells of this size the mesh would miss a face with {:.1} % of the surface",
                100.0 * faces.areas[lost] / part.report.area
            )));
        }
        let missed = faces.areas.iter().zip(&met).filter(|(_, met)| !**met);
        let left_out = missed.map(|(area, _)| area).fold(0.0, |sum, area| sum + area) / part.report.area;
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
                cad_faces: Some(lies_on.iter().map(|t| named[*t as usize]).collect()),
            },
            lies_on,
            worst,
            volume: share,
            left_out,
        })
    }
}

/// Whether the corners and middles of all triangles of `one`, but for those to `skip`, are within `near` of the other
/// surface: the first distance for all but the first share of `few`, the second for all but the other share, the last for these.
fn is_close(
    one: &Surface,
    other: &Surface,
    near: [f64; 3],
    few: Few,
    skip: &(dyn Fn(Vec3) -> bool + Sync),
    cx: &Context<'_>,
) -> Result<bool, JobError> {
    let tree = Tree::new(other.triangles.len(), &|t| corners(other, t), cx)?;
    let points = one.points.len();
    let count = points + one.triangles.len();
    let most = few.map(|share| (share * count as f64) as usize);
    let off = [AtomicUsize::new(0), AtomicUsize::new(0)];
    let is_over = || off.iter().zip(most).any(|(off, most)| off.load(Relaxed) > most);
    cx.pool.run(count, 256, &|i| {
        if is_over() {
            return;
        }
        let at = if i < points {
            one.points[i]
        } else {
            let [a, b, c] = corners(one, (i - points) as u32);
            scale(add(add(a, b), c), 1.0 / 3.0)
        };
        let within = |limit| tree.any_within(at, limit, &|t| distance(at, corners(other, t)));
        if !skip(at) && !within(near[0]) {
            off[0].fetch_add(1, Relaxed);
            if !within(near[1]) {
                off[1].fetch_add(if within(near[2]) { 1 } else { most[1] + 1 }, Relaxed);
            }
        }
    });
    Ok(!is_over())
}

/// The three neighbors of each corner of a hexahedron, counterclockwise as seen from inside.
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

fn sorted(mut side: [u32; 4]) -> [u32; 4] {
    side.sort_unstable();
    side
}

fn corners(surface: &Surface, t: u32) -> [Vec3; 3] {
    surface.triangles[t as usize].map(|p| surface.points[p as usize])
}

fn normalized(a: Vec3) -> Vec3 {
    scale(a, 1.0 / length(a))
}

/// The smallest volume that the edges of a corner span, as a share of a box from edges as long. Below 0 where a corner
/// is turned inside out.
fn upright_quality(points: &[Vec3], cell: &[u32; 8]) -> f64 {
    corner_shapes(points, cell).into_iter().fold(1.0, f64::min)
}

/// The same for a cell whose corners may be listed the other way around.
fn quality(points: &[Vec3], cell: &[u32; 8]) -> f64 {
    let corners = corner_shapes(points, cell);
    let turned = if corners.iter().sum::<f64>() < 0.0 { -1.0 } else { 1.0 };
    corners.iter().map(|c| turned * c).fold(1.0, f64::min)
}

fn corner_shapes(points: &[Vec3], cell: &[u32; 8]) -> [f64; 8] {
    let at = |i: usize| points[cell[i] as usize];
    std::array::from_fn(|i| {
        let [a, b, c] = EDGES[i].map(|j| sub(at(j), at(i)));
        let box_of = length(a) * length(b) * length(c);
        if box_of > 0.0 {
            dot(cross(a, b), c) / box_of
        } else {
            0.0
        }
    })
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

/// A direction along x, y or z stays free of rounding.
fn tidy(a: Vec3) -> Vec3 {
    match (0..3).find(|d| a[*d].abs() > 1.0 - 1e-9) {
        Some(d) => std::array::from_fn(|i| if i == d { a[d].signum() } else { 0.0 }),
        None => a,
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

#[cfg(test)]
mod tests {
    use super::*;
    use topo_core::job::CancelWord;
    use topo_core::pool::NativePool;

    /// A square of 40 by 40 cells, with points so far from it.
    fn square(off: &[f64]) -> Surface {
        let point = |i: usize| [(i % 41) as f64, (i / 41) as f64, off.get(i).copied().unwrap_or(0.0)];
        let cells = (0..1600).map(|c| (c + c / 40) as u32);
        Surface {
            points: (0..41 * 41).map(point).collect(),
            triangles: cells.flat_map(|a| [[a, a + 1, a + 42], [a, a + 42, a + 41]]).collect(),
        }
    }

    #[test]
    fn a_mesh_may_leave_the_part_in_a_few_points_only() {
        let (pool, cancel) = (NativePool::new(2).unwrap(), CancelWord::new());
        let cx = &Context {
            pool: &pool,
            cancel: &cancel,
            id: 1,
        };
        let within = |off: &[f64], few: Few| is_close(&square(off), &square(&[]), CLOSE, few, &|_| false, cx).unwrap();
        let close = |off: &[f64]| within(off, FEW);
        assert!(close(&[0.55; 100]));
        assert!(close(&[0.8; 2]));
        assert!(!close(&[1.0]));
        assert!(!close(&[0.8; 20]));
        let few = [1e-2, 1e-3];
        assert!(within(&[0.8; 20], few));
        assert!(within(&[1.2; 2], few));
        assert!(!within(&[1.2; 20], few));
        assert!(!within(&[2.5], few));
        let skipped = is_close(&square(&[1.0]), &square(&[]), CLOSE, FEW, &|p| p[2] > 0.9, cx);
        assert!(skipped.unwrap());
    }
}
