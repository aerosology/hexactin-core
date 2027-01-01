//! The surface as the computations need it: checked, in an order of its own.

use crate::Surface;
use crate::memory::room_for;
use crate::scan::{bad, usable};
use crate::vector::{Vec3, bounds, cross, length, sub};
use topo_core::discretization::Grid;
use topo_core::job::{Context, JobError, try_vec};

pub struct Shape {
    /// Counterclockwise as seen from outside: a shell that faces inward is a hollow. Sorted by their coordinates, so
    /// that sums do not depend on the order in the file.
    pub triangles: Vec<[Vec3; 3]>,
    /// The number each triangle has in the surface.
    pub ids: Vec<u32>,
    pub min: Vec3,
    pub max: Vec3,
}

impl Shape {
    /// Refuses points that are no numbers, triangles without a point, and a surface that is not closed.
    pub fn new(surface: &Surface, cx: &Context<'_>) -> Result<Self, JobError> {
        Self::named(surface, "the part", cx)
    }

    /// `name` is what errors call it.
    pub fn named(surface: &Surface, name: &str, cx: &Context<'_>) -> Result<Self, JobError> {
        let count = surface.triangles.len();
        if count == 0 {
            return bad(format!("{name} has no triangles"));
        }
        if count > u32::MAX as usize / 3 {
            return bad("the surface has too many triangles");
        }
        if let Some(p) = surface.points.iter().position(|p| !p.iter().all(|x| usable(*x))) {
            return bad(format!(
                "point {} of the surface of {name} is not a place in space",
                p + 1
            ));
        }
        let points = surface.points.len();
        let lost = |t: &[u32; 3]| t.iter().any(|p| *p as usize >= points);
        if let Some(t) = surface.triangles.iter().position(lost) {
            return bad(format!(
                "triangle {} of the surface of {name} has a corner that does not exist",
                t + 1
            ));
        }
        check_closed(surface, name, cx)?;

        let corners = |t: u32| {
            let mut corners = surface.triangles[t as usize].map(|p| surface.points[p as usize]);
            let first = (0..3).fold(0, |a, b| if corners[b] < corners[a] { b } else { a });
            corners.rotate_left(first);
            corners
        };
        let mut sorted: Vec<([Vec3; 3], u32)> = room_for(count)?;
        sorted.extend((0..count as u32).map(|t| (corners(t), t)));
        cx.check_cancelled()?;
        // The numbers decide only between triangles at the same place, where the order does not matter.
        sorted.sort_unstable_by(|(a, i), (b, j)| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal).then(i.cmp(j)));
        cx.check_cancelled()?;
        let mut triangles = room_for(count)?;
        let mut ids = room_for(count)?;
        let (mut min, mut max) = ([f64::INFINITY; 3], [f64::NEG_INFINITY; 3]);
        for (corners, t) in sorted {
            let (low, high) = bounds(&corners);
            for d in 0..3 {
                min[d] = min[d].min(low[d]);
                max[d] = max[d].max(high[d]);
            }
            triangles.push(corners);
            ids.push(t);
        }
        Ok(Self {
            triangles,
            ids,
            min,
            max,
        })
    }

    pub fn area(&self, triangles: &[u32]) -> f64 {
        let twice = |t: &u32| {
            let [a, b, c] = self.triangles[*t as usize];
            length(cross(sub(b, a), sub(c, a)))
        };
        0.5 * triangles.iter().map(twice).sum::<f64>()
    }

    /// In cells from the origin of the grid.
    pub fn in_grid(&self, grid: &Grid, t: u32) -> [Vec3; 3] {
        in_grid(grid, self.triangles[t as usize])
    }
}

/// In cells from the origin of the grid.
pub fn in_grid(grid: &Grid, corners: [Vec3; 3]) -> [Vec3; 3] {
    corners.map(|p| [0, 1, 2].map(|d| (p[d] - grid.origin[d]) / grid.size[d]))
}

/// At every edge as many triangles have to run one way as the other. Bodies that touch along an edge pass.
fn check_closed(surface: &Surface, name: &str, cx: &Context<'_>) -> Result<(), JobError> {
    let mut sides: Vec<(u64, bool)> = room_for(3 * surface.triangles.len())?;
    for corners in &surface.triangles {
        for c in 0..3 {
            let (a, b) = (corners[c], corners[(c + 1) % 3]);
            if a != b {
                sides.push((u64::from(a.min(b)) << 32 | u64::from(a.max(b)), a < b));
            }
        }
    }
    cx.check_cancelled()?;
    sides.sort_unstable();
    cx.check_cancelled()?;
    for edge in sides.chunk_by(|a, b| a.0 == b.0) {
        if 2 * edge.iter().filter(|(_, forward)| *forward).count() != edge.len() {
            return bad(format!(
                "the surface of {name} is not closed, or its triangles do not all face outward: a grid needs to know what is inside"
            ));
        }
    }
    Ok(())
}

pub struct Layers {
    count: usize,
    start: Vec<usize>,
    triangles: Vec<u32>,
}

impl Layers {
    pub fn new(shape: &Shape, grid: &Grid, cx: &Context<'_>) -> Result<Self, JobError> {
        let count = grid.cells[2];
        let mut layers = Self {
            count,
            start: try_vec(0, count + 1)?,
            triangles: vec![],
        };
        let mut total = 0usize;
        let mut spans = room_for(shape.triangles.len())?;
        for t in 0..shape.triangles.len() as u32 {
            let (min, max) = bounds(&shape.in_grid(grid, t));
            let span = (layers.at(min[2]), layers.at(max[2]));
            total = total.saturating_add(span.1 - span.0 + 1);
            spans.push(span);
        }
        layers.triangles = try_vec(0, total)?;
        for (first, last) in &spans {
            layers.start[first + 1..=last + 1].iter_mut().for_each(|n| *n += 1);
        }
        cx.check_cancelled()?;
        for k in 0..count {
            layers.start[k + 1] += layers.start[k];
        }
        let mut next = layers.start.clone();
        for (t, (first, last)) in spans.into_iter().enumerate() {
            for next in &mut next[first..=last] {
                layers.triangles[*next] = t as u32;
                *next += 1;
            }
        }
        Ok(layers)
    }

    fn at(&self, z: f64) -> usize {
        (z.floor() as usize).min(self.count - 1)
    }

    pub fn get(&self, layer: usize) -> &[u32] {
        &self.triangles[self.start[layer]..self.start[layer + 1]]
    }
}
