use super::tree::Tree;
use crate::vector::{Vec3, add, cross, dot, length, scale, sub};
use topo_core::discretization::{Grid, number};
use topo_core::job::{Context, JobError};

/// Share of a distance: a center exactly at the depth or the border belongs to the zone.
pub const ROUNDING: f64 = 1e-9;

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Body {
    /// Along x, y and z
    Box { min: Vec3, max: Vec3 },
    /// Round, between the centers of its two ends
    Cylinder { from: Vec3, to: Vec3, radius: f64 },
}

impl Body {
    pub(super) fn is_sound(&self) -> bool {
        match self {
            Self::Box { min, max } => (0..3).all(|d| min[d].is_finite() && max[d].is_finite() && max[d] > min[d]),
            Self::Cylinder { from, to, radius } => {
                let long = length(sub(*to, *from));
                long.is_finite() && long > 0.0 && radius.is_finite() && *radius > 0.0
            }
        }
    }

    pub(super) fn has(&self, p: Vec3) -> bool {
        match self {
            Self::Box { min, max } => (0..3).all(|d| {
                let slack = ROUNDING * (max[d] - min[d]);
                p[d] >= min[d] - slack && p[d] <= max[d] + slack
            }),
            Self::Cylinder { from, to, radius } => {
                let axis = sub(*to, *from);
                let along = dot(sub(p, *from), axis) / dot(axis, axis);
                (-ROUNDING..=1.0 + ROUNDING).contains(&along)
                    && length(sub(p, add(*from, scale(axis, along)))) <= radius * (1.0 + ROUNDING)
            }
        }
    }
}

/// Calls `visit` with every cell whose center is at most `depth` away from one of so many triangles.
pub fn near(
    count: usize,
    corners: &dyn Fn(u32) -> [Vec3; 3],
    depth: f64,
    grid: &Grid,
    cx: &Context<'_>,
    visit: &mut dyn FnMut(usize),
) -> Result<(), JobError> {
    let corners = |t: u32| corners(t).map(|p| sub(p, grid.origin));
    let tree = Tree::new(count, &corners, cx)?;
    let search = Search {
        nearest: &|p| tree.nearest(p, &|t| distance(p, corners(t))),
        depth: depth * (1.0 + ROUNDING),
        grid,
        cx,
    };
    search.block([0; 3], grid.cells, visit)
}

struct Search<'a> {
    nearest: &'a dyn Fn(Vec3) -> f64,
    depth: f64,
    grid: &'a Grid,
    cx: &'a Context<'a>,
}

impl Search<'_> {
    /// Halves blocks of cells until they lie wholly in or out, so the work follows the border of the zone and not its
    /// volume. `first` and `end`: the cells of the block along each axis.
    fn block(&self, first: [usize; 3], end: [usize; 3], visit: &mut dyn FnMut(usize)) -> Result<(), JobError> {
        self.cx.check_cancelled()?;
        let Grid { cells, size, .. } = *self.grid;
        let center = [0, 1, 2].map(|d| 0.5 * (first[d] + end[d]) as f64 * size[d]);
        let reach = length([0, 1, 2].map(|d| 0.5 * (end[d] - first[d] - 1) as f64 * size[d]));
        let far = (self.nearest)(center);
        if far + reach <= self.depth {
            for k in first[2]..end[2] {
                for j in first[1]..end[1] {
                    (first[0]..end[0]).for_each(|i| visit(number(cells, [i, j, k])));
                }
            }
            return Ok(());
        }
        if far - reach > self.depth || reach == 0.0 {
            return Ok(());
        }
        let long = (0..3).fold(0, |a, b| if end[b] - first[b] > end[a] - first[a] { b } else { a });
        let middle = (first[long] + end[long]) / 2;
        let (mut left, mut right) = (end, first);
        left[long] = middle;
        right[long] = middle;
        self.block(first, left, visit)?;
        self.block(right, end, visit)
    }
}

/// The triangle may be flat.
pub fn distance(p: Vec3, corners: [Vec3; 3]) -> f64 {
    closest(p, corners).0
}

/// Also returns the closest place on the triangle, as the weights of its corners.
pub fn closest(p: Vec3, corners: [Vec3; 3]) -> (f64, [f64; 3]) {
    let [a, b, c] = corners;
    let normal = cross(sub(b, a), sub(c, a));
    let size = dot(normal, normal);
    let above = [0, 1, 2].map(|i| {
        let (from, to) = (corners[i], corners[(i + 1) % 3]);
        dot(cross(sub(to, from), sub(p, from)), normal)
    });
    if size > 0.0 && above.iter().all(|x| *x >= 0.0) {
        // The part of the area beside a side belongs to the corner across from it.
        let weights = [above[1], above[2], above[0]].map(|x| x / size);
        return (dot(normal, sub(p, a)).abs() / size.sqrt(), weights);
    }
    let on_side = |i: usize| {
        let j = (i + 1) % 3;
        let (from, to) = (corners[i], corners[j]);
        let side = sub(to, from);
        let long = dot(side, side);
        let t = if long > 0.0 {
            (dot(sub(p, from), side) / long).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let mut weights = [0.0; 3];
        weights[i] = 1.0 - t;
        weights[j] = t;
        (length(sub(p, add(from, scale(side, t)))), weights)
    };
    let nearer = |a: (f64, [f64; 3]), b: (f64, [f64; 3])| if b.0 < a.0 { b } else { a };
    nearer(nearer(on_side(0), on_side(1)), on_side(2))
}
