use super::straight::{Straight, is_cut};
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
    /// The same with a radius for each end, one of which may be 0
    Cone { from: Vec3, to: Vec3, radii: [f64; 2] },
}

impl Body {
    pub(crate) fn moved(&self, by: Vec3) -> Self {
        match self {
            Self::Box { min, max } => Self::Box {
                min: add(*min, by),
                max: add(*max, by),
            },
            Self::Cylinder { from, to, radius } => Self::Cylinder {
                from: add(*from, by),
                to: add(*to, by),
                radius: *radius,
            },
            Self::Cone { from, to, radii } => Self::Cone {
                from: add(*from, by),
                to: add(*to, by),
                radii: *radii,
            },
        }
    }

    pub(super) fn is_sound(&self) -> bool {
        match self {
            Self::Box { min, max } => (0..3).all(|d| min[d].is_finite() && max[d].is_finite() && max[d] > min[d]),
            Self::Cylinder { from, to, radius } => {
                let long = length(sub(*to, *from));
                long.is_finite() && long > 0.0 && radius.is_finite() && *radius > 0.0
            }
            Self::Cone { from, to, radii } => {
                let long = length(sub(*to, *from));
                let wide = radii[0].max(radii[1]);
                long.is_finite() && long > 0.0 && radii.iter().all(|r| r.is_finite() && *r >= 0.0) && wide > 0.0
            }
        }
    }

    pub(super) fn has(&self, p: Vec3) -> bool {
        match self {
            Self::Box { min, max } => (0..3).all(|d| {
                let slack = ROUNDING * (max[d] - min[d]);
                p[d] >= min[d] - slack && p[d] <= max[d] + slack
            }),
            Self::Cylinder { from, to, radius } => is_round(p, *from, *to, [*radius; 2]),
            Self::Cone { from, to, radii } => is_round(p, *from, *to, *radii),
        }
    }
}

/// Whether `p` lies in what is round between two centers with these radii.
fn is_round(p: Vec3, from: Vec3, to: Vec3, radii: [f64; 2]) -> bool {
    let axis = sub(to, from);
    let along = dot(sub(p, from), axis) / dot(axis, axis);
    let radius = radii[0] + along * (radii[1] - radii[0]);
    (-ROUNDING..=1.0 + ROUNDING).contains(&along)
        && length(sub(p, add(from, scale(axis, along)))) <= radius + ROUNDING * radii[0].max(radii[1])
}

/// What a zone behind triangles reaches.
pub struct Reach<'a> {
    corners: &'a dyn Fn(u32) -> [Vec3; 3],
    tree: Tree,
    depth: f64,
    /// `None`: it goes around the rim of the triangles as well.
    straight: Option<Straight>,
}

impl<'a> Reach<'a> {
    /// With at least one triangle. `straight`: only what lies straight behind them. `origin`: of the coordinates here, in
    /// those of the file.
    pub fn new(
        count: usize,
        corners: &'a dyn Fn(u32) -> [Vec3; 3],
        depth: f64,
        straight: bool,
        origin: Vec3,
        cx: &Context<'_>,
    ) -> Result<Self, JobError> {
        let tree = Tree::new(count, corners, cx)?;
        let depth = depth * (1.0 + ROUNDING);
        let largest = (0..count as u32)
            .flat_map(corners)
            .flat_map(|p| [0, 1, 2].map(|d| (p[d] + origin[d]).abs()));
        let largest = largest.fold(0.0, f64::max);
        Ok(Self {
            straight: straight
                .then(|| Straight::new(count, corners, &tree, depth, largest, cx))
                .transpose()?,
            corners,
            tree,
            depth,
        })
    }

    pub fn has(&self, p: Vec3) -> bool {
        match &self.straight {
            None => self.distance(p) <= self.depth,
            Some(straight) => straight.has(p, &self.tree, self.corners),
        }
    }

    fn distance(&self, p: Vec3) -> f64 {
        self.tree.nearest(p, &|t| distance(p, (self.corners)(t)))
    }

    /// Calls `visit` with every cell whose center it has or, if that is close enough, which the triangles pass. They count
    /// from the origin of the grid.
    pub fn cells(&self, grid: &Grid, cx: &Context<'_>, visit: &mut dyn FnMut(usize)) -> Result<(), JobError> {
        self.block(grid, [0; 3], grid.cells, cx, visit)
    }

    /// Halves blocks of cells until they lie wholly in or out, so the work follows the border of the zone and not its
    /// volume. `first` and `end`: the cells of the block along each axis.
    fn block(
        &self,
        grid: &Grid,
        first: [usize; 3],
        end: [usize; 3],
        cx: &Context<'_>,
        visit: &mut dyn FnMut(usize),
    ) -> Result<(), JobError> {
        cx.check_cancelled()?;
        let Grid { cells, size, .. } = *grid;
        let center = [0, 1, 2].map(|d| 0.5 * (first[d] + end[d]) as f64 * size[d]);
        let reach = length([0, 1, 2].map(|d| 0.5 * (end[d] - first[d] - 1) as f64 * size[d]));
        if reach == 0.0 {
            let is_cut = || is_cut(center, scale(size, 0.5), &self.tree, self.corners);
            if self.has(center) || self.straight.is_some() && self.distance(center) <= self.depth && is_cut() {
                visit(number(cells, first));
            }
            return Ok(());
        }
        let far = self.distance(center);
        // Cells that the triangles pass count even beside what lies straight behind them.
        let is_apart = far - reach > 0.5 * length(size);
        let has_none = |straight: &Straight| is_apart && straight.has_none(center, reach);
        if far - reach > self.depth || self.straight.as_ref().is_some_and(has_none) {
            return Ok(());
        }
        let has_all = |straight: &Straight| straight.has_all(center, reach, far, &self.tree, self.corners);
        if far + reach <= self.depth && self.straight.as_ref().is_none_or(has_all) {
            for k in first[2]..end[2] {
                for j in first[1]..end[1] {
                    (first[0]..end[0]).for_each(|i| visit(number(cells, [i, j, k])));
                }
            }
            return Ok(());
        }
        let long = (0..3).fold(0, |a, b| if end[b] - first[b] > end[a] - first[a] { b } else { a });
        let middle = (first[long] + end[long]) / 2;
        let (mut left, mut right) = (end, first);
        left[long] = middle;
        right[long] = middle;
        self.block(grid, first, left, cx, visit)?;
        self.block(grid, right, end, cx, visit)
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
